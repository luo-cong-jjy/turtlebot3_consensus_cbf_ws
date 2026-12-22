#!/usr/bin/env python3
"""Parameterised MPC with explicit DCBF/geometric comparison and soft costs.

No ROS or simulation globals. Four static-obstacle uncertainty envelopes are
inputs, not refitted here. The nominal target and hard safety constraints are
unchanged. Optional tangential guidance adds soft velocity/heading costs.
"""
import time
from copy import deepcopy
from collections import deque,namedtuple
import math
import multiprocessing
import pickle
import queue

import casadi as ca
import numpy as np

from mpc_dcbf_static_obstacles import obstacle_axes


def make_mpc_problem(config,obstacle_count,first_delta_bound):
    core=config.get('control_core','integrated')
    if core=='integrated':return CachedMPCProblem(config,obstacle_count,first_delta_bound)
    if core=='reference_mpc_dcbf':
        from mpc_dcbf_reference_adapter import ReferenceMPCDCBFProblem
        return ReferenceMPCDCBFProblem(config,obstacle_count,first_delta_bound)
    raise ValueError('Unknown control_core: '+str(core))


def make_validation_problem(config):
    if config.get('control_core','integrated')=='reference_mpc_dcbf':
        from mpc_dcbf_reference_adapter import ReferenceMPCDCBFProblem
        cls=ReferenceMPCDCBFProblem
    else:cls=CachedMPCProblem
    problem=cls.__new__(cls);problem.config=config;problem.dt=config['dt']
    problem.constraint_mode=config.get('constraint_mode','dcbf')
    return problem


def _replace_mailbox(mailbox, value):
    """Bounded, nonblocking mailbox. Queue feeder races may drop a submission."""
    try:
        mailbox.put_nowait(value)
        return True
    except queue.Full:
        try:mailbox.get_nowait()
        except queue.Empty:return False
        try:
            mailbox.put_nowait(value)
            return True
        except queue.Full:return False


def _local_mpc_worker(config, slots, recovery, requests, responses, stopped):
    """Own all NLP/preview state in a spawn child, with no ROS subscriptions."""
    try:
        manager=MPCSolverManager(config,recovery)
        key=(slots,bool(config['delta_limit']))
        problem=make_mpc_problem(config,*key);manager.problems[key]=problem;manager.builds=1
        n=config['horizon'];zero=np.zeros(3)
        dummy=[dict(center=np.array([1000.+i,1000.]),a=.1,b=.1,theta=0.,name='inactive',guidance=False)
               for i in range(slots)]
        problem.solve(zero,np.tile(zero,(n+1,1)),dummy,(-.22,.22),None,np.zeros((n,2)),np.zeros((n,2)))
        responses.put(pickle.dumps(dict(kind='ready')),timeout=2.)
        signature=None
        while not stopped.is_set():
            try:payload=requests.get(timeout=.1)
            except queue.Empty:continue
            # Discard superseded waiting work; the active solve is never forked.
            try:
                while True:payload=requests.get_nowait()
            except queue.Empty:pass
            task=pickle.loads(payload);begin=time.perf_counter()
            current=tuple(o.get('name') for o in task['obstacles'])
            if signature is not None and current!=signature:
                memory=manager.robot_memory.get(task['label'],{})
                memory['guide_index']=None;memory['guide_level']=0.;memory.pop('guide_vector',None)
            signature=current
            try:
                solution=manager.solve(task['state'],task['goals'],task['obstacles'],task['bounds'],
                    task['last'],task['label'],deadline=begin+task['budget'],
                    applied_previous=task['previous'],seed_shift=task['shift'],cycle_token=task['sequence'])
                error=None
            except RuntimeError as exc:solution=None;error=str(exc).splitlines()[-1]
            record=manager.last_records.get(task['label'],{})
            result=dict(kind='result',sequence=task['sequence'],stamp=task['stamp'],
                application_stamp=task.get('application_stamp',task['stamp']),
                submitted_wall=task['submitted_wall'],finished_wall=time.perf_counter(),solution=solution,
                record=record,error=error)
            _replace_mailbox(responses,pickle.dumps(result,protocol=pickle.HIGHEST_PROTOCOL))
            # Streaming disk traces live in the parent. Do not retain the entire
            # child history, but keep the original bounded solver memory.
            manager.histories.clear()
    except BaseException as exc:
        _replace_mailbox(responses,pickle.dumps(dict(kind='fatal',error=repr(exc))))


class LocalMPCWorker:
    """Per-robot local IPC only: one active and at most one pending request."""
    def __init__(self,config,slots,recovery=True):
        context=multiprocessing.get_context('spawn')
        self.requests=context.Queue(maxsize=1);self.responses=context.Queue(maxsize=1)
        self.stopped=context.Event();self.ready=False;self.error=None;self.closed=False
        self.process=context.Process(target=_local_mpc_worker,
            args=(dict(config),slots,recovery,self.requests,self.responses,self.stopped),daemon=True)
        self.process.start()

    def poll(self):
        latest=None
        while True:
            try:message=pickle.loads(self.responses.get_nowait())
            except queue.Empty:break
            if message['kind']=='ready':self.ready=True
            elif message['kind']=='fatal':self.error=message['error']
            else:latest=message
        return latest

    def submit(self,task):
        # Serialize before Queue's feeder thread runs: mutations of ROS snapshots
        # or last_solution cannot change a request after submission.
        return _replace_mailbox(self.requests,pickle.dumps(task,protocol=pickle.HIGHEST_PROTOCOL))

    def close(self):
        if self.closed:return
        self.closed=True;self.stopped.set();self.process.join(timeout=1.)
        if self.process.is_alive():self.process.terminate();self.process.join(timeout=1.)
        for mailbox in (self.requests,self.responses):
            mailbox.cancel_join_thread();mailbox.close()


def current_worker_candidate(problem,message,now,state,obstacles,bounds,previous,max_age):
    """A delayed solution is only a proposal; re-anchor and check CURRENT N steps."""
    if message is None:return None,'pending'
    age=float(now-message['stamp'])
    if not np.isfinite(age) or age < -1e-9 or age>max_age:return None,'stale_or_future'
    if 'submitted_wall' in message and time.perf_counter()-message['submitted_wall']>max_age:
        return None,'stale_wall'
    solution=message.get('solution')
    if solution is None:return None,'worker_no_solution'
    n=problem.config['horizon']
    control_age=now-float(message.get('application_stamp',message['stamp']))
    shift=int(math.floor(max(0.,control_age)/problem.dt+1e-7))
    if shift>=n:return None,'exhausted'
    arrays=[np.asarray(solution.get(k),float) for k in ('controls','plan_controls')]
    if any(a.shape!=(n,2) or not np.isfinite(a).all() for a in arrays):return None,'invalid_shape_or_values'
    controls,plan=[np.vstack((a[shift:],np.tile(a[-1],(shift,1)))) for a in arrays]
    candidate=dict(controls=controls,plan_controls=plan,states=rollout(state,controls,problem.dt),
        validated_steps=n,converged=False,success=False,status='validated_full_backup',
        seed='local_worker_current',worker_sequence=message['sequence'],worker_age=age,worker_shift=shift)
    if not problem.validate(candidate,state,obstacles,bounds,previous):return None,'current_validation_failed'
    return candidate,'accepted'


def checked_trajectory_projection(problem,state,obstacles,bounds,previous,controls,plans,config,deadline):
    """Finite-candidate repair of a proposed N-step trajectory, not an exact QP.

    Keep a feasible proposed command exactly; otherwise choose a nearby command
    using the original stage predicate. A final original full validator remains
    mandatory. Failure at any stage abstains, never relaxes the constraints.
    """
    n=config['horizon'];dt=config['dt'];report=dict(adopted=False,changed_stages=[])
    if np.shape(controls)!=(n,2) or np.shape(plans)!=(n,2) or not np.isfinite(controls).all() or not np.isfinite(plans).all():
        report['reason']='invalid_seed';return None,report
    batch=obstacle_batch(obstacles,n+1,config['gamma'])
    states=np.empty((n+1,3));states[0]=state;result=np.empty((n,2));last=np.asarray(previous).copy()
    v,w=np.meshgrid(np.linspace(*bounds,33),np.linspace(-config['omega_max'],config['omega_max'],33))
    grid=np.column_stack((v.ravel(),w.ravel()));scale=np.array([max(abs(bounds[0]),abs(bounds[1])),config['omega_max']])
    for j,target in enumerate(np.asarray(controls)):
        if time.perf_counter()>=deadline:report['reason']='budget_expired';return None,report
        valid,_,_=first_step_mask(states[j],target[None],obstacles,bounds,last,config,batch=batch,stage=j)
        if valid[0]:command=target.copy()
        else:
            choices=np.vstack((target,last,np.zeros(2),grid))
            valid,_,_=first_step_mask(states[j],choices,obstacles,bounds,last,config,batch=batch,stage=j)
            if not valid.any():report.update(reason='no_stage_candidate',failed_stage=j);return None,report
            score=np.sum(((choices-target)/scale)**2,axis=1)+.001*np.sum(((choices-last)/scale)**2,axis=1)
            command=choices[int(np.argmin(np.where(valid,score,np.inf)))].copy()
            report['changed_stages'].append(j)
        result[j]=command;states[j+1]=rollout(states[j],command[None],dt)[1];last=command
    candidate=dict(states=states,controls=result,plan_controls=np.asarray(plans).copy())
    if not problem.validate(candidate,state,obstacles,bounds,previous):
        report['reason']='full_validation_failed';return None,report
    report['mean_speed']=float(np.abs(result[:,0]).mean())
    if report['mean_speed']<.09:report['reason']='low_motion';return None,report
    if time.perf_counter()>=deadline:report['reason']='budget_expired';return None,report
    report.update(adopted=True,reason='accepted',max_control_change=float(np.abs(result-controls).max()))
    candidate.update(validated_steps=n,converged=False,success=False,status='validated_full_backup',seed='projected_worker_current')
    return candidate,report


def delay_compensated_request(task,command,config):
    """Plan for the next tick after holding the command actually issued now.

    The shifted tail/peer extrapolation is a proposal approximation; acceptance
    still uses the original CURRENT forecast and validator, never this forecast.
    This initial adapter supports the current CV/frozen research protocol only.
    """
    dt=config['dt'];n=config['horizon'];result=dict(task)
    result['state']=rollout(task['state'],np.asarray(command)[None,:],dt)[-1]
    goals=np.asarray(task['goals']);tail=goals[-1]+goals[-1]-goals[-2]
    result['goals']=np.vstack((goals[1:],tail))
    predicted=progress_obstacles(task['obstacles'],(np.arange(n+1)+1)*dt,config)
    for original,item in zip(task['obstacles'],predicted):
        if 'recovery_stamp' in original:item['recovery_stamp']=original['recovery_stamp']+dt
        if 'coordination_stamp' in original:item['coordination_stamp']=original['coordination_stamp']+dt
        item['center']=item['prediction_centers'][0].copy()
        item['a'],item['b']=item['prediction_axes'][0];item['theta']=item['prediction_angles'][0]
        if 'guidance_motion' in original:
            motion=original['guidance_motion'];models=[]
            for model in motion['models']:
                if model['mode'] not in ('cv','frozen'):raise ValueError('Delay compensation currently supports CV/frozen only')
                m=dict(model)
                if m['mode']=='cv':m['position']=(np.asarray(m['position'])+dt*np.asarray(m['velocity'])).tolist()
                models.append(m)
            item['guidance_motion']=dict(motion,stamp=motion['stamp']+dt,models=models)
        for key in ('rear_prediction_centers','rear_prediction_axes'):
            if key in original:
                old=np.asarray(original[key]);last=old[-1]+(old[-1]-old[-2] if key.endswith('centers') else 0.)
                item[key]=np.vstack((old[1:],last))
    result.update(obstacles=predicted,previous=np.asarray(command).copy(),
        application_stamp=task['stamp']+dt,shift=1)
    return result


def _clip_scalar(value,lower,upper):
    return value if math.isnan(value) else min(upper,max(lower,value))


class PreviewBudgetExceeded(RuntimeError):
    pass


def _check_preview_budget(config):
    limit=config.get('_preview_deadline')
    if limit is not None and time.perf_counter()>=limit:raise PreviewBudgetExceeded('Reference preview budget exhausted')


def rollout(state, controls, dt):
    """Unwrapped prediction headings satisfy the NLP dynamics exactly."""
    controls = np.asarray(controls, dtype=float)
    states = np.empty((len(controls)+1, 3))
    states[0] = state
    for j, (v, w) in enumerate(controls):
        states[j+1, 2] = states[j, 2]+dt*w
        states[j+1, :2] = states[j, :2]+dt*v*np.array([
            np.cos(states[j+1, 2]), np.sin(states[j+1, 2])])
    return states


def obstacle_angles(obstacle, count):
    """Static angles remain constant; robot envelopes may rotate at each node."""
    if 'prediction_angles' not in obstacle:
        return np.full(count, obstacle['theta'])
    angles = np.asarray(obstacle['prediction_angles'], dtype=float)
    if angles.ndim != 1 or len(angles) < count or not np.isfinite(angles[:count]).all():
        raise ValueError('Expected one finite obstacle angle per prediction node')
    return angles[:count]


BarrierBatch=namedtuple('BarrierBatch','centers axes cosine sine gamma')


def obstacle_batch(obstacles,count,gamma=.3):
    """Pack one immutable snapshot; never retain a cache across sensor updates."""
    centers=[];axes=[];angles=[]
    for o in obstacles:
        c=np.asarray(o.get('prediction_centers',o['center']),float)
        a=np.asarray(o.get('prediction_axes',[o['a'],o['b']]),float)
        if c.ndim==1:c=np.broadcast_to(c,(count,2))
        if a.ndim==1:a=np.broadcast_to(a,(count,2))
        if len(c)<count or len(a)<count:raise IndexError('Obstacle prediction stage outside the MPC window')
        centers.append(c[:count]);axes.append(a[:count]);angles.append(obstacle_angles(o,count))
    angles=np.asarray(angles).reshape(len(obstacles),count)
    return BarrierBatch(np.asarray(centers).reshape(len(obstacles),count,2),
        np.asarray(axes).reshape(len(obstacles),count,2),np.cos(angles),np.sin(angles),
        np.array([o.get('gamma',gamma) for o in obstacles]))


def _batch_values(positions,batch,margin,start=0):
    stop=start+len(positions);delta=np.asarray(positions)[None,:,:]-batch.centers[:,start:stop]
    c,s=batch.cosine[:,start:stop],batch.sine[:,start:stop]
    local=np.stack((c*delta[:,:,0]+s*delta[:,:,1],-s*delta[:,:,0]+c*delta[:,:,1]),axis=-1)
    axes=batch.axes[:,start:stop]
    return axes[:,:,1]*(np.sqrt(np.sum((local/axes)**2,axis=-1)+1e-12)-1)-margin


def barrier_values(states, obstacles, margin):
    """Same stage-wise ellipse formula, broadcast over obstacles and nodes."""
    batch=obstacle_batch(obstacles,len(states))
    return _batch_values(np.asarray(states)[:,:2],batch,margin)


def safety_residuals(values,obstacles,config):
    """Future ellipse exterior or original DCBF, in the SAME meter units."""
    if config.get('constraint_mode','dcbf')=='ellipse':return values[:,1:]
    gammas=np.array([o.get('gamma',config['gamma']) for o in obstacles])[:,None]
    return values[:,1:]-(1-gammas)*values[:,:-1]


def solver_input_snapshot(state,goals,obstacles,bounds,previous,config,guidance=None):
    """Optional measured-input replay record; no simulator truth or outputs."""
    def plain(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [plain(v) for v in value]
        return value
    keys=('name','center','a','b','theta','gamma','peer','dynamic','guidance','recovery_stamp','coordination_stamp','formation_intent','intent_received_stamp','prediction_model','stage_velocity_guidance','prediction_centers',
        'prediction_axes','prediction_angles','guidance_motion','rear_prediction_centers','rear_prediction_axes','body_margin_encoded',
        'peer_braking_tube','peer_braking_nominal_centers','peer_braking_nominal_axes','peer_braking_source_stamp',
        'motion_class','stationary_evidence_seconds','compact_stationary_radius','reference_circle_guard')
    return plain(dict(state=state,goals=goals,previous=previous,bounds=bounds,
        config={k:v for k,v in config.items() if not k.startswith('_')},
        guidance=None if guidance is None else dict(vectors=guidance[0],level=guidance[1],
            headings=guidance[2] if len(guidance)>2 else np.arctan2(guidance[0][:,1],guidance[0][:,0])),
        obstacles=[{k:o[k] for k in keys if k in o} for o in obstacles]))


def first_step_values(state,commands,batch,margin,dt,stage=0):
    angle=state[2]+dt*commands[:,1]
    positions=state[:2]+dt*commands[:,0,None]*np.column_stack((np.cos(angle),np.sin(angle)))
    h0=_batch_values(np.asarray(state)[None,:2],batch,margin,stage)[:,0]
    j=stage+1;delta=positions[None,:,:]-batch.centers[:,j,None,:]
    c,s=batch.cosine[:,j,None],batch.sine[:,j,None]
    local=np.stack((c*delta[:,:,0]+s*delta[:,:,1],-s*delta[:,:,0]+c*delta[:,:,1]),axis=-1)
    axes=batch.axes[:,j,None,:]
    h1=axes[:,:,1]*(np.sqrt(np.sum((local/axes)**2,axis=-1)+1e-12)-1)-margin
    return h0,h1,positions,angle


def backup_control_choices(guess, previous, bounds, config, include_boundaries=None):
    """Original grid, optionally supplemented on the exact increment-box edges.

    This is still a finite proposal set. Every choice must pass the original
    first-step mask and validator; adding edges is not a feasibility guarantee.
    Disabled by default so preserved launch entries keep their original set.
    """
    v_axis=np.linspace(*bounds,33)
    w_axis=np.linspace(-config['omega_max'],config['omega_max'],33)
    v,w=np.meshgrid(v_axis,w_axis)
    choices=np.vstack(([guess,np.zeros(2) if previous is None else previous,np.zeros(2)],np.column_stack((v.ravel(),w.ravel()))))
    enabled=config.get('backup_increment_boundaries',False) if include_boundaries is None else include_boundaries
    if not enabled or not config['delta_limit'] or previous is None:
        return choices
    previous=np.asarray(previous,float)
    lower=np.maximum([bounds[0],-config['omega_max']],previous-[config['delta_v'],config['delta_w']])
    upper=np.minimum([bounds[1],config['omega_max']],previous+[config['delta_v'],config['delta_w']])
    if not np.isfinite([lower,upper]).all() or np.any(lower>upper):return choices
    v_nodes=np.unique(np.clip(v_axis,lower[0],upper[0]))
    w_nodes=np.unique(np.clip(w_axis,lower[1],upper[1]))
    if config.get('successor_backup_guard',False):
        # A successor can occupy a narrow portion of an otherwise feasible
        # first-step edge. Refine only this opt-in, last-resort search.
        v_nodes=np.unique(np.r_[v_nodes,np.linspace(lower[0],upper[0],101)])
        w_nodes=np.unique(np.r_[w_nodes,np.linspace(lower[1],upper[1],101)])
    edges=np.vstack((np.column_stack((np.full(len(w_nodes),lower[0]),w_nodes)),
                     np.column_stack((np.full(len(w_nodes),upper[0]),w_nodes)),
                     np.column_stack((v_nodes,np.full(len(v_nodes),lower[1]))),
                     np.column_stack((v_nodes,np.full(len(v_nodes),upper[1])))))
    return np.vstack((choices,np.unique(edges,axis=0)))


def first_step_mask(state, commands, obstacles, bounds, previous, config,batch=None,stage=0):
    """Vectorized screening of the SAME first-step bounds and D-CBF tests.

    Screening is followed by CachedMPCProblem.validate before any command can
    be returned. This only makes the finite fallback search cheaper/denser.
    """
    tol=2e-6;u=np.asarray(commands,float);dt=config['dt']
    angle=state[2]+dt*u[:,1]
    positions=state[:2]+dt*u[:,0,None]*np.column_stack((np.cos(angle),np.sin(angle)))
    valid=(np.isfinite(u).all(axis=1)&(u[:,0]>=bounds[0]-tol)&(u[:,0]<=bounds[1]+tol)
           &(np.abs(u[:,1])<=config['omega_max']+tol))
    if config['delta_limit'] and previous is not None:
        valid&=np.all(np.abs(u-previous)<=np.array([config['delta_v'],config['delta_w']])+tol,axis=1)
    if obstacles:
        if batch is None:batch=obstacle_batch(obstacles,stage+2,config['gamma'])
        h0,h1,positions,angle=first_step_values(state,u,batch,config['margin'],dt,stage)
        initially_safe=h0.min()>=-tol
        if config.get('constraint_mode','dcbf')=='ellipse':
            valid&=initially_safe & np.all(h1>=-tol,axis=0)
        else:
            valid&=np.all(h1-(1-batch.gamma[:,None])*h0[:,None]>=-tol,axis=0)
            if initially_safe:valid&=np.all(h1>=-tol,axis=0)
    return valid,positions,angle


def successor_control_witness(next_state,command,obstacles,bounds,config,hint=None):
    """Finite witness for ONE further original-model step, not recursive safety.

    Used only by an explicitly enabled backup guard. The original forecast at
    nodes 1/2, physical bounds, increments, gamma and tolerance are unchanged.
    Failure to find one is abstention, not a proof that every control fails.
    """
    if config['horizon']<2:return None
    command=np.asarray(command,float)
    lower=np.array([bounds[0],-config['omega_max']],float)
    upper=np.array([bounds[1],config['omega_max']],float)
    if config['delta_limit']:
        delta=np.array([config['delta_v'],config['delta_w']])
        lower=np.maximum(lower,command-delta);upper=np.minimum(upper,command+delta)
    if not np.isfinite([lower,upper]).all() or np.any(lower>upper):return None
    v,w=np.meshgrid(np.linspace(lower[0],upper[0],5),np.linspace(lower[1],upper[1],5))
    choices=np.vstack((np.clip(command,lower,upper),np.column_stack((v.ravel(),w.ravel()))))
    if hint is not None:choices=np.vstack((np.asarray(hint,float),choices))
    batch=obstacle_batch(obstacles,3,config['gamma'])
    valid,positions,angles=first_step_mask(np.asarray(next_state),choices,obstacles,bounds,command,config,batch,1)
    if not valid.any():return None
    scale=np.maximum(upper-lower,1e-9)
    index=int(np.argmin(np.where(valid,np.sum(((choices-command)/scale)**2,axis=1),np.inf)))
    return dict(control=choices[index].tolist(),state=np.r_[positions[index],angles[index]].tolist(),
        forecast_stage=1,original_step_count=2,scope='Finite recorded-model successor witness only; not recursive feasibility or physical safety')


def adapt_negative_recovery(state,obstacles,bounds,previous,config):
    """Construct a grid witness for a slower recovery ONLY when h0<0.

    Positive barriers keep their original gamma. A reduced gamma remains in
    [0,base], so negative h is required not to decrease in the frozen model.
    No grid witness leaves the original problem unchanged; not a claim of
    continuous infeasibility, recursive feasibility or physical safety.
    """
    if config.get('constraint_mode','dcbf')=='ellipse':
        return list(obstacles),dict(adapted=False,reason='ellipse_mode_has_no_gamma_recovery')
    cfg=config;tol=2e-6;packed=obstacle_batch(obstacles,2,cfg['gamma'])
    h0=_batch_values(np.asarray(state)[None,:2],packed,cfg['margin'])[:,0]
    negative=(h0<0)&(packed.gamma>0)
    info=dict(adapted=False,scale=1.,negative_barriers=int(negative.sum()),witness=None)
    if not negative.any():return list(obstacles),info
    v,w=np.meshgrid(np.linspace(*bounds,33),np.linspace(-cfg['omega_max'],cfg['omega_max'],33))
    choices=np.vstack((np.zeros(2),np.zeros(2) if previous is None else previous,np.column_stack((v.ravel(),w.ravel()))))
    valid,_,_=first_step_mask(state,choices,[],bounds,previous,cfg)
    _,h1,_,_=first_step_values(state,choices,packed,cfg['margin'],cfg['dt'])
    base_valid=valid&np.all(h1-(1-packed.gamma[:,None])*h0[:,None]>=-tol,axis=0)
    if h0.min()>=-tol:base_valid&=np.all(h1>=-tol,axis=0)
    if base_valid.any():return list(obstacles),info
    safe=~negative
    valid&=np.all(h1[safe]-(1-packed.gamma[safe,None])*h0[safe,None]>=-tol,axis=0)
    capacity=np.min((h1[negative]-h0[negative,None]-tol)/(-packed.gamma[negative,None]*h0[negative,None]),axis=0)
    capacity=np.where(valid,capacity,-np.inf);index=int(np.argmax(capacity));scale=float(min(1.,capacity[index]))
    if not np.isfinite(scale) or scale<0.:
        info['reason']='no_monotone_grid_recovery';return list(obstacles),info
    if scale>=1.:return list(obstacles),info
    gammas=packed.gamma.copy();gammas[negative]*=scale
    candidate=[dict(o,gamma=float(g)) for o,g in zip(obstacles,gammas)]
    mask,_,_=first_step_mask(state,choices[index:index+1],candidate,bounds,previous,cfg)
    if not mask[0]:
        info['reason']='witness_recheck_failed';return list(obstacles),info
    info.update(adapted=True,scale=scale,witness=choices[index].tolist(),
        barrier_names=[o.get('name',str(i)) for i,o in enumerate(obstacles)],
        base_gammas=packed.gamma.tolist(),applied_gammas=gammas.tolist(),
        initial_h=h0.tolist(),witness_next_h=h1[:,index].tolist())
    return candidate,info


def project_relative_velocity(velocity,frame_velocity,limit=.22):
    """Project onto ||v_relative + v_frame|| <= limit in velocity space."""
    world=np.asarray(velocity)+np.asarray(frame_velocity)
    return world*min(1.,limit/max(np.linalg.norm(world),1e-12))-frame_velocity


def _stationary_guidance(state, goals, obstacles, config, memory):
    """Smooth, side-persistent field used only as a soft MPC objective.

    A short geometric lookahead detects an obstructed approach before the
    1-second MPC window arrives at the barrier. It is not a replacement path,
    dynamics model, collision test, or applied control.
    """
    n, dt = config['horizon'], config['dt']
    zero = np.zeros((n, 2))
    if not config.get('continuous_guidance', False) or not obstacles:
        return zero, 0.
    position = state[:2]
    feed = (goals[1, :2]-goals[0, :2])/dt
    aim = goals[-1, :2]+2.0*feed
    frame=config.get('_guide_frame_velocities')

    def bounded(vector,stage):
        if frame is not None:return project_relative_velocity(vector,frame[stage])
        return vector*min(1.,.22/max(np.linalg.norm(vector),1e-9))

    def geometry(point, obs, stage):
        a, b = obstacle_axes(obs, stage)
        c, s = np.cos(obs['theta']), np.sin(obs['theta'])
        rotation = np.array([[c, -s], [s, c]])
        local = (point-obs['center'])@rotation
        radius = max(np.linalg.norm(local/[a, b]), 1e-9)
        normal = rotation@(local/np.array([a*a, b*b]))
        normal /= max(np.linalg.norm(normal), 1e-9)
        return b*(radius-1)-config['margin'], normal

    def blocked(obs):
        a, b = obstacle_axes(obs, n)
        scale = 1+(config['margin']+.04)/b
        c, s = np.cos(obs['theta']), np.sin(obs['theta'])
        rotation = np.array([[c, -s], [s, c]])
        start = (position-obs['center'])@rotation/(scale*np.array([a, b]))
        end = (aim-obs['center'])@rotation/(scale*np.array([a, b]))
        line = end-start
        fraction = np.clip(-np.dot(start, line)/max(np.dot(line, line), 1e-12), 0, 1)
        # Being inside the extra guidance buffer is not a reason to keep
        # circling when the nominal direction already points safely outward.
        return (np.linalg.norm(start+fraction*line) < 1.0
                and (fraction > 1e-6 or np.dot(start, line) < 0))

    def route_geometry(obs):
        a, b = obstacle_axes(obs, n)
        scale = 1+(config['margin']+.04)/b
        c, s = np.cos(obs['theta']), np.sin(obs['theta'])
        return scale*np.array([a, b]), np.array([[c, -s], [s, c]])

    def project(point, obs, axes, rotation):
        local = (point-obs['center'])@rotation
        radius = np.linalg.norm(local/axes)
        if radius >= 1.:
            return point.copy(), False
        if radius < 1e-8:
            local = (position-obs['center'])@rotation
            radius = max(np.linalg.norm(local/axes), 1e-8)
        return obs['center']+(local/radius)@rotation.T, True

    def visible(point, target, obs, axes, rotation):
        start = (point-obs['center'])@rotation/axes
        end = (target-obs['center'])@rotation/axes
        line = end-start
        fraction = np.clip(-np.dot(start, line)/max(np.dot(line, line), 1e-12), 0., 1.)
        # An outward segment from inside the *soft* guide buffer is allowed.
        # The actual safety envelope is still enforced separately by the NLP.
        if fraction < 1e-6 and np.dot(start, line) >= -1e-8:
            return True
        return np.linalg.norm(start+fraction*line) >= 1.-1e-6

    def routes(point, target, obs, axes, rotation):
        start = (point-obs['center'])@rotation/axes
        end = (target-obs['center'])@rotation/axes
        rs, rt = np.linalg.norm(start), np.linalg.norm(end)
        ps, pt = np.arctan2(start[1], start[0]), np.arctan2(end[1], end[0])
        start_offset = np.arccos(1/max(rs, 1.))
        end_offset = np.arccos(1/max(rt, 1.))
        answer = {}
        for side in (1, -1):
            begin = ps+side*start_offset
            finish = pt-side*end_offset
            sweep = float((side*(finish-begin))%(2*np.pi))
            # Tangent segments + true ellipse arc (sampled), in metres.
            angle = begin+side*np.linspace(0., sweep, 25)
            arc = np.column_stack((axes[0]*np.cos(angle), axes[1]*np.sin(angle)))@rotation.T+obs['center']
            length = np.linalg.norm(arc[0]-point)+np.linalg.norm(arc[-1]-target)
            length += np.linalg.norm(np.diff(arc, axis=0), axis=1).sum()
            answer[side] = (float(length), sweep)
        return answer

    index = memory.get('guide_index')
    if index is not None and index >= len(obstacles):
        index = None
    if index is not None and not obstacles[index].get('guidance', True):
        index = None
    eligible = []
    for j, obs in enumerate(obstacles):
        if not obs.get('guidance', True):
            continue
        h, normal = geometry(position, obs, 0)
        if h < .4 and blocked(obs):
            eligible.append((h, j))
    if index is None or memory.get('guide_level', 0.) < .025:
        choice = min(eligible)[1] if eligible else None
        if choice != index and choice is not None:
            _, normal = geometry(position, obstacles[choice], 0)
            tangent = np.array([-normal[1], normal[0]])
            attraction = feed+1.2*(goals[0, :2]-position)
            score = np.dot(tangent, attraction)
            if abs(score) < 1e-6:
                score = np.dot(tangent, [np.cos(state[2]), np.sin(state[2])])
            memory['guide_side'] = 1 if score >= 0 else -1
            memory['route_age'] = 0.
            memory.pop('guide_vector', None)
        index = choice
    target_level = 0.
    projections, projected_inside, route_data = None, None, None
    direct = True
    if index is not None:
        h, normal = geometry(position, obstacles[index], 0)
        obs = obstacles[index]
        axes, rotation = route_geometry(obs)
        projected = [project(g[:2], obs, axes, rotation) for g in goals]
        projections = np.array([item[0] for item in projected])
        projected_inside = any(item[1] for item in projected)
        target = projections[-1]
        direct = visible(position, target, obs, axes, rotation)
        route_data = routes(position, target, obs, axes, rotation)
        side = memory.get('guide_side', 1)
        alternative = -side
        memory['route_age'] = memory.get('route_age', 0.)+dt
        if not direct:
            preferred = min(route_data, key=lambda s: route_data[s][0])
            advantage = route_data[side][0]-route_data[alternative][0]
            threshold = max(.12, .15*route_data[side][0])
            if (memory.get('guide_level', 0.) < .025
                    or (memory['route_age'] >= .8 and preferred != side and advantage > threshold)):
                if preferred != side:
                    memory['route_switches'] = memory.get('route_switches', 0)+1
                memory['guide_side'] = preferred
                memory['route_age'] = 0.
        memory['route_cost_ccw'], memory['route_cost_cw'] = route_data[1][0], route_data[-1][0]
        memory['projected_follow'] = bool(projected_inside)
        if blocked(obstacles[index]):
            target_level = float(np.clip((.4-h)/.25, 0., 1.))
            if direct and not projected_inside:
                target_level = min(target_level, .3)
        # An infeasible nominal point needs a feasible local velocity reference,
        # even if the projected point can be approached without an obstacle arc.
        if projected_inside or not direct:
            target_level = max(target_level, float(np.clip((.4-h)/.25, 0., 1.)))
    alpha = dt/(.4+dt)
    level = memory.get('guide_level', 0.)+alpha*(target_level-memory.get('guide_level', 0.))
    memory['guide_level'], memory['guide_index'] = level, index
    if index is None or level < 1e-5:
        memory.pop('guide_vector', None)
        return zero, 0.
    guide = np.zeros((n, 2))
    point = position.copy()
    previous_vector = memory.get('guide_vector', feed.copy())
    previous_vector = bounded(previous_vector,0)
    for j in range(n):
        h, normal = geometry(point, obstacles[index], j)
        tangent = memory.get('guide_side', 1)*np.array([-normal[1], normal[0]])
        attraction = feed+1.2*(goals[j, :2]-point)
        attraction = bounded(attraction,j)
        local_feed = (projections[j+1]-projections[j])/dt
        if visible(point, projections[j+1], obs, axes, rotation):
            flow = local_feed+1.2*(projections[j+1]-point)
        else:
            side = memory.get('guide_side', 1)
            route = routes(point, projections[-1], obs, axes, rotation)[side]
            arc_progress = min(route[0], max(axes)*route[1])
            maximum=.20+(np.linalg.norm(frame[j]) if frame is not None else 0.)
            speed = np.clip(.9*arc_progress+max(np.dot(local_feed, tangent), 0.), 0., maximum)
            radial = np.clip(.8*(.06-h), -.08, .12)
            flow = speed*tangent+radial*normal
        desired = (1-level)*attraction+level*flow
        desired = bounded(desired,j)
        desired = previous_vector+.25*(desired-previous_vector)
        if frame is not None:desired=bounded(desired,j)
        previous_vector = desired
        guide[j] = desired
        point += dt*desired
    memory['guide_vector'] = guide[0].copy()
    return guide, float(level)


def _legacy_continuous_guidance(state,goals,obstacles,config,memory):
    """Use the existing soft bypass field in a predicted moving frame.

    Predicted obstacle displacement is removed from nominal goal positions,
    then added back to the desired velocity. The NLP still uses the original
    world-frame dynamics, future ellipses, speed bounds and D-CBF constraints.
    This breaks symmetric following/retreat equilibria; it is not a safety
    certificate or a substitute for nonlinear validation.
    """
    stationary,level=_stationary_guidance(state,goals,obstacles,config,memory)
    if not config.get('continuous_guidance',False):return stationary,level
    candidates=[]
    for obs in obstacles:
        if not obs.get('dynamic',False) or obs.get('peer',False):continue
        a,b=obstacle_axes(obs,0);c,s=np.cos(obs['theta']),np.sin(obs['theta'])
        local=(state[:2]-obs['center'])@np.array([[c,-s],[s,c]])
        h=b*(np.linalg.norm(local/[a,b])-1)-config['margin']
        if h<.5:candidates.append((h,obs['name'],obs))
    if not candidates:return stationary,level
    _,name,obs=min(candidates,key=lambda item:item[:2])
    if memory.get('moving_guide_name')!=name:
        memory['moving_guide_name']=name;memory['moving_guide_memory']={}
    relative_goals=np.array(goals,copy=True)
    centers=np.asarray(obs['prediction_centers'])
    relative_goals[:,:2]-=centers[:len(goals)]-centers[0]
    virtual=dict(obs,guidance=True,dynamic=False)
    velocities=np.diff(centers[:len(goals)],axis=0)/config['dt']
    shifted=bool(config.get('moving_frame_projection',False))
    moving_config=dict(config,_guide_frame_velocities=velocities) if shifted else config
    guide,moving_level=_stationary_guidance(state,relative_goals,[virtual],moving_config,memory['moving_guide_memory'])
    if moving_level<=level:return stationary,level
    velocity=(velocities
              if shifted or obs.get('prediction_model') in ('ca','singer','adaptive') and obs.get('stage_velocity_guidance',True)
              else (centers[1]-centers[0])/config['dt'])
    guide+=velocity
    speed=np.linalg.norm(guide,axis=1)
    guide*=np.minimum(1.,.22/np.maximum(speed,1e-12))[:,None]
    return guide,moving_level


def progress_centers(obstacle,times,dt):
    """Existing predictor means at longer times, for soft decisions ONLY."""
    times=np.asarray(times);motion=obstacle.get('guidance_motion')
    if motion is not None:
        result=np.zeros((len(times),2))
        for weight,model in zip(motion['weights'],motion['models']):
            p=np.asarray(model['position']);v=np.asarray(model['velocity']);a=np.asarray(model['acceleration'])
            if model['mode']=='frozen':value=np.tile(p,(len(times),1))
            else:
                value=p+times[:,None]*v
                if model['mode']=='ca':value=value+.5*times[:,None]**2*a
                elif model['mode']=='singer':
                    tau=model['tau'];value=value+tau*tau*(times/tau+np.expm1(-times/tau))[:,None]*a
            result+=weight*value
        return result
    centers=np.asarray(obstacle.get('prediction_centers',[obstacle['center']]))
    if centers.ndim==1:return np.tile(centers,(len(times),1))
    nodes=np.arange(len(centers))*dt
    result=np.column_stack([np.interp(times,nodes,centers[:,j]) for j in (0,1)])
    if len(centers)>1:
        velocity=(centers[-1]-centers[-2])/dt
        result+=np.maximum(0.,times-nodes[-1])[:,None]*velocity
    return result


def progress_obstacles(obstacles,times,config):
    """Keep the original safety-window nodes; hold axes beyond that window.

    Long means / held axes are a decision approximation, not new hard CBFs.
    """
    result=[];n=config['horizon'];dt=config['dt']
    for obs in obstacles:
        item=dict(obs);item['prediction_centers']=progress_centers(obs,times,dt)
        item['prediction_axes']=np.array([obstacle_axes(obs,min(int(round(t/dt)),n)) for t in times])
        angles=np.asarray(obs.get('prediction_angles',[obs['theta']]))
        item['prediction_angles']=angles[np.minimum(np.rint(times/dt).astype(int),len(angles)-1)]
        result.append(item)
    return result


def progress_targets(goals,times,dt,config=None):
    if config is not None and config.get('curved_reference',False):
        from mpc_dcbf_curve_reference import extend_targets
        return extend_targets(goals,times,dt)
    nodes=np.arange(len(goals))*dt
    result=np.column_stack([np.interp(times,nodes,goals[:,j]) for j in (0,1)])
    result+=np.maximum(0.,np.asarray(times)-nodes[-1])[:,None]*(goals[-1,:2]-goals[-2,:2])/dt
    return result


def relative_obstruction(position,aim,centers,axes,angles,times,margin,speed_limit):
    """Sample relative approach, including objects closing from behind.

    This straight robot ray / held long axes is a soft trigger, not an
    additional hard prediction horizon or a collision-free trajectory proof.
    """
    velocity=(np.asarray(aim)-position)/times[-1]
    velocity*=min(1.,speed_limit/max(np.linalg.norm(velocity),1e-12))
    robot=np.asarray(position)+times[:,None]*velocity
    delta=robot[None,:,:]-centers;c,s=np.cos(angles),np.sin(angles)
    local=np.stack((c*delta[:,:,0]+s*delta[:,:,1],-s*delta[:,:,0]+c*delta[:,:,1]),axis=-1)
    expanded=axes*(1.+(margin+.04)/axes[:,1])[:,None]
    radius=np.linalg.norm(local/expanded,axis=-1)
    future=radius[:,1:].min(axis=1)
    return (future<1.)&(future<radius[:,0]-1e-6)


def bypass_velocity(tangent,normal,h,frame_velocity=None):
    relative=.20*tangent+_clip_scalar(.8*(.06-h),-.08,.12)*normal
    return relative if frame_velocity is None else relative+frame_velocity


def progress_preview(state,goals,obstacles,selected,mode,config,previous,bounds):
    """A bounded unicycle reference primitive; never an applied command."""
    _check_preview_budget(config)
    dt=config['dt'];steps=max(config['horizon'],int(round(config.get('progress_horizon',4.)/dt)))
    times=np.arange(steps+1)*dt;targets=progress_targets(goals,times,dt,config)
    feeds=np.diff(targets,axis=0)/dt;feed=feeds[0]
    forecast=progress_obstacles(obstacles,times,config);obs=forecast[selected]
    centers=obs['prediction_centers'];axes=obs['prediction_axes'];angles=obs['prediction_angles']
    motion=obstacles[selected].get('guidance_motion',{})
    hypothesis_centers=[centers]
    if config.get('progress_hypotheses',True):
        for model in motion.get('models',[]):
            alternative=dict(obstacles[selected],guidance_motion=dict(stamp=motion['stamp'],weights=[1.],models=[model]))
            hypothesis_centers.append(progress_centers(alternative,times,dt))
    hypothesis_centers=np.asarray(hypothesis_centers)
    predictive=config.get('predictive_obstruction',False)
    if predictive:
        ahead=max(1,int(round(config.get('obstruction_horizon',2.)/dt)))
        ahead_times=np.arange(ahead+1)*dt;extended=np.arange(steps+ahead+1)*dt
        look_centers=[progress_centers(obstacles[selected],extended,dt)]
        if config.get('progress_hypotheses',True):
            for model in motion.get('models',[]):
                alternative=dict(obstacles[selected],guidance_motion=dict(stamp=motion['stamp'],weights=[1.],models=[model]))
                look_centers.append(progress_centers(alternative,extended,dt))
        look_centers=np.asarray(look_centers);held=np.minimum(np.arange(steps+ahead+1),len(axes)-1)
        look_axes=axes[held];look_angles=angles[held]
    direction=feed/max(np.linalg.norm(feed),1e-12);normal_line=np.array([-direction[1],direction[0]])
    release=float('inf')
    if mode=='yield':
        future=np.arange(int(round(config.get('progress_wait_horizon',6.)/dt))+1)*dt
        c=progress_centers(obstacles[selected],future,dt)
        a,b=obstacle_axes(obstacles[selected],config['horizon']);theta=obstacles[selected]['theta']
        radius=np.hypot(a*np.dot([np.cos(theta),np.sin(theta)],normal_line),
                        b*np.dot([-np.sin(theta),np.cos(theta)],normal_line))+config['margin']+.04
        lateral=(c-goals[0,:2])@normal_line
        blocked=np.flatnonzero(np.abs(lateral)<=radius)
        j=int(blocked[-1])+1 if len(blocked) else 0
        if j<len(future) and future[-1]-future[j]>=.5:release=float(future[j])
    states=np.empty((steps+1,3));states[0]=state;controls=np.zeros((steps,2));vectors=np.zeros((steps,2))
    velocity=previous[0]*np.array([np.cos(state[2]),np.sin(state[2])]);last=np.array(previous,copy=True)
    local_filter=config.get('progress_local',False) and mode in ('ccw','cw')
    aligned_hypotheses=[]
    if local_filter:
        packed=obstacle_batch(forecast,steps+1,config['gamma'])
        if config.get('align_reference_hypotheses',False) and config.get('progress_hypotheses',True):
            for i,original in enumerate(obstacles):
                if original.get('peer',False):continue
                motion=original.get('guidance_motion') or {}
                for model in motion.get('models',[]):
                    alternative=dict(original,guidance_motion=dict(stamp=motion['stamp'],weights=[1.],models=[model]))
                    aligned_hypotheses.append(dict(forecast[i],prediction_centers=progress_centers(alternative,times,dt)))
        hypothesis_batch=obstacle_batch(aligned_hypotheses,steps+1) if aligned_hypotheses else None
        v,w=np.meshgrid(np.linspace(*bounds,17),np.linspace(-config['omega_max'],config['omega_max'],17))
        choices=np.empty((3+v.size,2));choices[3:]=np.column_stack((v.ravel(),w.ravel()))
    vmax=max(abs(bounds[0]),abs(bounds[1]));omega_max=config['omega_max']
    circulation_active=False
    for j in range(steps):
        _check_preview_budget(config)
        p=states[j,:2];theta=states[j,2]
        desired=feeds[j]+1.2*(targets[j]-p)
        if mode=='yield' and times[j]<release:desired=np.zeros(2)
        if mode in ('ccw','cw'):
            c,s=np.cos(angles[j]),np.sin(angles[j]);rotation=np.array([[c,-s],[s,c]])
            local=(p-hypothesis_centers[:,j,:])@rotation;a,b=axes[j]
            h=b*(np.linalg.norm(local/[a,b],axis=1)-1)-config['margin']
            aim=targets[j]+2.*feeds[j]
            scale=1.+(config['margin']+.04)/b
            start=local/(scale*np.array([a,b]));end=(aim-hypothesis_centers[:,j,:])@rotation/(scale*np.array([a,b]))
            line=end-start;dot=np.sum(start*line,axis=1)
            fraction=np.clip(-dot/np.maximum(np.sum(line*line,axis=1),1e-12),0.,1.)
            blocked=(np.linalg.norm(start+fraction[:,None]*line,axis=1)<1.)&((fraction>1e-6)|(dot<0))
            if predictive:
                blocked=relative_obstruction(p,aim,look_centers[:,j:j+ahead+1],look_axes[j:j+ahead+1],
                    look_angles[j:j+ahead+1],ahead_times,config['margin'],vmax)
            if blocked.any():
                k=int(np.argmin(np.where(blocked,h,np.inf)))
                normal=rotation@(local[k]/np.array([a*a,b*b]));normal/=max(np.linalg.norm(normal),1e-12)
                tangent=(1 if mode=='ccw' else -1)*np.array([-normal[1],normal[0]])
                frame_velocity=((hypothesis_centers[k,j+1]-hypothesis_centers[k,j])/dt
                    if config.get('relative_avoidance_flow',False) else None)
                flow=bypass_velocity(tangent,normal,h[k],frame_velocity)
                level=_clip_scalar((.4-h[k])/.25,0.,1.);desired=(1-level)*desired+level*flow
                if j<config['horizon'] and level>1e-6:circulation_active=True
        desired*=min(1.,vmax/max(np.linalg.norm(desired),1e-12))
        velocity+=.25*(desired-velocity)
        if np.linalg.norm(velocity)<1e-8:angle=theta;sign=1.
        else:
            angle=np.arctan2(velocity[1],velocity[0]);delta=np.arctan2(np.sin(angle-theta),np.cos(angle-theta))
            sign=-1. if abs(delta)>np.pi/2 and bounds[0]<0 else 1.
            if sign<0:angle+=np.pi
        error=np.arctan2(np.sin(angle-theta),np.cos(angle-theta))
        omega=_clip_scalar(error/dt,-omega_max,omega_max)
        if config['delta_limit']:omega=_clip_scalar(omega,last[1]-config['delta_w'],last[1]+config['delta_w'])
        new_theta=theta+dt*omega;heading=np.array([np.cos(new_theta),np.sin(new_theta)])
        speed=_clip_scalar(np.dot(velocity,heading),bounds[0],bounds[1])
        if config['delta_limit']:speed=_clip_scalar(speed,last[0]-config['delta_v'],last[0]+config['delta_v'])
        if local_filter:
            # Receding-window escape only: filter the primitive against the
            # original next-node DCBF, without changing its gamma or envelope.
            choices[0]=[speed,omega];choices[1]=last;choices[2]=0.
            valid,_,angles_next=first_step_mask(states[j],choices,forecast,bounds,last,config,batch=packed,stage=j)
            if hypothesis_batch is not None:
                # Match the existing post-check h>=0 for each retained mean.
                # This does not add hypothetical-model DCBFs to the MPC.
                _,next_h,_,_=first_step_values(states[j],choices,hypothesis_batch,config['margin'],dt,stage=j)
                valid&=np.all(next_h>=-2e-6,axis=0)
            if valid.any():
                xy_velocity=choices[:,0,None]*np.column_stack((np.cos(angles_next),np.sin(angles_next)))
                score=(np.sum((xy_velocity-velocity)**2,axis=1)+.002*(choices[:,1]-last[1])**2
                    +.01*(1-np.cos(angles_next-(theta+dt*omega))))
                speed,omega=choices[int(np.argmin(np.where(valid,score,np.inf)))]
                new_theta=theta+dt*omega;heading=np.array([np.cos(new_theta),np.sin(new_theta)])
        controls[j]=[speed,omega];vectors[j]=speed*heading
        states[j+1,:2]=p+dt*vectors[j];states[j+1,2]=new_theta;last=controls[j]
    h=barrier_values(states,forecast,config['margin'])
    _check_preview_budget(config)
    hypothesis_h={}
    for i,original in enumerate(obstacles):
        motion=original.get('guidance_motion',{})
        if original.get('peer',False) or not config.get('progress_hypotheses',True):continue
        for k,model in enumerate(motion.get('models',[])):
            alternative=dict(original,guidance_motion=dict(stamp=motion['stamp'],weights=[1.],models=[model]))
            other=dict(forecast[i],prediction_centers=progress_centers(alternative,times,dt))
            hypothesis_h[original['name']+'/'+str(k)+'/'+model['mode']]=float(barrier_values(states,[other],config['margin']).min())
    n=config['horizon'];gamma=np.array([o.get('gamma',config['gamma']) for o in obstacles])[:,None]
    slack=h[:,1:n+1]-(1-gamma)*h[:,:n]
    feasible=bool(h.min(initial=np.inf)>=-2e-6 and slack.min(initial=np.inf)>=-2e-6)
    if config.get('progress_local',False) and mode not in ('ccw','cw'):feasible=False
    if hypothesis_h and min(hypothesis_h.values())<-2e-6:feasible=False
    if mode=='yield' and not np.isfinite(release):feasible=False
    error=states[:,:2]-targets;along=error[-1]@direction;lateral=error[-1]@normal_line
    headroom=max(max(abs(bounds[0]),abs(bounds[1]))-np.linalg.norm(feed),.02)
    recovery=max(0.,-along)/headroom+abs(lateral)/max(max(abs(bounds[0]),abs(bounds[1])),.02)
    cost=float(np.mean(np.sum(error**2,axis=1))+2*np.sum(error[-1]**2)+.03*recovery+
               .01*np.mean((controls[:,1]/config['omega_max'])**2))
    return dict(mode=mode,feasible=feasible,cost=cost,min_h=float(h.min(initial=np.inf)),
        min_slack=float(slack.min(initial=np.inf)),release_time=release if np.isfinite(release) else None,
        hypothesis_min_h=hypothesis_h,
        circulation_active=circulation_active,
        terminal_error=float(np.linalg.norm(error[-1])),estimated_recovery=float(recovery),
        states=states,controls=controls,vectors=vectors)


def progress_guidance(state,goals,obstacles,config,memory):
    """Compare waiting and both world-frame bypass sides using bounded previews."""
    memory.pop('progress_plan',None)
    original_obstacles=obstacles
    obstacles=[o for o in obstacles if o.get('name')!='inactive']
    candidates=[];feed=(goals[-1,:2]-goals[0,:2])/(config['horizon']*config['dt'])
    if np.linalg.norm(feed)<.02:return _legacy_continuous_guidance(state,goals,original_obstacles,config,memory)
    for i,obs in enumerate(obstacles):
        if obs.get('peer',False) or 'guidance_motion' not in obs:continue
        motion=obs['guidance_motion'];velocity=np.einsum('i,ij->j',motion['weights'],[m['velocity'] for m in motion['models']])
        speed=(max(np.linalg.norm(m['velocity']) for m in motion['models']) if config.get('progress_hypotheses',True)
               else np.linalg.norm(velocity))
        if speed<.02:continue
        h=barrier_values(np.asarray(state)[None,:],[obs],config['margin'])[0,0]
        if h<.65:candidates.append((h,obs['name'],i))
    if not candidates:
        memory.pop('progress_state',None)
        memory['progress_summary']=dict(mode='inactive',decision_id=memory.get('progress_counter',0))
        return _legacy_continuous_guidance(state,goals,original_obstacles,config,memory)
    _,name,index=min(candidates);obs=obstacles[index]
    now=float(obs['guidance_motion']['stamp']);previous=np.asarray(memory.get('progress_previous',[0.,0.]))
    bounds=tuple(memory.get('progress_bounds',(-.22,.22)))
    saved=memory.get('progress_state');reevaluate=(saved is None or saved['name']!=name or now-saved['decision_time']>=.5 or now<saved['decision_time'])
    if reevaluate:
        prior_decision=None if saved is None else dict(saved)
        begin=time.perf_counter();preview_config=config
        local_first=config.get('bounded_local_reference',False)
        search_complete=True
        if local_first:
            preview_config=dict(config,progress_horizon=config['horizon']*config['dt'],progress_local=True)
            incumbent=saved.get('selected') if saved is not None and saved['name']==name else None
            if config.get('active_side_lock',False) and (saved is None or not saved.get('side_committed',False)):
                incumbent=('ccw','cw')[memory.get('progress_counter',0)%2]
            order=[incumbent] if incumbent in ('ccw','cw') else []
            order+=[m for m in ('ccw','cw') if m not in order]
            previews={}
            for mode in order:
                try:previews[mode]=progress_preview(state,goals,obstacles,index,mode,preview_config,previous,bounds)
                except PreviewBudgetExceeded:search_complete=False;break
            if not previews:raise PreviewBudgetExceeded('No complete short reference within budget')
        else:
            previews={mode:progress_preview(state,goals,obstacles,index,mode,config,previous,bounds)
                for mode in ('direct','yield','ccw','cw')}
        valid=[p for p in previews.values() if p['feasible']]
        incumbent_side=(saved.get('selected') if saved is not None and saved['name']==name else None)
        needs_prefix=(not valid or incumbent_side in ('ccw','cw') and not previews.get(incumbent_side,{}).get('feasible',False))
        if needs_prefix and config.get('execution_backup',False) and not local_first:
            local_config=dict(config,progress_horizon=config['horizon']*config['dt'],progress_local=True)
            local_previews={mode:progress_preview(state,goals,obstacles,index,mode,local_config,previous,bounds)
                for mode in ('direct','yield','ccw','cw')}
            if not valid or incumbent_side in ('ccw','cw') and local_previews[incumbent_side]['feasible']:
                preview_config=local_config;previews=local_previews
                valid=[p for p in previews.values() if p['feasible']]
        selected=min(valid,key=lambda p:p['cost'])['mode'] if valid else 'legacy'
        switch_time=now
        if saved is not None and saved['name']==name:
            incumbent=previews.get(saved['selected'])
            switch_time=saved['switch_time']
            can_hold=not config.get('active_side_lock',False) or saved.get('side_committed',False)
            if can_hold and incumbent is not None and incumbent['feasible'] and selected!=saved['selected']:
                advantage=incumbent['cost']-previews[selected]['cost']
                if now-switch_time<.8 or advantage<max(.03,.15*incumbent['cost']):selected=saved['selected']
            # Keep a feasible circulation side while direct recovery is blocked.
            # A failed long extrapolation alone must not reverse a valid prefix.
            if (can_hold and config.get('execution_backup',False) and saved['selected'] in ('ccw','cw')
                    and incumbent is not None and incumbent['feasible'] and not previews.get('direct',{}).get('feasible',False)
                    and (preview_config.get('progress_local',False) or
                         incumbent['cost']<=2.*min(p['cost'] for p in valid)+.25)):
                selected=saved['selected']
            if selected!=saved['selected']:switch_time=now
        keep_commit=bool(saved is not None and saved['name']==name and saved.get('side_committed',False) and saved['selected']==selected)
        saved=dict(name=name,selected=selected,decision_time=now,switch_time=switch_time,local=preview_config.get('progress_local',False),
            decision_id=memory.get('progress_counter',0)+1,search_complete=search_complete,
            side_committed=bool(previews.get(selected,{}).get('circulation_active',False) and (search_complete or keep_commit)) if config.get('active_side_lock',False) else True)
        memory['progress_counter']=saved['decision_id'];memory['progress_state']=saved
        memory['progress_decision']=dict(saved,previous_decision=prior_decision,state=np.asarray(state).tolist(),goals=np.asarray(goals).tolist(),
            previous=previous.tolist(),bounds=list(bounds),selected_obstacle=index,
            config=dict({k:config[k] for k in ('dt','horizon','margin','gamma','omega_max','delta_limit','delta_v','delta_w')},
                        progress_horizon=preview_config.get('progress_horizon',4.),progress_wait_horizon=config.get('progress_wait_horizon',6.),
                        progress_local=preview_config.get('progress_local',False),
                        progress_side_lock=config.get('execution_backup',False),
                        progress_side_release=config.get('execution_backup',False),
                        bounded_local_reference=local_first,
                        align_reference_hypotheses=config.get('align_reference_hypotheses',False),
                        predictive_obstruction=config.get('predictive_obstruction',False),
                        obstruction_horizon=config.get('obstruction_horizon',2.),active_side_lock=config.get('active_side_lock',False),
                        relative_avoidance_flow=config.get('relative_avoidance_flow',False),
                        active_guidance_only=config.get('active_guidance_only',False),
                        progress_hypotheses=config.get('progress_hypotheses',True),progress_abstain=config.get('progress_abstain',True)),
            obstacles=[dict(name=o['name'],center=np.asarray(o['center']).tolist(),a=o['a'],b=o['b'],theta=o['theta'],
                gamma=o.get('gamma',config['gamma']),prediction_centers=np.asarray(o.get('prediction_centers',np.tile(o['center'],(config['horizon']+1,1)))).tolist(),
                prediction_axes=np.array([obstacle_axes(o,j) for j in range(config['horizon']+1)]).tolist(),
                prediction_angles=obstacle_angles(o,config['horizon']+1).tolist(),peer=bool(o.get('peer',False)),guidance_motion=o.get('guidance_motion')) for o in obstacles],
            previews={mode:{k:v for k,v in p.items() if k not in ('states','controls','vectors')} for mode,p in previews.items()},
            decision_ms=1000*(time.perf_counter()-begin))
    mode=saved['selected']
    memory['progress_summary']=dict(mode=mode,decision_id=saved['decision_id'],obstacle=name,
        preview_scope='mpc_window' if saved.get('local',False) else 'long',search_complete=saved.get('search_complete',True))
    if mode=='legacy':
        if config.get('progress_abstain',True):
            memory['progress_summary']['mode']='tracking_only'
            return np.zeros((config['horizon'],2)),0.
        return _legacy_continuous_guidance(state,goals,original_obstacles,config,memory)
    preview=(previews[mode] if reevaluate else progress_preview(state,goals,obstacles,index,mode,
        dict(config,progress_horizon=config['horizon']*config['dt'],progress_local=saved.get('local',False)),previous,bounds))
    if not preview['feasible']:
        if config.get('progress_abstain',True):
            memory['progress_summary']['mode']='tracking_only_recheck'
            return np.zeros((config['horizon'],2)),0.
        memory['progress_summary']['mode']='legacy_recheck'
        return _legacy_continuous_guidance(state,goals,original_obstacles,config,memory)
    n=config['horizon']
    memory['progress_plan']=dict(controls=preview['controls'][:n].copy(),
        states=preview['states'][:n+1].copy(),plan_controls=preview['vectors'][:n].copy(),mode=mode)
    memory['progress_summary']['circulation_active']=bool(preview.get('circulation_active',False))
    # A feasible nominal-tracking prefix remains useful as a checked backup,
    # but must not automatically acquire the strong bypass velocity/heading
    # penalty (or its larger angular-increment weight).
    if config.get('active_guidance_only',False) and not preview.get('circulation_active',False):
        memory['progress_summary']['mode']='tracking_only_inactive'
        return np.zeros((n,2)),0.
    if config.get('execution_backup',False):
        return preview['vectors'][:n],1.,preview['states'][1:n+1,2].copy()
    return preview['vectors'][:n],1.


def rear_pass_guidance(state,goals,obstacles,config,memory):
    """CV crossing candidate: prefer a bounded rear crossing, otherwise yield.

    Longer rollouts rank soft passing order only. Their axes are held at the
    last hard-window envelope unless explicit longer geometry is supplied.
    Only the original N-step prefix is a checked MPC backup; no long-horizon
    safety guarantee or obstacle-negative-velocity command is implied.
    """
    n=config['horizon'];dt=config['dt'];steps=max(n,int(round(config.get('rear_preview_seconds',6.)/dt)))
    times=np.arange(steps+1)*dt;targets=progress_targets(goals,times,dt,config)
    feed=(goals[1,:2]-goals[0,:2])/dt if config.get('curved_reference',False) else (goals[-1,:2]-goals[-2,:2])/dt;speed=float(np.linalg.norm(feed))
    memory.pop('progress_plan',None)
    def abstain(mode,static=False):
        memory['rear_summary']=dict(mode=mode,hard_steps=n,soft_seconds=steps*dt)
        if static:
            memory.pop('rear_selected',None)
            return _legacy_continuous_guidance(state,goals,obstacles,config,memory)
        memory.pop('guide_index',None)
        return _stationary_guidance(state,goals,obstacles,config,memory)
    if speed<.02:return abstain('nominal_slow',True)
    forward=feed/speed;normal=np.array([-forward[1],forward[0]])
    moving=[]
    for index,o in enumerate(obstacles):
        if o.get('peer',False) or not o.get('dynamic',False):continue
        c=progress_centers(o,np.array([0.,dt]),dt);velocity=(c[1]-c[0])/dt;vnorm=np.linalg.norm(velocity)
        if vnorm>.03 and abs(np.dot(velocity/vnorm,normal))>.7:moving.append((index,velocity/vnorm))
    if not moving:return abstain('not_crossing',True)
    active=[o for o in obstacles if o.get('name')!='inactive']
    extended=progress_obstacles(active,times,config)
    for original,item in zip(active,extended):
        if 'rear_prediction_centers' in original:
            item['prediction_centers']=np.asarray(original['rear_prediction_centers'])[:steps+1]
        if 'rear_prediction_axes' in original:
            item['prediction_axes']=np.asarray(original['rear_prediction_axes'])[:steps+1]
    packed=obstacle_batch(extended,steps+1,config['gamma'])
    index,direction=min(moving,key=lambda item:np.linalg.norm(state[:2]-np.asarray(obstacles[item[0]]['center']))-obstacles[item[0]]['a'])
    obs=obstacles[index];k=next(k for k,x in enumerate(active) if x['name']==obs['name'])
    center=packed.centers[k];axes=packed.axes[k];c,s=packed.cosine[k],packed.sine[k]
    effective=axes*(1+config['margin']/axes[:,1,None])
    def support(vector):
        return np.sqrt((effective[:,0]*(c*vector[0]+s*vector[1]))**2+(effective[:,1]*(-s*vector[0]+c*vector[1]))**2)
    along_support=support(forward);normal_support=support(normal)
    previous=np.asarray(memory.get('progress_previous',np.zeros(2)),float)
    bounds=memory.get('progress_bounds',[-.22,.22]);vmax=min(.22,bounds[1])
    if vmax<=0:return abstain('no_forward_speed')
    # Direct, full hold, short waits and bounded initial arcs, followed by
    # pursuit of the ORIGINAL moving reference. No shifted evaluation target.
    primitives=[(vmax,0.,0.),(0.,0.,steps*dt)]
    primitives.extend((0.,0.,d) for d in (.8,1.6,2.4))
    primitives.extend((v,w,d) for v in (.12,.18,vmax) for w in (-1.,-.6,-.3,0.,.3,.6,1.) for d in (.8,1.6,2.4,3.2))
    count=len(primitives);old=memory.get('rear_selected');now=max((o.get('guidance_motion') or {}).get('stamp',0.) for o in obstacles)
    carry=None
    if old is not None:
        shift=max(1,int(round((now-old['stamp'])/dt)))
        if shift<len(old['controls']):carry=np.vstack((old['controls'][shift:],np.tile(old['controls'][-1],(shift,1))))
    size=count+int(carry is not None);states=np.zeros((size,steps+1,3));states[:,0]=state
    controls=np.zeros((size,steps,2));last=np.tile(previous,(size,1));spec=np.asarray(primitives)
    lane_offset=np.zeros(count);was_initial=np.ones(count,dtype=bool)
    for j in range(steps):
        _check_preview_budget(config)
        initial=j*dt<spec[:,2]
        capture=was_initial&(~initial)
        lane_offset[capture]=((states[:count,j,:2]-targets[j])@normal)[capture]
        passed=(states[:count,j,:2]-center[j])@forward>along_support[j]+.05
        object_clear=(np.dot(center[j]-targets[j],normal)*np.sign(np.dot(direction,normal))>normal_support[j]+.05)
        lateral=np.where(passed|object_clear,0.,lane_offset)
        local_target=targets[j+1]+lateral[:,None]*normal
        desired=feed+1.2*(local_target-states[:count,j,:2])
        angle=np.arctan2(desired[:,1],desired[:,0]);error=np.arctan2(np.sin(angle-states[:count,j,2]),np.cos(angle-states[:count,j,2]))
        v=np.minimum(vmax,np.linalg.norm(desired,axis=1))*np.maximum(np.cos(error),0.)
        w=np.clip(2.5*error,-config['omega_max'],config['omega_max'])
        v=np.where(initial,np.minimum(spec[:,0],vmax),v);w=np.where(initial,spec[:,1],w);was_initial=initial
        controls[:count,j,0]=last[:count,0]+.35*(v-last[:count,0])
        controls[:count,j,1]=last[:count,1]+.35*(w-last[:count,1])
        if carry is not None:controls[-1,j]=carry[j]
        controls[:,j,0]=np.clip(controls[:,j,0],max(0.,bounds[0]),vmax)
        controls[:,j,1]=np.clip(controls[:,j,1],-config['omega_max'],config['omega_max'])
        if config['delta_limit']:
            controls[:,j]=np.clip(controls[:,j],last-[config['delta_v'],config['delta_w']],last+[config['delta_v'],config['delta_w']])
        states[:,j+1,2]=states[:,j,2]+dt*controls[:,j,1]
        states[:,j+1,:2]=states[:,j,:2]+dt*controls[:,j,0,None]*np.column_stack((np.cos(states[:,j+1,2]),np.sin(states[:,j+1,2])))
        last=controls[:,j]
    _check_preview_budget(config)
    def values(batch):
        length=batch.centers.shape[1];delta=states[None,:,:length,:2]-batch.centers[:,None,:,:]
        c,s=batch.cosine[:,None,:],batch.sine[:,None,:];axes=batch.axes[:,None,:,:]
        local=np.stack((c*delta[:,:,:,0]+s*delta[:,:,:,1],-s*delta[:,:,:,0]+c*delta[:,:,:,1]),axis=-1)
        return axes[:,:,:,1]*(np.sqrt(np.sum((local/axes)**2,axis=-1)+1e-12)-1)-config['margin']
    soft_h=values(packed);hard=obstacle_batch(obstacles,n+1,config['gamma']);hard_h=values(hard)
    hard_slack=hard_h[:,:,1:]-(1-hard.gamma[:,None,None])*hard_h[:,:,:-1]
    feasible=(np.min(soft_h,axis=(0,2))>=.02)&(np.min(hard_slack,axis=(0,2))>=-2e-6)
    memory['guide_index']=index
    relative=states[:,:,:2]-center[None,:,:];along=relative@forward
    crossed=(along[:,1:]>=0)&(along[:,:-1]<0);already=along[:,0]>=0
    has=crossed.any(axis=1)|already;gate=np.where(already,0,np.argmax(crossed,axis=1)+1)
    rear=np.einsum('ij,j->i',relative[np.arange(size),gate],direction)
    behind=has&(rear<=-support(direction)[gate]-.02)
    direct_safe=bool(feasible[0])
    cleared=(np.dot(obs['center']-goals[0,:2],normal)*np.sign(np.dot(direction,normal))>support(normal)[0]+.05
             or np.dot(state[:2]-obs['center'],forward)>support(forward)[0]+.05)
    if direct_safe and (old is None or old['name']!=obs['name'] or cleared):
        memory.pop('rear_selected',None);return abstain('released' if cleared else 'direct_clear')
    options=feasible&behind;mode='rear'
    if not options.any():
        waiting=np.zeros(size,dtype=bool);waiting[1:5]=True
        if carry is not None and old.get('mode')=='yield':waiting[-1]=True
        options=feasible&(~has)&waiting;mode='yield'
    if not options.any():
        memory.pop('rear_selected',None);return abstain('no_feasible_reference')
    error=states[:,:,0:2]-targets[None,:,:]
    score=np.mean(np.sum(error**2,axis=2),axis=1)+.25*np.sum(error[:,-1]**2,axis=1)
    score+=.01*np.sum(np.diff(np.concatenate((np.tile(previous,(size,1))[:,None,:],controls),axis=1),axis=1)**2,axis=(1,2))
    score+=.03*np.where(has,gate*dt,steps*dt)
    selected=int(np.argmin(np.where(options,score,np.inf)));kept=False
    if carry is not None and options[-1] and score[-1]<=score[selected]+max(.02,.1*score[selected]):selected=size-1;kept=True
    chosen=controls[selected];predicted=states[selected]
    vectors=chosen[:n,0,None]*np.column_stack((np.cos(predicted[1:n+1,2]),np.sin(predicted[1:n+1,2])))
    memory['progress_plan']=dict(controls=chosen[:n].copy(),states=predicted[:n+1].copy(),plan_controls=vectors.copy(),mode='rear_'+mode)
    memory['rear_selected']=dict(stamp=now,controls=chosen.copy(),name=obs['name'],mode=mode)
    memory['rear_summary']=dict(mode=mode,obstacle=obs['name'],feasible=int(feasible.sum()),rear_candidates=int((feasible&behind).sum()),
        candidates=size,kept=kept,soft_seconds=steps*dt,hard_steps=n,gate_seconds=float(gate[selected]*dt) if has[selected] else None,
        rear_offset=float(rear[selected]) if has[selected] else None,far_axes='held_final_hard_envelope_unless_supplied')
    return vectors,1.,predicted[1:n+1,2].copy()


_SPATIAL_ROLLOUT_FUNCTIONS={}


def _spatial_rollout_function(count,steps,dt,allow_build=True):
    """CasADi evaluation graph for the SAME reference recurrence, not an NLP.

    Construction is confined to startup/offline work. Online evaluation runs
    inside CasADi's native engine; it has no solver, new variables or new model.
    """
    key=(count,steps,float(dt))
    if key in _SPATIAL_ROLLOUT_FUNCTIONS:return _SPATIAL_ROLLOUT_FUNCTIONS[key]
    if not allow_build:raise PreviewBudgetExceeded('Reference evaluation graph was not warmed')
    initial=ca.MX.sym('initial',3);previous=ca.MX.sym('previous',2)
    targets=ca.MX.sym('targets',steps+1,2);center=ca.MX.sym('center',steps+1,2)
    support=ca.MX.sym('support',steps+1);forward=ca.MX.sym('forward',2);normal=ca.MX.sym('normal',2)
    descriptor=ca.MX.sym('descriptor',count,6);limits=ca.MX.sym('limits',8)
    start,duration,y0,dy0,target,returning=[descriptor[:,i] for i in range(6)]
    lower,upper,omega,delta_enabled,dv,dw,speed,now=[limits[i] for i in range(8)]
    vmax=ca.fmin(.22,upper)
    clip=lambda x,lo,hi:ca.fmin(ca.fmax(x,lo),hi)

    def curve(age,length,begin_y,begin_dy,end_y):
        q=clip(age/length,0.,1.)
        blend=10*q**3-15*q**4+6*q**5
        derivative=(30*q**2-60*q**3+30*q**4)/length
        basis=q-6*q**3+8*q**4-3*q**5
        basis_derivative=1-18*q**2+32*q**3-15*q**4
        value=begin_y+ca.times(end_y-begin_y,blend)+ca.times(length*begin_dy,basis)
        rate=ca.times(end_y-begin_y,derivative)+ca.times(begin_dy,basis_derivative)
        return value,ca.if_else(age>=length,0.,rate)

    p=ca.repmat(initial.T,count,1);last=ca.repmat(previous.T,count,1)
    captured=ca.MX.zeros(count,1);return_at=ca.MX.zeros(count,1);states=[p];controls=[]
    for j in range(steps):
        desired_y,desired_dy=curve(now+(j+1)*dt-start,duration,y0,dy0,target)
        passed=ca.mtimes(p[:,:2]-ca.repmat(center[j,:],count,1),forward)>support[j]+.12
        capture=ca.logic_and(ca.logic_and(passed,returning<.5),
            ca.logic_and(now+j*dt-start>=duration,ca.logic_not(captured)))
        return_at=ca.if_else(capture,j*dt,return_at);captured=ca.logic_or(captured,capture)
        ry,rv=curve((j+1)*dt-return_at,6.,target,0.,0.)
        desired_y=ca.if_else(captured,ry,desired_y);desired_dy=ca.if_else(captured,rv,desired_dy)
        along=ca.mtimes(ca.repmat(targets[j+1,:],count,1)-p[:,:2],forward)
        across=ca.mtimes(p[:,:2]-ca.repmat(targets[j+1,:],count,1),normal)
        vx=clip(speed+.6*along,.10,vmax);vy=desired_dy+1.2*(desired_y-across)
        velocity=ca.mtimes(vx,forward.T)+ca.mtimes(vy,normal.T)
        angle=ca.atan2(velocity[:,1],velocity[:,0])
        error=ca.atan2(ca.sin(angle-p[:,2]),ca.cos(angle-p[:,2]))
        v=ca.times(ca.fmin(vmax,ca.sqrt(ca.sum2(velocity**2))),ca.fmax(ca.cos(error),0.))
        w=clip(3.*error,-ca.fmin(.9,omega),ca.fmin(.9,omega))
        raw=last+(dt/(.2+dt))*(ca.horzcat(v,w)-last)
        u=ca.horzcat(clip(raw[:,0],ca.fmax(0.,lower),vmax),clip(raw[:,1],-omega,omega))
        bounded_delta=ca.horzcat(clip(u[:,0],last[:,0]-dv,last[:,0]+dv),
                                 clip(u[:,1],last[:,1]-dw,last[:,1]+dw))
        u=ca.if_else(delta_enabled>.5,bounded_delta,u)
        heading=p[:,2]+dt*u[:,1]
        point=p[:,:2]+dt*ca.times(ca.repmat(u[:,0],1,2),ca.horzcat(ca.cos(heading),ca.sin(heading)))
        p=ca.horzcat(point,heading);last=u;states.append(p);controls.append(u)
    function=ca.Function('spatial_reference_%d_%d'%(count,steps),
        [initial,previous,targets,center,support,forward,normal,descriptor,limits],
        [ca.horzcat(*states),ca.horzcat(*controls)])
    _SPATIAL_ROLLOUT_FUNCTIONS[key]=function
    return function


def warm_spatial_rollouts(config):
    steps=max(config['horizon'],round(config.get('spatial_preview_seconds',8.)/config['dt']))
    counts=(19,20,21,23,24) if config.get('spatial_predictive_return',False) else (19,20,21)
    for count in counts:
        _spatial_rollout_function(count,steps,config['dt'])
        if config.get('curved_reference',False):
            from mpc_dcbf_curve_reference import build
            build(count,steps,config['dt'],bool(config.get('curved_lifecycle',False)))
    if config.get('curved_lifecycle',False):
        from mpc_dcbf_curve_reference import build
        for count in (4,5):build(count,steps,config['dt'],True)
    if config.get('peer_recovery_corridor',False):
        recovery_steps=max(config['horizon'],round(3./config['dt']))
        for count in (5,6):_spatial_rollout_function(count,recovery_steps,config['dt'])


def _spatial_rollout_compiled(state,previous,targets,center,along_support,forward,normal,speed,now,
                              start,duration,initial_y,initial_dy,target_y,returning,bounds,config,steps):
    _check_preview_budget(config)
    if config.get('curved_reference',False):
        from mpc_dcbf_curve_reference import evaluate
        result=evaluate(state,previous,targets,center,along_support,now,start,duration,initial_y,initial_dy,target_y,returning,bounds,config,steps)
        _check_preview_budget(config)
        return result
    function=_spatial_rollout_function(len(start),steps,config['dt'],
        allow_build=config.get('_preview_deadline') is None)
    descriptors=np.column_stack((start,duration,initial_y,initial_dy,target_y,returning))
    limits=[*bounds,config['omega_max'],float(config['delta_limit']),config['delta_v'],config['delta_w'],speed,now]
    states,controls=function(state,previous,targets,center,along_support,forward,normal,descriptors,limits)
    _check_preview_budget(config)
    return (np.asarray(states).reshape(len(start),steps+1,3),
            np.asarray(controls).reshape(len(start),steps,2))


def _spatial_rollout_numpy(state,previous,targets,center,along_support,forward,normal,speed,now,
                           start,duration,initial_y,initial_dy,target_y,returning,bounds,config,steps):
    if config.get('curved_reference',False):
        return _spatial_rollout_compiled(state,previous,targets,center,along_support,forward,normal,speed,now,
            start,duration,initial_y,initial_dy,target_y,returning,bounds,config,steps)
    count=len(start);dt=config['dt'];times=np.arange(steps+1)*dt;vmax=min(.22,bounds[1])
    return_at = np.full(count, np.inf)
    states = np.empty((count, steps + 1, 3)); states[:, 0] = state
    controls = np.empty((count, steps, 2)); last = np.tile(previous, (count, 1))

    def curve(age, length, begin_y, begin_dy, end_y):
        q = np.clip(age / length, 0., 1.)
        blend = 10*q**3 - 15*q**4 + 6*q**5
        derivative = (30*q**2 - 60*q**3 + 30*q**4) / length
        basis = q - 6*q**3 + 8*q**4 - 3*q**5
        basis_derivative = 1 - 18*q**2 + 32*q**3 - 15*q**4
        value = begin_y + (end_y-begin_y)*blend + length*begin_dy*basis
        rate = (end_y-begin_y)*derivative + begin_dy*basis_derivative
        return value, np.where(age >= length, 0., rate)

    for j in range(steps):
        _check_preview_budget(config)
        age = now + times[j+1] - start
        desired_y, desired_dy = curve(age, duration, initial_y, initial_dy, target_y)
        future_passed = ((states[:, j, :2] - center[j]) @ forward > along_support[j] + .12)
        capture = future_passed & (~returning) & (now + times[j] - start >= duration) & ~np.isfinite(return_at)
        return_at[capture] = times[j]
        future_return = np.isfinite(return_at)
        if future_return.any():
            ry, rv = curve(times[j+1]-return_at[future_return], 6., target_y[future_return], 0., 0.)
            desired_y[future_return], desired_dy[future_return] = ry, rv
        along_error = (targets[j+1] - states[:, j, :2]) @ forward
        across = (states[:, j, :2] - targets[j+1]) @ normal
        # Positive speed belongs to candidate construction only. The actual
        # optimizer and emergency control retain their original signed bounds.
        vx = np.clip(speed + .6*along_error, .10, vmax)
        vy = desired_dy + 1.2*(desired_y - across)
        velocity = vx[:, None]*forward + vy[:, None]*normal
        angle = np.arctan2(velocity[:, 1], velocity[:, 0])
        error = np.arctan2(np.sin(angle-states[:, j, 2]), np.cos(angle-states[:, j, 2]))
        v = np.minimum(vmax, np.linalg.norm(velocity, axis=1))*np.maximum(np.cos(error), 0.)
        w = np.clip(3.*error, -min(.9, config['omega_max']), min(.9, config['omega_max']))
        controls[:, j] = last + (dt/(.2+dt))*(np.column_stack((v, w))-last)
        controls[:, j, 0] = np.clip(controls[:, j, 0], max(0., bounds[0]), vmax)
        controls[:, j, 1] = np.clip(controls[:, j, 1], -config['omega_max'], config['omega_max'])
        if config['delta_limit']:
            controls[:, j] = np.clip(controls[:, j], last-[config['delta_v'], config['delta_w']], last+[config['delta_v'], config['delta_w']])
        states[:, j+1, 2] = states[:, j, 2] + dt*controls[:, j, 1]
        states[:, j+1, :2] = states[:, j, :2] + dt*controls[:, j, 0, None]*np.column_stack((np.cos(states[:, j+1, 2]), np.sin(states[:, j+1, 2])))
        last = controls[:, j]
    _check_preview_budget(config)

    return states,controls


def spatial_lateral_extras(config):
    """Planning clearance choices outside the unchanged inflated safe ellipse."""
    levels=np.asarray(config.get('spatial_lateral_extras',(.12,.22,.32)),float)
    if levels.shape!=(3,) or not np.isfinite(levels).all() or np.any(levels<0) or np.any(np.diff(levels)<0):
        raise ValueError('Expected three finite nonnegative ordered spatial_lateral_extras')
    return levels


def ellipse_section_offsets(targets,centers,axes,cosine,sine,normal):
    """Lateral roots of already safety-inflated ellipses at nominal forward nodes.

    This constructs soft candidates only. The actual unicycle trajectory can
    differ in longitudinal progress, so original full/prefix checks still apply.
    """
    delta=np.asarray(targets)-np.asarray(centers);axes=np.asarray(axes)
    c,s=np.asarray(cosine),np.asarray(sine);normal=np.asarray(normal)
    local=np.column_stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]))
    normals=np.broadcast_to(normal,local.shape)
    direction=np.column_stack((c*normals[:,0]+s*normals[:,1],-s*normals[:,0]+c*normals[:,1]))
    aa=np.sum((direction/axes)**2,axis=1)
    bb=2*np.sum(local*direction/axes**2,axis=1)
    cc=np.sum((local/axes)**2,axis=1)-1.
    discriminant=bb*bb-4*aa*cc;contact=discriminant>=0.
    if not contact.any():return dict(positive=0.,negative=0.,contact_steps=0)
    root=np.sqrt(discriminant[contact]);upper=(-bb[contact]+root)/(2*aa[contact]);lower=(-bb[contact]-root)/(2*aa[contact])
    return dict(positive=max(0.,float(upper.max())),negative=max(0.,float(-lower.min())),contact_steps=int(contact.sum()))


def spatial_activation_measurement(state,goals,obstacles,config,memory):
    """Metre-valued CBF h on the current state and bounded nominal rollout.

    This gates ONLY the auxiliary reference, never the original hard safety
    constraints. For an ellipse h is the existing scaled distance, not exact
    Euclidean surface clearance. Peer envelopes are explicitly excluded.
    """
    threshold=float(config.get('spatial_activation_threshold',-1.))
    seconds=float(config.get('spatial_activation_preview_seconds',1.))
    if not np.isfinite(threshold) or threshold<0:raise ValueError('Expected nonnegative activation threshold')
    limit=max(config['horizon']*config['dt'],float(config.get('spatial_preview_seconds',8.)))
    if not np.isfinite(seconds) or not 0<=seconds<=limit+1e-9:
        raise ValueError('Activation preview must stay within the existing soft reference window')
    active=[o for o in obstacles if o.get('name')!='inactive' and not o.get('peer',False)]
    if not active:return dict(current_min_h=None,predicted_min_h=None,predicted_steps=0,triggered=False)
    steps=max(0,int(round(seconds/config['dt'])));dt=config['dt']
    times=np.arange(steps+1)*dt;targets=progress_targets(goals,times,dt,config)
    forecast=active
    if steps>config['horizon']:
        # Auxiliary trigger only: extend existing means, hold final hard axes.
        # Preserve supplied original MPC centres exactly at every hard node.
        forecast=progress_obstacles(active,times,config)
        original=obstacle_batch(active,config['horizon']+1,config['gamma'])
        for i,obs in enumerate(forecast):
            obs['prediction_centers'][:config['horizon']+1]=original.centers[i]
    bounds=memory.get('progress_bounds',[-.22,.22]);previous=np.asarray(memory.get('progress_previous',np.zeros(2)),float)
    point=np.asarray(state,float).copy();states=[point.copy()];last=previous.copy()
    for j in range(steps):
        feed=(targets[j+1]-targets[j])/dt
        desired=feed+1.2*(targets[j+1]-point[:2])
        angle=np.arctan2(desired[1],desired[0]);error=np.arctan2(np.sin(angle-point[2]),np.cos(angle-point[2]))
        command=np.array([np.clip(np.linalg.norm(desired)*np.cos(error),*bounds),
                          np.clip(3.*error,-config['omega_max'],config['omega_max'])])
        command=last+(dt/(.2+dt))*(command-last)
        if config['delta_limit']:command=np.clip(command,last-[config['delta_v'],config['delta_w']],last+[config['delta_v'],config['delta_w']])
        point=rollout(point,command[None],dt)[1];states.append(point.copy());last=command
    values=barrier_values(np.asarray(states),forecast,config['margin'])
    current=float(values[:,0].min());predicted=float(values.min())
    distances=values;metric=config.get('spatial_activation_metric','cbf_h')
    if metric=='euclidean':
        from mpc_dcbf_compact_distance import exterior_gaps
        distances=exterior_gaps(np.asarray(states),forecast,config)
    elif metric!='cbf_h':raise ValueError('Unknown soft activation metric')
    details=[dict(name=o['name'],current_min_h=float(h[0]),predicted_min_h=float(h.min())) for o,h in zip(active,values)]
    if metric=='euclidean':
        for row,d in zip(details,distances):row.update(current_trigger_distance=float(d[0]),predicted_trigger_distance=float(d.min()))
    extra={} if metric=='cbf_h' else dict(trigger_metric='euclidean_exterior_safe_ellipse',
        current_trigger_distance=float(distances[:,0].min()),predicted_trigger_distance=float(distances.min()))
    return dict(current_min_h=current,predicted_min_h=predicted,predicted_steps=steps,
                obstacles=details,**extra,
                triggered=float(distances.min())<=threshold+1e-9,threshold=threshold,numerical_tolerance=1e-9,
                hard_steps=config['horizon'],preview_seconds=steps*dt,
                prediction_scope='original_hard_window' if steps<=config['horizon'] else 'soft_mean_extension_held_hard_axes')


def spatial_shift_durations(config):
    """Three positive side-shift times; preserve compiled candidate dimensions."""
    values=np.asarray(config.get('spatial_shift_durations',(4.5,6.,7.5)),float)
    if (values.shape!=(3,) or not np.isfinite(values).all()
            or np.any(values<=0) or np.any(np.diff(values)<0)):
        raise ValueError('Expected three finite positive ordered spatial_shift_durations')
    return values


def spatial_return_durations(config):
    values=np.asarray(config.get('spatial_return_durations',(3.,4.5,6.)),float)
    if (values.shape!=(3,) or not np.isfinite(values).all()
            or np.any(values<=0) or np.any(np.diff(values)<0)):
        raise ValueError('Expected three finite positive ordered spatial_return_durations')
    return values


def intent_recipient_counts(goals,obstacles,forward,normal):
    """Count nominal peers affected by the existing directed support rule."""
    now=max((float(o.get('coordination_stamp',0.)) for o in obstacles if o.get('peer',False)),default=0.)
    counts={-1:0,1:0};sources=[];yaw=math.atan2(forward[1],forward[0])
    for obs in obstacles:
        packet=obs.get('formation_intent')
        if not obs.get('peer',False) or packet is None or not validate_formation_intent(packet,now)[0]:continue
        p=np.asarray(packet,float)
        if abs(math.atan2(math.sin(p[5]-yaw),math.cos(p[5]-yaw)))>.15:continue
        relative=p[3:5]-goals[0,:2]
        if abs(relative@forward)>.90:continue
        for side in (-1,1):counts[side]+=int(float(relative@normal)*side>=-.02)
        sources.append(obs['name'])
    return counts,sources


def spatial_pass_guidance(state,goals,obstacles,config,memory):
    if config.get('curved_lifecycle',False):memory['spatial_request_valid']=False
    threshold=float(config.get('spatial_activation_threshold',-1.))
    if threshold<0:return _spatial_pass_guidance_active(state,goals,obstacles,config,memory)
    gate=spatial_activation_measurement(state,goals,obstacles,config,memory)
    if config.get('spatial_focus_by_risk',False):
        memory['spatial_activation_gate']=gate
        memory.pop('spatial_focus_selection',None)
    latched=bool(memory.get('spatial_activation_active',False))
    if gate['triggered']:latched=True
    if gate['current_min_h'] is None:latched=False;memory.pop('spatial_selected',None)
    if latched and not memory.get('spatial_selected') and not gate['triggered']:
        distance=gate.get('predicted_trigger_distance',gate['predicted_min_h'])
        if distance is not None and distance>threshold+.05:
            latched=False
    memory['spatial_activation_active']=latched
    gate.update(active=latched,latched=latched and not gate['triggered'])
    if not latched:
        memory.pop('return_admission_previous',None)
        memory.pop('return_admission_external',None)
        memory.pop('progress_plan',None);memory['guide_index']=None
        memory['guide_level']=0.;memory.pop('guide_vector',None)
        memory['spatial_summary']=dict(mode='activation_inactive',activation=gate)
        return np.zeros((config['horizon'],2)),0.
    result=_spatial_pass_guidance_active(state,goals,obstacles,config,memory)
    summary=memory.setdefault('spatial_summary',{})
    if config.get('spatial_focus_by_risk',False) and memory.get('spatial_focus_selection'):
        summary['focus_selection']=memory['spatial_focus_selection']
    if summary.get('mode') in ('returned_to_timed_path','no_observed_target'):
        memory['spatial_activation_active']=False
        gate['released']=True
    summary['activation']=gate
    return result


def local_return_retime_allowed(config,memory):
    return (bool(config.get('intent_return_retime',False))
        and config.get('intent_return_retime_scope','both')!='cohort'
        and not (config.get('intent_single_return_owner',False)
                 and memory.get('intent_return_owner')=='cohort'
                 and memory.get('intent_cohort_curve') is not None))


def earlier_return_index(descriptors, qualified, scores, old_index, now):
    """Only already qualified, no-worse-score returns finishing >=0.5 s earlier."""
    old=descriptors[old_index]
    if not old['returning'] or now-old['start']<.5:return None
    deadline=old['start']+old['duration']-.5
    candidates=[j for j in qualified if descriptors[j]['start']+descriptors[j]['duration']<=deadline+1e-9
                and scores[j]<=scores[old_index]+1e-12]
    return min(candidates,key=lambda j:scores[j]) if candidates else None


def return_forecast_stability(states, current_values, active, previous, stamp, config):
    """Reserve the magnitude of the last aligned external-model update."""
    if previous is None:
        return dict(assessed=False, reason='missing_previous_external_model')
    elapsed = stamp - previous['stamp']
    dt = config['dt']
    if not 0 < elapsed <= 1.5 * dt + 1e-8:
        return dict(assessed=False, reason='forecast_timestamps_not_consecutive')
    old_by_name = {o['name']: o for o in previous['obstacles']}
    if set(old_by_name) != {o['name'] for o in active}:
        return dict(assessed=False, reason='external_track_set_changed')
    times = np.arange(states.shape[1]) * dt
    overlap = times + elapsed <= times[-1] + 1e-8
    if not overlap.any():
        return dict(assessed=False, reason='no_common_preview_nodes')
    old_extended = progress_obstacles([old_by_name[o['name']] for o in active],
                                      times[overlap] + elapsed, config)
    old_batch = obstacle_batch(old_extended, int(overlap.sum()), config['gamma'])
    old_values = np.stack([_batch_values(path[overlap, :2], old_batch, config['margin'])
                           for path in states], axis=1)
    current_overlap = current_values[:, :, overlap]
    reserved = np.minimum(current_values.min(axis=(0, 2)),
                          (current_overlap - np.abs(current_overlap-old_values)).min(axis=(0, 2)))
    return dict(assessed=True, reserved_min_h=reserved.tolist(),
                overlap_nodes=int(overlap.sum()), overlap_end=float(times[overlap][-1]),
                elapsed=float(elapsed))


def persistent_return_durations(previous, current, dt):
    """Intersect qualified durations across consecutive inputs of the same encounter."""
    if not previous or previous['key'] != current['key']:
        return []
    gap = current['stamp'] - previous['stamp']
    if current['sequence'] != previous['sequence'] + 1 or not 0 < gap <= 1.5 * dt + 1e-8:
        return []
    return sorted(set(previous['qualified']) & set(current['qualified']))


def return_focus_handoff(state,goals,obstacles,config,memory,old):
    """Release a cleared returning focus for an already triggered nearer target.

    Reference selection only. All original obstacles remain in every safety
    check; candidate rollout starts from measured position/previous velocity.
    """
    if not config.get('spatial_focus_handoff',False) or old is None or not old.get('returning'):return None
    active=[o for o in obstacles if o.get('name')!='inactive' and not o.get('peer',False)]
    if len(active)<2:return None
    names=[o['name'] for o in active]
    if old['name'] not in names:return None
    h=barrier_values(np.asarray(state)[None,:],active,config['margin'])[:,0]
    old_index=names.index(old['name']);new_index=int(np.argmin(h));threshold=float(config.get('spatial_activation_threshold',.22))
    if new_index==old_index or h[old_index]<=threshold or h[new_index]+.05>=h[old_index]:return None
    gate=spatial_activation_measurement(state,goals,[active[new_index]],config,memory)
    if not gate['triggered']:return None
    return dict(from_obstacle=old['name'],to_obstacle=names[new_index],from_h=float(h[old_index]),to_h=float(h[new_index]),
        clearance_hysteresis=.05,activation=gate,scope='Reference focus only; original all-obstacle hard constraints retained')


def _spatial_pass_guidance_active(state, goals, obstacles, config, memory):
    """Early bounded side-shift/hold/return candidates for CV dynamic scenes.

    The timed goals never change. An extended, held-axis preview selects a
    continuous-motion reference, not a safety certificate. The original hard
    prefix is screened here and revalidated by the MPC/backup manager.
    """
    lifecycle=bool(config.get('curved_lifecycle',False));force_return=False;lifecycle_detail=None
    if lifecycle:memory['spatial_request_valid']=False
    previous_probe = memory.pop('return_admission_previous', None)
    previous_external = memory.pop('return_admission_external', None)
    outbound_previous = memory.pop('spatial_outbound_external',None)
    n, dt = config['horizon'], config['dt']
    extra_levels=spatial_lateral_extras(config)
    shift_durations=spatial_shift_durations(config)
    steps = max(n, int(round(config.get('spatial_preview_seconds', 8.) / dt)))
    times = np.arange(steps + 1) * dt
    targets = progress_targets(goals, times, dt,config)
    feed = (goals[1,:2]-goals[0,:2])/dt if config.get('curved_reference',False) else (goals[-1, :2] - goals[-2, :2]) / dt
    speed = float(np.linalg.norm(feed))
    memory.pop('progress_plan', None)
    handoff=None

    def abstain(mode):
        memory['spatial_summary'] = dict(mode=mode)
        if handoff is not None:memory['spatial_summary']['focus_handoff']=handoff
        return _legacy_continuous_guidance(state, goals, obstacles, config, memory)

    if speed < .02:
        return abstain('nominal_hold')
    forward = feed / speed
    normal = np.array([-forward[1], forward[0]])
    # Slow movers may remain below the KF motion classifier threshold. A
    # stationary/undecided occupied envelope still warrants spatial avoidance;
    # use its original forecast, without inventing a velocity or changing KF.
    moving = [o for o in obstacles if o.get('name') != 'inactive' and not o.get('peer', False)]
    if not moving:
        memory.pop('spatial_selected', None)
        return abstain('no_observed_target')
    old = memory.get('spatial_selected')
    obs = next((o for o in moving if old is not None and o['name'] == old['name']), None)
    if lifecycle and obs is not None:
        from mpc_dcbf_curve_lifecycle import focus_transition
        replacement,force_return,lifecycle_detail=focus_transition(old,memory['spatial_activation_gate'])
        if replacement is not None:
            obs=next(o for o in moving if o['name']==replacement)
            old=None;memory.pop('spatial_selected',None)
            memory.pop('spatial_crossing',None);memory.pop('formation_prefix_latch',None)
    if obs is None:
        old = None
        if config.get('spatial_focus_by_risk',False):
            # A lost/renamed focus must not leave an outbound request behind
            # when the replacement's nominal preview turns out to be clear.
            memory.pop('spatial_selected',None)
            memory.pop('spatial_crossing',None)
            memory.pop('formation_prefix_latch',None)
            gate=memory['spatial_activation_gate']
            candidates=[v for v in gate.get('obstacles',[])
                        if v.get('predicted_trigger_distance',v['predicted_min_h'])<=gate['threshold']+gate['numerical_tolerance']]
            if not candidates:
                memory.pop('spatial_selected',None)
                return abstain('activation_model_clear')
            risk=min(candidates,key=lambda v:(v.get('predicted_trigger_distance',v['predicted_min_h']),v['predicted_min_h']))
            obs=next(o for o in moving if o['name']==risk['name'])
            memory['spatial_focus_selection']=dict(risk,method='same_activation_rollout',
                triggered_candidates=[v['name'] for v in candidates])
        else:
            obs = min(moving, key=lambda o: np.linalg.norm(state[:2] - o['center']) - o['a'])
    handoff=return_focus_handoff(state,goals,moving,config,memory,old)
    if handoff is not None:
        obs=next(o for o in moving if o['name']==handoff['to_obstacle'])
        old=None
        memory.pop('spatial_selected',None)
    stamp = max(((o.get('guidance_motion') or {}).get('stamp', 0.) for o in moving))
    last_stamp = memory.get('spatial_stamp', 0.)
    elapsed = stamp-last_stamp if stamp > last_stamp > 0. else dt
    now = memory.get('spatial_time', -dt) + elapsed
    memory.update(spatial_stamp=stamp, spatial_time=now)
    # Peer motion is checked in the original hard prefix below. Do not extend
    # a neighbour's instantaneous turn/velocity into an 8 s shared plan.
    active = [o for o in obstacles if o.get('name') != 'inactive' and not o.get('peer', False)]
    extended = progress_obstacles(active, times, config)
    packed = obstacle_batch(extended, steps + 1, config['gamma'])
    focus = next(i for i, o in enumerate(active) if o['name'] == obs['name'])
    center = packed.centers[focus]
    a = packed.axes[focus] * (1 + config['margin'] / packed.axes[focus, :, 1, None])
    c, s = packed.cosine[focus], packed.sine[focus]
    curve_frames=None
    if config.get('curved_reference',False):
        from mpc_dcbf_curve_reference import geometry
        curve_frames=geometry(targets,dt)

    def support(vector):
        return np.sqrt((a[:, 0] * (c * vector[0] + s * vector[1])) ** 2
                       + (a[:, 1] * (-s * vector[0] + c * vector[1])) ** 2)

    if curve_frames is None:
        along_support, lateral_support = support(forward), support(normal)
    else:
        def projected(v):
            return np.sqrt((a[:,0]*(c*v[:,0]+s*v[:,1]))**2+(a[:,1]*(-s*v[:,0]+c*v[:,1]))**2)
        along_support,lateral_support=projected(curve_frames[0]),projected(curve_frames[1])
    section=None
    if config.get('spatial_section_candidates',False):
        if lifecycle:
            from mpc_dcbf_curve_lifecycle import corridor_section_offsets
            section=corridor_section_offsets(targets,center,a,c,s,normal if curve_frames is None else curve_frames[1],
                float((state[:2]-goals[0,:2])@normal))
        else:section=ellipse_section_offsets(targets,center,a,c,s,normal if curve_frames is None else curve_frames[1])
    crossing_side = None
    if config.get('spatial_rear_preference',False):
        velocity = (center[1]-center[0])/dt
        transverse = float(velocity@normal)
        lateral_position = float((center[0]-goals[0,:2])@normal)
        prior = memory.get('spatial_crossing')
        if (abs(transverse)>.06 and abs(transverse)>.75*np.linalg.norm(velocity)
                and lateral_position*transverse<0 and abs(lateral_position)>lateral_support[0]+.10):
            prior=dict(name=obs['name'],side=int(-np.sign(transverse)))
            memory['spatial_crossing']=prior
        if prior is not None and prior['name']==obs['name']:
            crossing_side=prior['side']
    previous = np.asarray(memory.get('progress_previous', np.zeros(2)), float)
    bounds = memory.get('progress_bounds', [-.22, .22])
    vmax = min(.22, bounds[1])
    if vmax <= 0:
        return abstain('no_forward_reference')
    y0 = float(np.dot(state[:2] - goals[0, :2], normal))
    dy0 = float(previous[0] * np.dot([np.cos(state[2]), np.sin(state[2])], normal))
    if curve_frames is not None:
        dy0-=float(feed@normal)+curve_frames[2][0]*float((state[:2]-goals[0,:2])@forward)
    passed_now = np.dot(state[:2] - center[0], forward) > along_support[0] + .12
    predictive_return=bool(config.get('spatial_predictive_return',False))
    was_returning=old is not None and old['returning']
    return_gate=dict(eligible=False,range_rate=None,separating_count=0,legacy_pass_clear=bool(passed_now))
    if predictive_return and old is None:memory.pop('spatial_return_departure',None)
    if predictive_return and old is not None:
        relative=state[:2]-center[0]
        relative_velocity=previous[0]*np.array([np.cos(state[2]),np.sin(state[2])])-(center[1]-center[0])/dt
        rate=float(relative@relative_velocity/max(np.linalg.norm(relative),1e-9))
        prior=memory.get('spatial_return_departure',{})
        departure_count=(int(prior.get('count',0)) if prior.get('name')==obs['name'] else 0)+1 if rate>.01 else 0
        memory['spatial_return_departure']=dict(name=obs['name'],count=min(departure_count,3))
        return_gate.update(eligible=bool(was_returning or passed_now or departure_count>=2),
                           range_rate=rate,separating_count=min(departure_count,3))
    if force_return:return_gate.update(eligible=True,cleared_focus=True)
    if old is not None and not old['returning'] and passed_now:
        old = dict(old, start=now, y0=y0, dy0=dy0, target=0., duration=6., returning=True)
    aligned=not predictive_return or abs(dy0)<.03
    if old is not None and old['returning'] and now - old['start'] >= old['duration'] and abs(y0) < .035 and aligned:
        memory.pop('spatial_selected', None)
        return abstain('returned_to_timed_path')
    descriptors = [dict(name=obs['name'], start=now, y0=y0, dy0=dy0, target=0., duration=6., returning=False, side=0)]
    for side in (() if force_return else (1, -1)):
        for level,extra in enumerate(extra_levels):
            base=float(lateral_support.max())
            if section is not None:
                required=section['positive' if side>0 else 'negative']
                # Keep one conservative-radius level per side and duration.
                # Candidate count and the warmed rollout dimensions stay fixed.
                base=required if level<len(extra_levels)-1 else max(required,base)
            offset = float(base + extra)
            for duration in shift_durations:
                descriptors.append(dict(name=obs['name'], start=now, y0=y0, dy0=dy0,
                                        target=side * offset, duration=duration, returning=False, side=side))
    contracted_index = None
    if old is not None and not old['returning'] and not force_return:
        base=float(lateral_support.max()) if section is None else section['positive' if old['side']>0 else 'negative']
        requested = old['side'] * float(base + extra_levels[0])
        if abs(requested) < abs(old['target']) - 1e-6:
            target = old['target'] + float(np.clip(requested-old['target'], -.06*elapsed, .06*elapsed))
            contracted_index = len(descriptors)
            descriptors.append(dict(old, target=target))
    retime=local_return_retime_allowed(config,memory)
    return_y,return_dy=y0,dy0
    if retime and was_returning:
        packet=[1,0,now,0,0,0,2,old['start'],old['duration'],old['y0'],old['dy0'],old['target']]
        sampled_y,sampled_dy=sample_formation_intent(packet,np.array([now]))
        return_y,return_dy=float(sampled_y[0]),float(sampled_dy[0])
    return_indices=[]
    sequence = memory.get('intent_sequence')
    source_stamp = (obs.get('guidance_motion') or {}).get('stamp', 0.)
    probe = bool(config.get('spatial_return_admission', False) and old is not None
                 and not return_gate['eligible'] and abs(y0) > .035
                 and sequence is not None and np.isfinite(source_stamp) and source_stamp > 0)
    if predictive_return and old is not None and (return_gate['eligible'] or probe):
        for length in spatial_return_durations(config):
            return_indices.append(len(descriptors))
            descriptors.append(dict(name=obs['name'],start=now,y0=return_y,dy0=return_dy,
                target=0.,duration=float(length),returning=True,side=old['side']))
    if old is not None:
        descriptors.append(old)
    count = len(descriptors)
    start = np.array([d['start'] for d in descriptors])
    duration = np.array([d['duration'] for d in descriptors])
    initial_y = np.array([d['y0'] for d in descriptors])
    initial_dy = np.array([d['dy0'] for d in descriptors])
    target_y = np.array([d['target'] for d in descriptors])
    returning = np.array([d['returning'] for d in descriptors])
    args=(state,previous,targets,center,along_support,forward,normal,speed,now,
          start,duration,initial_y,initial_dy,target_y,returning,bounds,config,steps)
    states,controls=(_spatial_rollout_compiled(*args) if config.get('spatial_compiled_rollout',False)
                     else _spatial_rollout_numpy(*args))

    def values(batch, length):
        delta = states[None, :, :length, :2] - batch.centers[:, None]
        c, s = batch.cosine[:, None], batch.sine[:, None]
        local = np.stack((c*delta[..., 0]+s*delta[..., 1], -s*delta[..., 0]+c*delta[..., 1]), axis=-1)
        return batch.axes[:, None, :, 1]*(np.sqrt(np.sum((local/batch.axes[:, None])**2, axis=-1)+1e-12)-1)-config['margin']

    soft_h = values(packed, steps+1)
    hard = obstacle_batch(obstacles, n+1, config['gamma']); hard_h = values(hard, n+1)
    residual = hard_h[:, :, 1:] - (1-hard.gamma[:, None, None])*hard_h[:, :, :-1]
    travelled = np.cumsum(np.abs(controls[:, :, 0]), axis=1)*dt
    travelled = np.column_stack((np.zeros(count), travelled))
    window = min(steps, max(1, round(1./dt)))
    minimum_speed = ((travelled[:, window:] - travelled[:, :-window])/(window*dt)).min(axis=1)
    valid = ((soft_h.min(axis=(0, 2)) >= .01) & (residual.min(axis=(0, 2)) >= -2e-6) & (minimum_speed >= .09))
    motion_mask=None;motion_details=None
    if lifecycle:
        from mpc_dcbf_curve_lifecycle import motion_qualification
        motion_mask,motion_details=motion_qualification(controls,targets,dt)
        valid=((soft_h.min(axis=(0,2))>=.01)&(residual.min(axis=(0,2))>=-2e-6)&motion_mask)
    admission = None
    if probe:
        qualified = []
        checker = CachedMPCProblem.__new__(CachedMPCProblem)
        checker.config, checker.dt, checker.constraint_mode = config, dt, 'dcbf'
        for j in return_indices:
            if not valid[j] or hard_h[:, j].min() < -2e-6:
                continue
            _check_preview_budget(config)
            prefix = controls[j, :n]
            predicted = states[j, :n+1]
            vectors = prefix[:, :1] * np.column_stack((np.cos(predicted[1:, 2]), np.sin(predicted[1:, 2])))
            candidate = dict(states=predicted, controls=prefix, plan_controls=vectors)
            if checker.validate(candidate, state, obstacles, bounds, previous):
                qualified.append(descriptors[j]['duration'])
        _check_preview_budget(config)
        current_probe = dict(key=[obs['name'], old['side']], sequence=sequence,
                             stamp=source_stamp, qualified=qualified)
        admitted = persistent_return_durations(previous_probe, current_probe, dt)
        model_persistent = admitted.copy()
        stability = None
        if config.get('spatial_return_stability', False):
            if admitted:
                _check_preview_budget(config)
                stability = return_forecast_stability(states[return_indices], soft_h[:, return_indices],
                    active, previous_external, source_stamp, config)
                if stability['assessed']:
                    admitted = [length for k, length in enumerate(spatial_return_durations(config))
                                if length in admitted and stability['reserved_min_h'][k] >= .01]
                else:
                    admitted = []
            memory['return_admission_external'] = dict(stamp=source_stamp, obstacles=deepcopy(active))
            _check_preview_budget(config)
        memory['return_admission_previous'] = current_probe
        admission = dict(current=current_probe, previous=previous_probe, admitted=admitted)
        if config.get('spatial_return_stability', False):
            admission.update(model_persistent=model_persistent, forecast_stability=stability)
        for j in return_indices:
            valid[j] = descriptors[j]['duration'] in admitted
    full_valid=valid.copy()
    outbound_detail=None
    if config.get('spatial_outbound_update_preference',False) and not (old is None and valid[0]):
        from mpc_dcbf_candidate_update import prefer_update_reserve
        _check_preview_budget(config)
        update=return_forecast_stability(states,soft_h[focus:focus+1],[obs],outbound_previous,source_stamp,config)
        memory['spatial_outbound_external']=dict(stamp=source_stamp,obstacles=deepcopy([obs]))
        preserved=returning|np.array([d['side']==0 for d in descriptors])
        valid,outbound_detail=prefer_update_reserve(valid,preserved,update)
        _check_preview_budget(config)
    prefix_scope = False
    if old is None and valid[0]:
        return abstain('nominal_preview_clear')
    valid[0] = False
    same_side = (np.array([d['side'] for d in descriptors]) == old['side']) if old is not None else np.ones(count, dtype=bool)
    same_side_valid = valid & same_side
    rear_valid = valid & (np.array([d['side'] for d in descriptors])==crossing_side)
    if crossing_side is not None and rear_valid.any():
        valid=rear_valid
    elif old is not None and same_side_valid.any():
        valid = same_side_valid
    if config.get('spatial_prefix_retention',False) and not valid.any():
        # The extended preview is only a ranking hypothesis. Its failure must
        # not erase a feasible original hard prefix or silently certify its
        # unverified tail. A checked short plan remains subject to the SAME
        # final MPC/backup validation and emergency behavior.
        valid=((residual.min(axis=(0,2))>=-2e-6) & (hard_h.min(axis=(0,2))>=-2e-6)
               & (np.mean(np.abs(controls[:,:n,0]),axis=1)>=.09))
        if lifecycle:
            prefix_motion,_=motion_qualification(controls[:,:n],targets[:n+1],dt)
            valid=((residual.min(axis=(0,2))>=-2e-6)&(hard_h.min(axis=(0,2))>=-2e-6)&prefix_motion)
        # Starting a new shortcut requires the full existing soft preview too.
        # A merely valid hard prefix cannot authorize a new early return.
        if return_indices:valid[return_indices] &= full_valid[return_indices]
        valid[0]=False
        preferred=valid & (np.array([d['side'] for d in descriptors])==crossing_side)
        if crossing_side is not None and preferred.any():valid=preferred
        elif old is not None and (valid & same_side).any():valid &= same_side
        prefix_scope=bool(valid.any())
    if force_return:
        # A cleared encounter cannot authorize another outward hold. Return
        # candidates still require the original external tail and hard model.
        valid &= returning & full_valid
    formation_prefix=None
    if config.get('formation_prefix_side',False):
        recipients,sources=intent_recipient_counts(goals,obstacles,forward,normal)
        counts=np.array([recipients.get(d['side'],0) for d in descriptors])
        current=((residual.min(axis=(0,2))>=-2e-6)&(hard_h.min(axis=(0,2))>=-2e-6)
            &(np.mean(np.abs(controls[:,:n,0]),axis=1)>=.09)
            &np.array([d['side']!=0 and not d['returning'] for d in descriptors]))
        added=np.zeros(count,dtype=bool)
        prior_min=int(counts[valid].min()) if valid.any() else len(obstacles)+1
        if old is None and abs(y0)<=.035:
            added=current&(counts<prior_min)
        elif (old is not None and not old['returning'] and
                memory.get('formation_prefix_latch')==(obs['name'],old['side'])):
            # Keep the same outward side while its original hard prefix remains
            # feasible. Do not let a held-axis far tail immediately reverse it.
            added=current&np.array([d['side']==old['side'] for d in descriptors])
        if added.any():
            valid|=added
            if old is not None:valid &= np.array([d['side']==old['side'] for d in descriptors])
            else:valid &= counts==counts[valid].min()
        if old is None and abs(y0)<=.035 and valid.any():
            valid &= counts==counts[valid].min()
        formation_prefix=dict(sources=sources,recipient_counts={str(k):v for k,v in recipients.items()},
            added_current_candidates=int(added.sum()),previous_min_recipients=prior_min,
            full_soft_candidates=int(full_valid.sum()),hard_steps=n,soft_seconds=steps*dt)
    if not valid.any():
        memory['spatial_summary'] = dict(mode='no_valid_spatial_reference', candidates=count)
        if lifecycle:
            # A request may seek peer space BEFORE it becomes executable.
            # Require a fresh kinematic/external-safe candidate, rather than
            # either rebroadcasting an invalid old curve or waiting for peers
            # to move before any request is allowed (a circular dependency).
            external=np.array([not o.get('peer',False) for o in obstacles])
            request_valid=((soft_h.min(axis=(0,2))>=.01)
                &(residual[external].min(axis=(0,2))>=-2e-6)
                &(hard_h[external].min(axis=(0,2))>=-2e-6)&motion_mask&~returning
                &np.array([d['side']!=0 for d in descriptors]))
            if force_return:request_valid[:]=False
            if request_valid.any():
                score=np.mean(np.sum((states[:,:,:2]-targets[None])**2,axis=2),axis=1)
                requested=int(np.argmin(np.where(request_valid,score,np.inf)))
                memory['spatial_selected']=dict(descriptors[requested]);memory['spatial_request_valid']=True
                memory['spatial_summary'].update(mode='request_peer_space',obstacle=obs['name'],
                    side=descriptors[requested]['side'],target_offset=descriptors[requested]['target'],
                    request_qualification=dict(valid=True,scope='kinematic_and_external_safe_only',
                        peer_blocked=True,execution_promise=False))
            else:
                memory.pop('spatial_selected',None);memory['spatial_activation_active']=False
                memory['spatial_summary']['request_qualification']=dict(valid=False,withdrawn=True,
                    reason='no_current_external_safe_moving_candidate')
            memory['spatial_summary'].update(lifecycle=lifecycle_detail,motion_qualification=motion_details)
        if handoff is not None:memory['spatial_summary']['focus_handoff']=handoff
        if admission is not None:memory['spatial_summary']['return_admission'] = admission
        if outbound_detail is not None:memory['spatial_summary']['outbound_update_preference']=outbound_detail
        return _legacy_continuous_guidance(state, goals, obstacles, config, memory)
    error = states[:, :, :2] - targets[None]
    score = np.mean(np.sum(error**2, axis=2), axis=1) + .2*np.sum(error[:, -1]**2, axis=1)
    score += .02*np.sum(np.diff(controls[:, :, 1], axis=1)**2, axis=1)
    qualified_returns=[j for j in return_indices if valid[j] and full_valid[j]]
    retimed_index=(earlier_return_index(descriptors,qualified_returns,score,count-1,now)
        if retime and was_returning and valid[-1] else None)
    if qualified_returns:
        chosen=(count-1 if was_returning and valid[-1] else
                min(qualified_returns,key=lambda j:score[j]))
    elif contracted_index is not None and valid[contracted_index]:
        chosen = contracted_index
    else:
        chosen = count-1 if old is not None and valid[-1] else int(np.argmin(np.where(valid, score, np.inf)))
    if retimed_index is not None:
        chosen=retimed_index
        if config.get('intent_single_return_owner',False):memory['return_local_retimed_this_cycle']=True
    selected = descriptors[chosen]
    if formation_prefix is not None:
        if not selected['returning']:
            memory['formation_prefix_latch']=(obs['name'],selected['side'])
        elif selected['returning']:memory.pop('formation_prefix_latch',None)
        formation_prefix.update(selected_full_soft=bool(full_valid[chosen]),selected_side=selected['side'],
            selected_recipients=int(recipients.get(selected['side'],0)),
            selected_prefix_min_h=float(hard_h[:,chosen].min()),
            selected_prefix_min_residual=float(residual[:,chosen].min()))
    memory['spatial_selected'] = dict(selected)
    if lifecycle:memory['spatial_request_valid']=True
    memory['guide_index'] = next(i for i, o in enumerate(obstacles) if o['name'] == obs['name'])
    prefix = controls[chosen, :n]; predicted = states[chosen, :n+1]
    vectors = prefix[:, :1]*np.column_stack((np.cos(predicted[1:, 2]), np.sin(predicted[1:, 2])))
    memory['progress_plan'] = dict(controls=prefix.copy(), states=predicted.copy(), plan_controls=vectors.copy(), mode='spatial')
    memory['spatial_summary'] = dict(mode='return' if selected['returning'] else 'side_shift_hold',
        side=selected['side'], obstacle=obs['name'], candidates=count, valid=int(valid.sum()),
        target_offset=selected['target'], duration=selected['duration'], phase_age=now-selected['start'],
        lateral_extras=extra_levels.tolist(),shift_durations=shift_durations.tolist(),lateral_support_max=float(lateral_support.max()),
        kept=old is not None and chosen in (count-1, contracted_index),
        geometry_contracted=contracted_index is not None and chosen==contracted_index,
        minimum_preview_speed=float(minimum_speed[chosen]),
        same_side_candidates=int(same_side_valid.sum()),
        crossing_side_preference=crossing_side,
        rear_motion_candidates=int(rear_valid.sum()),
        preview_scope='original_hard_prefix_only' if prefix_scope else 'extended_preview_qualified',
        hard_prefix_mean_speed=float(np.abs(prefix[:,0]).mean()),
        extended_preview_min_h=float(soft_h[:,chosen].min()),
        side_changed=old is not None and selected['side']!=old['side'],
        section_geometry=section,return_retimed=retimed_index is not None,
        return_gate=return_gate,return_candidates=len(return_indices),
        return_full_qualified=len(qualified_returns),
        selected_return_qualified=bool(selected['returning'] and full_valid[chosen]),
        early_return_started=bool(not was_returning and chosen in qualified_returns and not passed_now),
        hard_steps=n, soft_seconds=steps*dt, far_axes='held_final_hard_envelope')
    if handoff is not None:memory['spatial_summary']['focus_handoff']=handoff
    if admission is not None:
        admission['selected_duration'] = selected['duration'] if chosen in qualified_returns else None
        memory['spatial_summary']['return_admission'] = admission
    if formation_prefix is not None:
        memory['spatial_summary']['formation_prefix_side']=formation_prefix
        if not full_valid[chosen]:memory['spatial_summary']['preview_scope']='original_hard_prefix_only'
    if lifecycle:
        memory['spatial_summary'].update(lifecycle=lifecycle_detail,motion_qualification=motion_details,
            request_qualification=dict(valid=True,scope='original_all_obstacle_hard_prefix',execution_promise=False))
    if outbound_detail is not None:
        outbound_detail['selected_reserved_h']=(outbound_detail['reserved_min_h'][chosen]
            if outbound_detail.get('assessed') else None)
        memory['spatial_summary']['outbound_update_preference']=outbound_detail
    return vectors, 1., predicted[1:, 2].copy()


def peer_recovery_guidance(state,goals,obstacles,config,memory,base):
    """Local moving-lane recovery: retain a side lane until peer corridor clears.

    Three-second held-axis/terminal-velocity peer extension ranks references
    only. It neither replaces the original hard forecast nor certifies its tail.
    Uses existing peer odometry; no shared scan, global planner or new target.
    """
    n,dt=config['horizon'],config['dt'];peers=[o for o in obstacles if o.get('peer',False)]
    feed=(goals[1,:2]-goals[0,:2])/dt if config.get('curved_reference',False) else (goals[-1,:2]-goals[-2,:2])/dt;speed=float(np.linalg.norm(feed))
    summary=dict(active=False,mode='inactive',hard_steps=n,soft_seconds=3.)
    memory['peer_recovery_summary']=summary
    if not peers or speed<.02:return base
    forward=feed/speed;normal=np.array([-forward[1],forward[0]])
    lateral=float((state[:2]-goals[0,:2])@normal)
    if abs(lateral)<.035:
        memory.pop('peer_recovery_selected',None);summary['mode']='aligned';return base
    mode=memory.get('spatial_summary',{}).get('mode')
    gate=spatial_activation_measurement(state,goals,obstacles,config,memory)
    external_clear=not gate['triggered']
    lag=float((state[:2]-goals[0,:2])@forward)
    allow_return=mode in ('return','returned_to_timed_path','no_observed_target') or external_clear
    if not allow_return and not (lag<-.15 and abs(lateral)>.10):
        summary['mode']='external_avoidance_active';return base
    _check_preview_budget(config)
    now=max(float(o.get('recovery_stamp',0.)) for o in peers)
    previous=np.asarray(memory.get('progress_previous',np.zeros(2)),float)
    bounds=memory.get('progress_bounds',[-.22,.22]);steps=max(n,round(3./dt))
    times=np.arange(steps+1)*dt;targets=progress_targets(goals,times,dt,config)
    dy=float(previous[0]*np.dot([np.cos(state[2]),np.sin(state[2])],normal))
    descriptors=[dict(start=now,duration=2.,y0=lateral,dy0=dy,target=lateral,mode='hold_lane')]
    # A lane inside the peer belt is not a free passing lane. Construct the
    # nearest lane outside current peer supports, on the existing side. It is
    # only a proposal and must pass both original hard and soft preview checks.
    side=1. if lateral>0 else -1.;edge=abs(lateral)
    for peer in peers:
        c,s=np.cos(peer['theta']),np.sin(peer['theta'])
        axes=np.asarray(obstacle_axes(peer,0));expanded=axes*(1+config['margin']/axes[1])
        support=np.sqrt((expanded[0]*(c*normal[0]+s*normal[1]))**2+
                        (expanded[1]*(-s*normal[0]+c*normal[1]))**2)
        edge=max(edge,float(side*(np.asarray(peer['center'])-goals[0,:2])@normal+support+.03))
    descriptors.append(dict(start=now,duration=3.,y0=lateral,dy0=dy,target=side*edge,mode='outer_lane'))
    for length in spatial_return_durations(config):
        descriptors.append(dict(start=now,duration=float(length),y0=lateral,dy0=dy,target=0.,mode='return'))
    old=memory.get('peer_recovery_selected');fresh=descriptors;descriptors=[];old_index=None
    # All descriptors deliberately suppress the old automatic far-tail return;
    # the hold is an actual moving lane, not a hidden six-second return.
    state_groups=[];control_groups=[]
    caps=sorted(set([min(.10,bounds[1]),min(speed,bounds[1]),bounds[1]]))
    reverse=False;chart_state=np.asarray(state).copy();chart_previous=previous.copy()
    if config.get('peer_recovery_signed_chart',False):
        facing=float(np.dot([np.cos(state[2]),np.sin(state[2])],forward))
        reverse=bool(bounds[0]<0 and (facing<-.25 or memory.get('peer_recovery_reverse',False) and facing<.25))
        memory['peer_recovery_reverse']=reverse
        if reverse:
            # Exact unicycle chart symmetry: theta'=theta+pi, v'=-v, w'=w.
            # This is reference construction, not a new plant or relaxed bound.
            chart_state[2]+=np.pi;chart_previous[0]*=-1
    for cap in caps:
        group=[dict(d,longitudinal_cap=float(cap)) for d in fresh]
        if (old is not None and old['mode'] in ('return','outer_lane') and now>=old['start']
                and abs(old.get('longitudinal_cap',bounds[1])-cap)<1e-9):
            old_index=len(descriptors)+len(group);group.append(dict(old))
        arrays=[np.array([d[k] for d in group]) for k in ('start','duration','y0','dy0','target')]
        chart_bounds=[0.,min(cap,-bounds[0])] if reverse else [bounds[0],cap]
        args=(chart_state,chart_previous,targets,np.tile(state[:2]-100.*forward,(steps+1,1)),np.zeros(steps+1),
            forward,normal,speed,now,*arrays,np.ones(len(group),dtype=bool),chart_bounds,config,steps)
        x,u=(_spatial_rollout_compiled(*args) if config.get('spatial_compiled_rollout',False)
            else _spatial_rollout_numpy(*args))
        if reverse:x[:,:,2]-=np.pi;u[:,:,0]*=-1
        state_groups.append(x);control_groups.append(u);descriptors.extend(group)
    states=np.concatenate(state_groups);controls=np.concatenate(control_groups);count=len(descriptors)
    hard=obstacle_batch(obstacles,n+1,config['gamma'])
    extended=progress_obstacles(obstacles,times,config)
    for i,item in enumerate(extended):
        item['prediction_centers'][:n+1]=hard.centers[i]
        item['prediction_axes'][:n+1]=hard.axes[i]
        item['prediction_angles'][:n+1]=np.arctan2(hard.sine[i],hard.cosine[i])
    soft=obstacle_batch(extended,steps+1,config['gamma'])
    def values(batch,length):
        delta=states[None,:,:length,:2]-batch.centers[:,None]
        c,s=batch.cosine[:,None],batch.sine[:,None]
        local=np.stack((c*delta[...,0]+s*delta[...,1],-s*delta[...,0]+c*delta[...,1]),axis=-1)
        return batch.axes[:,None,:,1]*(np.sqrt(np.sum((local/batch.axes[:,None])**2,axis=-1)+1e-12)-1)-config['margin']
    h=values(hard,n+1);residual=h[:,:,1:]-(1-hard.gamma[:,None,None])*h[:,:,:-1]
    soft_h=values(soft,steps+1)
    peer_mask=np.array([bool(o.get('peer',False)) for o in obstacles])
    peer_clearance=soft_h[peer_mask].min(axis=(0,2))
    external_clearance=(soft_h[~peer_mask].min(axis=(0,2)) if (~peer_mask).any() else np.full(count,np.inf))
    travel=np.column_stack((np.zeros(count),np.cumsum(np.abs(controls[:,:,0]),axis=1)*dt))
    window=max(1,round(1./dt));min_speed=((travel[:,window:]-travel[:,:-window])/(window*dt)).min(axis=1)
    hard_ok=(residual.min(axis=(0,2))>=-2e-6)&(h.min(axis=(0,2))>=-2e-6)
    valid=hard_ok&(peer_clearance>=.03)&(external_clearance>=.01)&(min_speed>=.09)
    if not allow_return:
        valid &= np.array([d['mode']!='return' for d in descriptors])
    summary.update(active=True,stamp=now,lateral_error=lateral,
        longitudinal_error=lag,return_allowed=allow_return,outer_lane_target=side*edge,reverse_chart=reverse,
        candidates=count,valid=int(valid.sum()),peer_clearance=peer_clearance.tolist(),
        hard_prefix_valid=hard_ok.tolist(),minimum_speed=min_speed.tolist(),
        preview_scope='soft_terminal_velocity_extension_held_axes',new_communication=False)
    if not valid.any():summary['mode']='no_feasible_corridor';return base
    error=states[:,:,:2]-targets[None]
    score=np.mean(np.sum(error**2,axis=2),axis=1)+.2*np.sum(error[:,-1]**2,axis=1)
    score+=.02*np.sum(np.diff(controls[:,:,1],axis=1)**2,axis=1)
    valid_returns=any(valid[j] and d['mode']=='return' for j,d in enumerate(descriptors))
    keep=(old_index is not None and valid[old_index] and (old['mode']=='return' or not valid_returns))
    chosen=old_index if keep else int(np.argmin(np.where(valid,score,np.inf)))
    selected=descriptors[chosen];memory['peer_recovery_selected']=dict(selected)
    prefix=controls[chosen,:n];predicted=states[chosen,:n+1]
    vectors=prefix[:,:1]*np.column_stack((np.cos(predicted[1:,2]),np.sin(predicted[1:,2])))
    memory['progress_plan']=dict(controls=prefix.copy(),states=predicted.copy(),plan_controls=vectors.copy(),mode='peer_recovery')
    summary.update(mode=selected['mode'],selected=chosen,phase_age=now-selected['start'],duration=selected['duration'],
        reference_speed_cap=selected['longitudinal_cap'],
        selected_peer_clearance=float(peer_clearance[chosen]),return_deferred=selected['mode']!='return')
    return vectors,1.,predicted[1:,2].copy()


def validate_formation_intent(packet,now,last_sequence=-1):
    """12 Float64 request parameters; never a measured or certified trajectory."""
    try:p=np.asarray(packet,float)
    except (TypeError,ValueError):return False,'invalid_values'
    if p.shape!=(12,) or not np.isfinite(p).all():return False,'invalid_values'
    if p[0]!=1 or p[1]<0 or p[1]!=int(p[1]) or p[6] not in (0,1,2):return False,'invalid_schema'
    if p[1]<=last_sequence:return False,'old_sequence'
    if not -.05<=now-p[2]<=.45:return False,'stale_or_future'
    if (not .5<=p[8]<=10. or max(abs(p[9]),abs(p[11]))>3. or abs(p[10])>.3
            or abs(p[5])>np.pi+1e-8 or abs(p[7]-p[2])>120.):return False,'invalid_parameters'
    return True,'accepted'


def sample_formation_intent(packet,times):
    p=np.asarray(packet,float);age=np.asarray(times,float)-p[7];duration=p[8]
    q=np.clip(age/duration,0.,1.);blend=10*q**3-15*q**4+6*q**5
    basis=q-6*q**3+8*q**4-3*q**5
    y=p[9]+(p[11]-p[9])*blend+duration*p[10]*basis
    dy=(p[11]-p[9])*(30*q*q-60*q**3+30*q**4)/duration+p[10]*(1-18*q*q+32*q**3-15*q**4)
    return y,np.where((age>=duration)|(age<0),0.,dy)


def qualified_formation_intent(local,robot_id,current_steps):
    """Qualify a compact request, never a promise of future physical motion.

    An idle packet may withdraw an old request. Active requests need the
    currently adopted full worker candidate and the producer's qualified own
    curve. A combined envelope different from that curve cannot be advertised
    as if the original packet represented it. Old packets still expire via the
    unchanged receiver TTL; this adds no raw data or wire protocol fields.
    """
    record=local.get('record',{});packet=record.get('intent_proposal')
    if packet is None:return False,'no_proposal'
    p=np.asarray(packet,float)
    if p.shape!=(12,) or not np.isfinite(p).all():return False,'invalid_proposal'
    if p[6]==0:return True,'idle'
    if local.get('decision')!='accepted':return False,'current_worker_not_adopted'
    cfg=record.get('input_snapshot',{}).get('config',{});n=cfg.get('horizon',10)
    if current_steps!=n:return False,'short_current_validation'
    if record.get('spatial_timeout_carry',False) or record.get('preview_budget_hit',False):
        return False,'carried_or_incomplete_preview'
    summary=record.get('formation_intent',{})
    if not summary.get('adopted_reference',False):return False,'unqualified_reference'
    if robot_id not in summary.get('sources',[]):return False,'own_request_not_applied'
    if record.get('spatial_pass',{}).get('mode')=='no_valid_spatial_reference':
        return False,'no_valid_spatial_reference'
    own_y,own_rate=sample_formation_intent(p,float(summary['stamp'])+np.arange(n+1)*cfg.get('dt',.1))
    desired=np.asarray(summary.get('requested_displacement',[]));rate=np.asarray(summary.get('requested_rate',[]))
    if (desired.shape!=(n+1,) or rate.shape!=(n+1,) or not np.isfinite(desired).all()
            or not np.isfinite(rate).all() or np.max(abs(desired-own_y))>1e-8
            or np.max(abs(rate-own_rate))>1e-8):
        return False,'overridden_curve'
    return True,'qualified_own_curve'


def quintic_peak_rate(displacement,initial_rate,duration):
    """Exact polynomial extrema of the same C1 quintic's lateral rate."""
    a=30*displacement/duration-18*initial_rate
    b=-60*displacement/duration+32*initial_rate
    c=30*displacement/duration-15*initial_rate
    polynomial=np.trim_zeros(np.array([4*c,3*b,2*a]),'f')
    points=[0.,1.]
    if len(polynomial)>1:
        points += [float(r.real) for r in np.roots(polynomial) if abs(r.imag)<1e-9 and 0<r.real<1]
    return max(abs(initial_rate+a*q*q+b*q**3+c*q**4) for q in points)


def cohort_return_reference(state,goals,previous,compatible,clock,config,memory,summary):
    """Smoothly defer return during overlapping same-side outbound demands.

    Only the soft lateral reference is changed. The rate budget is necessary
    for nominal planar feedforward, not a physical/recursive-feasibility proof.
    Original unicycle rollout and current hard validator remain authoritative.
    """
    feed=(goals[1,:2]-goals[0,:2])/config['dt'] if config.get('curved_reference',False) else (goals[-1,:2]-goals[-2,:2])/config['dt']
    speed=float(np.linalg.norm(feed))
    cap2=min(.22,memory.get('progress_bounds',[-.22,.22])[1])**2-speed**2
    if cap2<=0:return None
    cap=math.sqrt(cap2);now=float(clock[0]);old=memory.get('intent_cohort_curve')
    side=float(summary.get('side',old['side'] if old else 0.))
    if old and old['side']!=side:old=None;memory.pop('intent_cohort_curve',None)
    outbound=[(i,p) for i,p in compatible if p[6]==1]
    returning=any(p[6]==2 for _,p in compatible)
    if old is None and not(outbound and returning):return None
    forward=feed/speed;normal=np.array([-forward[1],forward[0]])

    def sample(curve,times):
        packet=[1.,0.,now,0.,0.,0.,2. if curve['returning'] else 1.,
                curve['start'],curve['duration'],curve['y0'],curve['dy0'],curve['target']]
        return sample_formation_intent(packet,np.asarray(times))

    def start(target,is_return,initial_duration=None):
        if old is None:
            y=float((state[:2]-goals[0,:2])@normal)
            rate=float(previous[0]*np.dot([np.cos(state[2]),np.sin(state[2])],normal))
        else:
            y0,dy0=sample(old,[now]);y,rate=float(y0[0]),float(dy0[0])
        if abs(rate)>cap+1e-10:return None
        duration=(4.5 if is_return else 3.) if initial_duration is None else initial_duration
        while duration<=30.:
            peak=quintic_peak_rate(target-y,rate,duration)
            if peak<=cap+1e-10:
                return dict(start=now,duration=duration,y0=y,dy0=rate,target=target,
                    returning=is_return,side=side,last_outbound=old['last_outbound'] if old else now,
                    rate_cap=cap,peak_rate=peak,nominal_speed=speed,
                    absolute_speed_bound=min(.22,memory.get('progress_bounds',[-.22,.22])[1]))
            duration*=1.25
        return None

    contracted=False
    if outbound:
        target=side*max(max(side*p[9],side*p[11]) for _,p in outbound)
        shrinking=(bool(config.get('intent_cohort_contraction',False)) and old is not None
            and not old['returning'] and side*(old['target']-target)>.035
            and now-old['start']>=.5)
        if old is None or old['returning'] or side*(target-old['target'])>.035 or shrinking:
            candidate=start(target,False)
            if candidate is None and not shrinking:
                summary['phase_cohort']=dict(mode='boundary_or_duration_unavailable',rate_cap=cap)
                return None
            if candidate is not None:old=candidate;contracted=bool(shrinking)
        old['last_outbound']=max(old['last_outbound'],max(float(p[2]) for _,p in outbound))
    elif not old['returning'] and now-old['last_outbound']>=.45:
        candidate=start(0.,True)
        if candidate is not None:old=candidate
    retimed=False
    owner_blocked=bool(config.get('intent_single_return_owner',False) and memory.get('return_local_retimed_this_cycle',False))
    if (not owner_blocked and config.get('intent_return_retime',False) and config.get('intent_return_retime_scope','both')!='local' and not outbound and old['returning']
            and now-old['start']>=.5):
        candidate=start(0.,True,3.)
        if candidate is not None and candidate['start']+candidate['duration']<=old['start']+old['duration']-.5+1e-9:
            old=candidate;retimed=True
    if old['returning'] and now>=old['start']+old['duration'] and abs(float((state[:2]-goals[0,:2])@normal))<.035:
        memory.pop('intent_cohort_curve',None);return None
    memory['intent_cohort_curve']=old
    summary['phase_cohort']=dict(mode='return' if old['returning'] else 'hold',curve=dict(old),
        outbound_sources=[i for i,_ in outbound],request_scope='soft_demand_not_execution_promise')
    if config.get('intent_return_retime',False):summary['phase_cohort']['return_retimed']=retimed
    if config.get('intent_single_return_owner',False):summary['phase_cohort']['blocked_by_local_retime']=owner_blocked
    if config.get('intent_cohort_contraction',False):
        summary['phase_cohort']['contraction']=dict(applied=contracted,
            request_floor=float(target) if outbound else None,threshold=.035,minimum_phase_age=.5)
    return sample(old,clock)


def return_heading_feedforward(lateral_rates,forward_speed,dt):
    """Interval-average tangent turn rate for a straight nominal path."""
    rates=np.asarray(lateral_rates,float)
    if rates.ndim!=1 or len(rates)<2 or not np.isfinite(rates).all() or not np.isfinite(forward_speed) or forward_speed<=0 or not np.isfinite(dt) or dt<=0:
        raise ValueError('Invalid reference tangent inputs')
    return np.diff(np.arctan2(rates,forward_speed))/dt


def return_tangent_feedforward(lateral_rates,nominal_velocities,normal,dt):
    """Discrete tangent increments of nominal velocity + lateral reference rate."""
    rates=np.asarray(lateral_rates,float);v=np.asarray(nominal_velocities,float);n=np.asarray(normal,float)
    if (rates.ndim!=1 or len(rates)<2 or v.shape!=(len(rates),2) or n.shape!=(2,)
            or not np.isfinite(rates).all() or not np.isfinite(v).all() or not np.isfinite(n).all()
            or abs(np.linalg.norm(n)-1)>1e-9 or not np.isfinite(dt) or dt<=0):
        raise ValueError('Invalid vector tangent inputs')
    tangent=v+rates[:,None]*n
    if np.min(np.linalg.norm(tangent,axis=1))<=.02:raise ValueError('Reference tangent too small')
    heading=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    return np.diff(heading)/dt


def formation_intent_guidance(state,goals,obstacles,config,memory,base):
    """Directed lateral support from bounded peer requests, with original hard check.

    Positive requests support nominally higher neighbours; negative requests
    support lower neighbours. Conflicting signs use a deterministic ID order.
    No raw scans, central solve, global agreement or liveness claim.
    """
    n,dt=config['horizon'],config['dt'];robot=int(config['robot_id'])
    feed=(goals[1,:2]-goals[0,:2])/dt if config.get('curved_reference',False) else (goals[-1,:2]-goals[-2,:2])/dt;speed=float(np.linalg.norm(feed))
    peers=[o for o in obstacles if o.get('peer',False)]
    now=max((float(o.get('coordination_stamp',0.)) for o in peers),default=0.)
    summary=dict(mode='inactive',stamp=now,sources=[],hard_steps=n)
    memory['intent_summary']=summary
    if config.get('intent_single_return_owner',False):
        summary['previous_return_owner']=memory.get('intent_return_owner','local')
        memory['intent_return_owner']='local'
        summary['return_clock_owner']='local'
    if speed<.02 or now<=0:return base
    forward=feed/speed;normal=np.array([-forward[1],forward[0]]);yaw=math.atan2(feed[1],feed[0])
    previous=np.asarray(memory.get('progress_previous',np.zeros(2)),float)
    lateral=float((state[:2]-goals[0,:2])@normal)
    dy=float(previous[0]*np.dot([np.cos(state[2]),np.sin(state[2])],normal))
    curve_frames=None
    if config.get('curved_reference',False):
        from mpc_dcbf_curve_reference import geometry
        curve_frames=geometry(goals[:,:2],dt)
        dy-=float(feed@normal)+curve_frames[2][0]*float((state[:2]-goals[0,:2])@forward)
    selected=memory.get('spatial_selected');phase=0
    start=now;duration=3.;y0=rate=target=0.
    request_valid=(not config.get('curved_lifecycle',False) or memory.get('spatial_request_valid',False))
    if selected is not None and memory.get('spatial_activation_active',False) and request_valid:
        phase=2 if selected['returning'] else 1
        start=now-(memory.get('spatial_time',0.)-selected['start'])
        duration=selected['duration'];y0=selected['y0'];rate=selected['dy0'];target=selected['target']
    packet=[1.,float(memory.get('intent_sequence',0)),now,float(goals[0,0]),float(goals[0,1]),yaw,
            float(phase),start,duration,y0,rate,target]
    memory['intent_proposal']=packet
    requests=[];members=set(memory.get('intent_members',()))
    member_sides=memory.get('intent_member_sides',{});next_member_sides={}
    if phase and max(abs(y0),abs(target))>.035:requests.append((robot,np.array(packet)))
    valid_members=set()
    distance_context=None
    if config.get('intent_distance_gate',False) and peers:
        from mpc_dcbf_compact_distance import intent_distance_context
        _check_preview_budget(config)
        distance_context=intent_distance_context(state,goals,peers,previous,now,config)
        summary['distance_gate']=dict(enabled=True,checks=[])
    for peer in peers:
        raw=peer.get('formation_intent')
        if raw is None:continue
        valid,_=validate_formation_intent(raw,now)
        if not valid:continue
        p=np.asarray(raw,float);owner=int(peer['name'].split('_')[-1])
        if abs(math.atan2(math.sin(p[5]-yaw),math.cos(p[5]-yaw)))>.15:continue
        relative=goals[0,:2]-p[3:5]
        if abs(relative@forward)>.90:continue
        side=np.sign(p[11] if p[6]==1 else p[9])
        eligible=bool(p[6]==1 and side and float(relative@normal)*side>=-.02)
        continuing=bool(p[6]==2 and owner in members)
        if config.get('intent_cohort_return',False) and continuing and member_sides.get(owner)!=side:
            continuing=False;summary.setdefault('phase_member_mismatches',[]).append(owner)
        if eligible or continuing:
            if distance_context is not None:
                from mpc_dcbf_compact_distance import intent_request_relevance
                _check_preview_budget(config)
                relevance=intent_request_relevance(peer,p,goals,distance_context,config,owner in members)
                summary['distance_gate']['checks'].append(dict(peer=peer['name'],**relevance))
                if not relevance['accepted']:continue
            requests.append((owner,p));valid_members.add(owner)
            next_member_sides[owner]=float(side)
    memory['intent_members']=sorted(valid_members)
    if config.get('intent_cohort_return',False):memory['intent_member_sides']=next_member_sides
    clock=now+np.arange(n+1)*dt
    if requests:
        # Priority decides conflicting signs; same-side profiles use the outer
        # envelope. Actual own control still passes the unchanged hard model.
        requests.sort(key=lambda item:item[0]);priority=requests[0]
        side=np.sign(priority[1][11] if priority[1][6]==1 else priority[1][9])
        compatible=[(i,p) for i,p in requests if np.sign(p[11] if p[6]==1 else p[9])==side]
        profiles=[sample_formation_intent(p,clock) for _,p in compatible]
        y=np.array([v[0] for v in profiles]);d=np.array([v[1] for v in profiles])
        chosen=np.argmax(side*y,axis=0);desired=y[chosen,np.arange(n+1)];derivative=d[chosen,np.arange(n+1)]
        memory['intent_was_active']=True;memory.pop('intent_release',None)
        summary.update(mode='support',sources=[i for i,_ in compatible],priority=priority[0],side=float(side),
            peer_sources=[i for i,_ in compatible if i!=robot])
    elif memory.get('intent_was_active',False) and abs(lateral)>.035:
        release=memory.get('intent_release')
        if release is None:
            release=[1.,0.,now,*goals[0,:2],yaw,2.,now,4.5,lateral,dy,0.]
            memory['intent_release']=release
        desired,derivative=sample_formation_intent(release,clock)
        summary.update(mode='release',sources=[],peer_sources=[])
    else:
        memory['intent_was_active']=False;memory.pop('intent_release',None)
        if config.get('intent_cohort_return',False):memory.pop('intent_cohort_curve',None)
        return base
    if config.get('curved_lifecycle',False) and not requests:
        # Withdrawn demands must not leave an unexecuted cohort hold as the
        # starting point of a new return; release above starts at actual pose.
        memory.pop('intent_cohort_curve',None)
    _check_preview_budget(config)
    if config.get('intent_cohort_return',False):
        coordinated=cohort_return_reference(state,goals,previous,compatible if requests else [],clock,config,memory,summary)
        if coordinated is not None:desired,derivative=coordinated
    return_ff=np.zeros(n)
    if config.get('intent_return_curvature_ff',False):
        # Nominal goal velocities may vary under the distributed observer.
        # Forward differences define node velocities; hold the last endpoint.
        segment=np.diff(goals[:,:2],axis=0)/dt
        nominal=np.vstack((segment,segment[-1]))
        tangent=nominal+derivative[:,None]*normal
        active=bool(summary.get('phase_cohort',{}).get('mode')=='return'
            and np.min(np.linalg.norm(tangent,axis=1))>.02)
        if active:return_ff=return_tangent_feedforward(derivative,nominal,normal,dt)
        summary['return_curvature_ff']=dict(active=active,angular_rates=return_ff.tolist(),
            construction='nominal_vector_tangent',guide_angular_cap=min(.9,config['omega_max']),
            scope='coordinated_return')
    bounds=memory.get('progress_bounds',[-.22,.22]);reverse=bool(memory.get('intent_reverse',False))
    current_direction=bool(config.get('intent_current_direction',False))
    if current_direction:
        # A future reference branch is not an executed motion. In the moving
        # case use the last issued command, already supplied by the worker's
        # delay-compensated request. At zero use only a qualified first-branch
        # hint, never the end of a speculative/rejected horizon.
        source='qualified_first_branch'
        if abs(previous[0])>1e-6:
            reverse=bool(previous[0]<0);source='issued_command'
        summary.update(direction_initial_reverse=reverse,direction_source=source,
                       direction_previous_v=float(previous[0]))
    def build_support(profile,profile_rate):
        desired,derivative=profile,profile_rate
        states=np.empty((n+1,3));states[0]=state;controls=np.empty((n,2));last=previous.copy()
        reverse=initial_reverse
        for j in range(n):
            along=float((goals[j+1,:2]-states[j,:2])@forward)
            across=float((states[j,:2]-goals[j+1,:2])@normal)
            if curve_frames is None:
                velocity=np.clip(speed+.6*along,.10,bounds[1])*forward+(derivative[j+1]+1.2*(desired[j+1]-across))*normal
            else:
                f,nn,turn=curve_frames
                current=goals[j,:2]+desired[j]*nn[j]
                following=goals[j+1,:2]+desired[j+1]*nn[j+1]
                error=following-states[j,:2]
                velocity=(following-current)/dt+.6*float(error@f[j])*f[j]+1.2*float(error@nn[j])*nn[j]
            aim=math.atan2(velocity[1],velocity[0]);facing=math.cos(aim-states[j,2])
            reverse=bool(bounds[0]<0 and (facing<-.25 or reverse and facing<.25))
            if j==0:first_reverse=reverse
            heading=aim-np.pi if reverse else aim
            angle=math.atan2(math.sin(heading-states[j,2]),math.cos(heading-states[j,2]))
            vmax=min(.22,-bounds[0] if reverse else bounds[1])
            command=np.array([(-1. if reverse else 1.)*min(vmax,np.linalg.norm(velocity))*max(math.cos(angle),0.),
                              np.clip((curve_frames[2][j] if curve_frames is not None else return_ff[j])+3.*angle,-min(.9,config['omega_max']),min(.9,config['omega_max']))])
            control=last+dt/(.2+dt)*(command-last)
            control=np.clip(control,[bounds[0],-config['omega_max']],[bounds[1],config['omega_max']])
            if config['delta_limit']:control=np.clip(control,last-[config['delta_v'],config['delta_w']],last+[config['delta_v'],config['delta_w']])
            controls[j]=control;states[j+1]=rollout(states[j],control[None],dt)[1];last=control
        return states,controls,reverse,first_reverse
    initial_reverse=reverse
    trials=[(1.,desired,derivative)]
    if config.get('intent_minimal_support',False) and phase==0 and requests and summary.get('mode')=='support' and all(int(p[6])==1 for _,p in compatible):
        from mpc_dcbf_minimal_support import support_trials
        trials=support_trials(state,goals,peers,compatible,desired,derivative,previous,now,config)
    checker=CachedMPCProblem.__new__(CachedMPCProblem);checker.config=config;checker.dt=dt;checker.constraint_mode='dcbf'
    trial_log=[]
    for scale,profile,profile_rate in trials:
        states,controls,reverse,first_reverse=build_support(profile,profile_rate)
        vectors=controls[:,:1]*np.column_stack((np.cos(states[1:,2]),np.sin(states[1:,2])))
        trial=dict(states=states,controls=controls,plan_controls=vectors)
        qualified=checker.validate(trial,state,obstacles,bounds,previous)
        if config.get('curved_lifecycle',False):
            from mpc_dcbf_curve_lifecycle import motion_qualification
            moving=bool(motion_qualification(controls,goals,dt)[0][0])
        else:moving=float(np.abs(controls[:,0]).mean())>=.09
        trial_log.append(dict(scale=scale,hard_valid=bool(qualified),motion_valid=moving))
        if qualified and moving or scale==1.:
            desired,derivative=profile,profile_rate
            break
    if config.get('intent_minimal_support',False):summary['minimal_support']=dict(trials=trial_log,selected_scale=scale,scope='Soft support only; original hard window checked; future intent is not a promise')
    if not current_direction:memory['intent_reverse']=reverse
    vectors=controls[:,:1]*np.column_stack((np.cos(states[1:,2]),np.sin(states[1:,2])))
    candidate=dict(controls=controls,states=states,plan_controls=vectors)
    checker=CachedMPCProblem.__new__(CachedMPCProblem);checker.config=config;checker.dt=dt;checker.constraint_mode='dcbf'
    valid=checker.validate(candidate,state,obstacles,bounds,previous)
    mean_speed=float(np.abs(controls[:,0]).mean())
    motion_ok=mean_speed>=.09
    if config.get('curved_lifecycle',False):
        from mpc_dcbf_curve_lifecycle import motion_qualification
        qualified,details=motion_qualification(controls,goals,dt)
        motion_ok=bool(qualified[0]);summary['motion_qualification']=details
    summary.update(candidate_valid=bool(valid),mean_reference_speed=mean_speed,reverse_chart=reverse,
        requested_displacement=desired.tolist(),requested_rate=derivative.tolist(),
        reference_controls=controls.tolist(),reference_states=states.tolist())
    if current_direction:
        summary.update(direction_first_reverse=first_reverse,direction_terminal_reverse=reverse,
                       direction_hint_updated=False)
    if not valid or not motion_ok:
        summary['mode']='rejected_hard_prefix' if not valid else 'rejected_low_motion';return base
    if current_direction:
        memory['intent_reverse']=first_reverse
        summary['direction_hint_updated']=True
    memory['progress_plan']=dict(candidate,mode='formation_intent')
    summary['adopted_reference']=True
    if config.get('intent_single_return_owner',False) and 'curve' in summary.get('phase_cohort',{}):
        memory['intent_return_owner']='cohort'
        summary['return_clock_owner']='cohort'
    return vectors,1.,states[1:,2].copy()


def continuous_guidance(state,goals,obstacles,config,memory):
    if config.get('intent_single_return_owner',False):memory['return_local_retimed_this_cycle']=False
    if config.get('suppress_guidance',False):
        memory.pop('progress_plan',None);memory.pop('guide_index',None)
        memory.pop('progress_decision',None)
        memory['progress_summary']=dict(mode='disabled',decision_id=memory.get('progress_counter',0))
        return np.zeros((config['horizon'],2)),0.
    if config.get('spatial_reference_startup_guard',False) and not memory.get('spatial_reference_initialized',False):
        # Observer correction is part of the tracking goal, but its initial
        # transient is not a credible long-horizon physical path velocity.
        speeds=np.linalg.norm(np.diff(goals[:,:2],axis=0)/config['dt'],axis=1)
        bound=min(config['plan_v_max'],memory.get('progress_bounds',[-.22,.22])[1])
        credible=bool(np.isfinite(speeds).all() and speeds.max()<=bound+1e-6)
        count=memory.get('spatial_reference_credible_count',0)+1 if credible else 0
        memory['spatial_reference_credible_count']=count
        if count<3:
            memory.pop('spatial_selected',None);memory.pop('progress_plan',None)
            memory.pop('intent_proposal',None);memory['spatial_activation_active']=False
            memory['spatial_summary']=dict(mode='reference_startup',maximum_nominal_speed=float(speeds.max()),
                physical_speed_bound=float(bound),credible_samples=count,required_samples=3,
                scope='Soft guidance only; all original MPC hard constraints remain active')
            memory['intent_summary']=dict(mode='reference_startup',sources=[],adopted_reference=False)
            now=max((float(o.get('coordination_stamp',0.)) for o in obstacles if o.get('peer',False)),default=0.)
            if config.get('formation_intent_support',False) and now>0:
                feed=goals[1,:2]-goals[0,:2];yaw=math.atan2(feed[1],feed[0])
                memory['intent_proposal']=[1.,float(memory.get('intent_sequence',0)),now,
                    float(goals[0,0]),float(goals[0,1]),yaw,0.,now,3.,0.,0.,0.]
            return np.zeros((config['horizon'],2)),0.
        memory['spatial_reference_initialized']=True
    if config.get('rear_pass',False):return rear_pass_guidance(state,goals,obstacles,config,memory)
    if config.get('spatial_pass',False):
        base=spatial_pass_guidance(state,goals,obstacles,config,memory)
        if config.get('formation_intent_support',False):return formation_intent_guidance(state,goals,obstacles,config,memory,base)
        return peer_recovery_guidance(state,goals,obstacles,config,memory,base) if config.get('peer_recovery_corridor',False) else base
    if config.get('progress_guidance',False):return progress_guidance(state,goals,obstacles,config,memory)
    return _legacy_continuous_guidance(state,goals,obstacles,config,memory)


def attach_progress_record(record,memory):
    record['progress']=dict(memory.get('progress_summary',{}))
    decision=memory.get('progress_decision')
    if decision is not None and decision['decision_id']!=memory.get('progress_logged_id'):
        record['progress_decision']=decision
        memory['progress_logged_id']=decision['decision_id']


class IterationDeadline(ca.Callback):
    """Clean IPOPT user-stop at iteration boundaries; not a preemptive timer."""
    def __init__(self, name, nx, ng, np_):
        ca.Callback.__init__(self)
        self.nx,self.ng,self.np=nx,ng,np_
        self.deadline=float('inf');self.iterations=0;self.stopped=False
        self.construct(name,{})

    def get_n_in(self):return len(ca.nlpsol_out())
    def get_n_out(self):return 1
    def get_name_in(self,index):return ca.nlpsol_out(index)
    def get_name_out(self,index):return 'stop'
    def get_sparsity_in(self,index):
        size={'x':self.nx,'f':1,'g':self.ng,'lam_x':self.nx,'lam_g':self.ng,'lam_p':self.np}
        return ca.Sparsity.dense(size[ca.nlpsol_out(index)],1)
    def get_sparsity_out(self,index):return ca.Sparsity.scalar()
    def eval(self,args):
        self.iterations+=1
        self.stopped=time.perf_counter()>=self.deadline
        return [float(self.stopped)]


class CachedMPCProblem:
    def __init__(self, config, obstacle_count, first_delta_bound):
        self.config = dict(config)
        gap=float(config.get('budget_objective_gap',0.))
        if not np.isfinite(gap) or gap<0 or gap>0 and not config.get('cycle_budget_guard',False):
            raise ValueError('Objective-gap admission requires cycle budget guard and finite nonnegative tolerance')
        self.constraint_mode=config.get('constraint_mode','dcbf')
        self.risk_penalty=config.get('risk_penalty','clearance_quartic')
        if self.constraint_mode not in ('dcbf','ellipse'):raise ValueError('Unknown constraint_mode')
        if self.risk_penalty not in ('clearance_quartic','wang_inverse'):raise ValueError('Unknown risk_penalty')
        wang=[config.get('wang_alpha',1.),config.get('wang_mu',.1),config.get('wang_iota',.02),config.get('wang_radius',1.)]
        if not np.isfinite(wang).all() or min(wang[0],wang[2],wang[3])<=0 or wang[1]<0:raise ValueError('Invalid Wang cost parameters')
        self.risk_enabled=bool(config.get('prediction_risk',False))
        if self.risk_enabled:
            values=[config.get('risk_weight',3.),config.get('risk_clearance',.35),config.get('risk_discount',.5)]
            if not np.isfinite(values).all() or values[0]<0 or values[1]<=0 or values[2]<0:
                raise ValueError('Risk weight/discount must be nonnegative; clearance must be positive and finite')
        self.n, self.dt = config['horizon'], config['dt']
        tail=float(config.get('risk_tail_seconds',0.))
        if not np.isfinite(tail) or not 0<=tail<=5.:raise ValueError('Expected risk_tail_seconds in [0,5]')
        self.risk_tail_steps=int(math.ceil(tail/self.dt-1e-10)) if self.risk_enabled else 0
        if self.risk_tail_steps and self.risk_penalty=='wang_inverse':raise ValueError('Wang comparison requires risk_tail_seconds=0')
        n = self.n
        self.opti = op = ca.Opti()
        self.x = x = op.variable(n+1, 3)
        self.u = u = op.variable(n, 2)
        self.r = r = op.variable(n+1, 2)
        self.q = q = op.variable(n, 2)
        self.initial = initial = op.parameter(3)
        self.goal = goal = op.parameter(n+1, 3)
        self.previous = previous = op.parameter(2)
        self.has_previous = has_previous = op.parameter()
        self.v_bounds = v_bounds = op.parameter(2)
        self.guide = guide = op.parameter(n, 2)
        self.guide_heading = op.parameter(n)
        self.guide_level = guide_level = op.parameter()
        # Optional stage-wise centers support odometry-predicted peer robots.
        # Static callers repeat the same center; their mathematical problem is unchanged.
        self.centers = op.parameter(n+1, 2*obstacle_count) if obstacle_count else None
        self.angles = op.parameter(n+1, obstacle_count) if obstacle_count else None
        self.axes = op.parameter(n+1, 2*obstacle_count) if obstacle_count else None
        self.barrier_gamma = op.parameter(obstacle_count) if obstacle_count else None
        self.risk_mask = op.parameter(obstacle_count) if obstacle_count and self.risk_enabled else None
        self.risk_tail_centers=op.parameter(self.risk_tail_steps,2*obstacle_count) if obstacle_count and self.risk_tail_steps else None
        op.subject_to(x[0, :] == initial.T)
        op.subject_to(r[0, :] == initial[:2].T)
        op.subject_to(op.bounded(v_bounds[0], u[:, 0], v_bounds[1]))
        op.subject_to(op.bounded(-config['omega_max'], u[:, 1], config['omega_max']))
        op.subject_to(op.bounded(-config['plan_v_max'], q, config['plan_v_max']))
        if config['delta_limit']:
            if first_delta_bound:
                op.subject_to(op.bounded(-config['delta_v'], u[0, 0]-previous[0], config['delta_v']))
                op.subject_to(op.bounded(-config['delta_w'], u[0, 1]-previous[1], config['delta_w']))
            for j in range(1, n):
                op.subject_to(op.bounded(-config['delta_v'], u[j, 0]-u[j-1, 0], config['delta_v']))
                op.subject_to(op.bounded(-config['delta_w'], u[j, 1]-u[j-1, 1], config['delta_w']))
        for j in range(n):
            theta = x[j, 2]+self.dt*u[j, 1]
            op.subject_to(x[j+1, 0] == x[j, 0]+self.dt*u[j, 0]*ca.cos(theta))
            op.subject_to(x[j+1, 1] == x[j, 1]+self.dt*u[j, 0]*ca.sin(theta))
            op.subject_to(x[j+1, 2] == theta)
            op.subject_to(r[j+1, :] == r[j, :]+self.dt*q[j, :])
        risk_objective=0
        for k in range(obstacle_count):
            h = []
            for j in range(n+1):
                c, s = ca.cos(self.angles[j, k]), ca.sin(self.angles[j, k])
                dx, dy = x[j, 0]-self.centers[j, 2*k], x[j, 1]-self.centers[j, 2*k+1]
                a, b = self.axes[j, 2*k], self.axes[j, 2*k+1]
                h.append(b*(ca.sqrt(((c*dx+s*dy)/a)**2+((-s*dx+c*dy)/b)**2+1e-12)-1)-config['margin'])
            for j in range(n):
                if self.constraint_mode=='ellipse':op.subject_to(h[j+1]>=0)
                else:op.subject_to(h[j+1] >= (1-self.barrier_gamma[k])*h[j])
                if self.risk_enabled:
                    # C3 compact-support clearance penalty. Uses the SAME
                    # predicted geometry/margin as the hard barrier, but does
                    # not alter its feasible set. This is a paper-inspired
                    # adaptation, not Wang et al.'s truncated inverse distance.
                    if self.risk_penalty=='wang_inverse':
                        distance_squared=ca.sumsqr(x[j+1,:2]-self.centers[j+1,2*k:2*k+2])
                        distance=ca.sqrt(distance_squared+1e-12)
                        penalty=ca.if_else(distance_squared<=config.get('wang_radius',1.)**2,
                            config.get('risk_weight',3.)*math.exp(-config.get('wang_mu',.1)*(j+1))/
                            (config.get('wang_alpha',1.)*distance+config.get('wang_iota',.02)),0.)
                    else:
                        proximity=ca.fmax(1-h[j+1]/config.get('risk_clearance',.35),0.)
                        penalty=config.get('risk_weight',3.)*math.exp(-config.get('risk_discount',.5)*(j+1)*self.dt)*proximity**4
                    risk_objective+=self.risk_mask[k]*penalty
            # Optional soft-only lookahead. No new decision variables or hard
            # constraints: terminal heading/speed are held, turn rate is zero.
            # Obstacle means continue under the existing predictor; axes and
            # angles are held at the final hard-window node. This tail is NOT
            # an executable/validated longer plan or a safety certificate.
            for step in range(1,self.risk_tail_steps+1):
                c,s=ca.cos(self.angles[n,k]),ca.sin(self.angles[n,k])
                a,b=self.axes[n,2*k],self.axes[n,2*k+1]
                dx=x[n,0]+step*self.dt*u[n-1,0]*ca.cos(x[n,2])-self.risk_tail_centers[step-1,2*k]
                dy=x[n,1]+step*self.dt*u[n-1,0]*ca.sin(x[n,2])-self.risk_tail_centers[step-1,2*k+1]
                value=b*(ca.sqrt(((c*dx+s*dy)/a)**2+((-s*dx+c*dy)/b)**2+1e-12)-1)-config['margin']
                proximity=ca.fmax(1-value/config.get('risk_clearance',.35),0.)
                risk_objective+=self.risk_mask[k]*config.get('risk_weight',3.)*math.exp(
                    -config.get('risk_discount',.5)*(n+step)*self.dt)*proximity**4

        def quad(v, weights):
            return ca.mtimes([v, ca.diag(ca.DM(weights)), v.T])

        objective = 0
        for j in range(n):
            heading = ca.atan2(ca.sin(x[j, 2]-goal[j, 2]), ca.cos(x[j, 2]-goal[j, 2]))
            error = ca.horzcat(x[j, :2]-goal[j, :2], heading)
            objective += quad(error, config['q_state'])+quad(u[j, :], config['r_control'])
            objective += quad(r[j, :]-goal[j, :2], config['q_plan'])
            objective += quad(x[j, :2]-r[j, :], config['q_coupling'])
            objective += quad(q[j, :], config['r_plan'])
            velocity = ca.horzcat(u[j, 0]*ca.cos(x[j+1, 2]), u[j, 0]*ca.sin(x[j+1, 2]))
            objective += guide_level*config.get('guide_velocity_weight', 600.)*ca.sumsqr(velocity-guide[j, :])
            guide_angle = self.guide_heading[j]
            objective += guide_level*config.get('guide_heading_weight', 2.)*(1-ca.cos(x[j+1, 2]-guide_angle))
            smooth_scale = ca.horzcat(1+2*guide_level, 1+config.get('guide_delta_scale', 4.)*guide_level)
            if j == 0:
                objective += has_previous*quad(ca.sqrt(smooth_scale)*(u[j, :]-previous.T), config['r_delta'])
            else:
                objective += quad(ca.sqrt(smooth_scale)*(u[j, :]-u[j-1, :]), config['r_delta'])
                objective += quad(q[j, :]-q[j-1, :], config['r_delta_plan'])
        heading = ca.atan2(ca.sin(x[-1, 2]-goal[-1, 2]), ca.cos(x[-1, 2]-goal[-1, 2]))
        objective += quad(ca.horzcat(x[-1, :2]-goal[-1, :2], heading), config['q_terminal'])
        objective += quad(r[-1, :]-goal[-1, :2], config['q_plan'])
        objective += quad(x[-1, :2]-r[-1, :], config['q_coupling'])
        op.minimize(objective+risk_objective)
        self.solution_pack=(ca.vertcat(ca.vec(u),ca.vec(q),ca.vec(x),op.f)
            if config.get('cycle_budget_guard',False) else None)
        self.cost_function=None
        if config.get('execution_backup',False) or self.risk_enabled:
            # Keep the baseline cost signature; obstacle-dependent risk is
            # added with the SAME snapshot by candidate_cost below.
            self.cost_function=ca.Function('cost_'+str(id(self)),
                [x,u,r,q,goal,previous,has_previous,guide,self.guide_heading,guide_level],[objective])
        options={'ipopt.max_iter': config['max_iter'], 'ipopt.print_level': 0,
                  'ipopt.acceptable_tol': 1e-3, 'ipopt.acceptable_obj_change_tol': 1e-3,
                  'print_time': 0}
        self.last_attempt={}
        self.deadline_callback=None
        self.dual_shift=np.arange(op.ng)
        offset=5
        def shift_block(start,count,width=1):
            for j in range(count):
                self.dual_shift[start+j*width:start+(j+1)*width]=np.arange(
                    start+min(j+1,count-1)*width,start+(min(j+1,count-1)+1)*width)
        for _ in range(4):shift_block(offset,n);offset+=n  # v,w,q_x,q_y bounds
        if config['delta_limit']:
            count=n-1+int(first_delta_bound);shift_block(offset,count,2);offset+=2*count
        shift_block(offset,n,5);offset+=5*n  # dynamics: x,y,theta,r_x,r_y
        for _ in range(obstacle_count):shift_block(offset,n);offset+=n
        if offset!=op.ng:raise RuntimeError('Unexpected dual layout; refusing an invalid warm-start mapping')
        if config.get('realtime',False):
            self.deadline_callback=IterationDeadline('deadline_'+str(id(self)),op.nx,op.ng,op.np)
            options.update({'ipopt.max_wall_time':config.get('nlp_wall_time',.065),
                'iteration_callback':self.deadline_callback,
                'iteration_callback_step':1 if config.get('execution_backup',False) else 3,
                'ipopt.warm_start_init_point':'yes','ipopt.warm_start_bound_push':1e-6,
                'ipopt.warm_start_mult_bound_push':1e-6,'ipopt.warm_start_slack_bound_push':1e-6})
        op.solver('ipopt', options)

    def prediction_risk_cost(self,states,obstacles,controls=None):
        if not self.risk_enabled or not obstacles:return 0.
        if self.risk_penalty=='wang_inverse':
            cfg=self.config;batch=obstacle_batch(obstacles,len(states))
            squares=np.sum((states[None,1:,:2]-batch.centers[:,1:])**2,axis=-1)
            distances=np.sqrt(squares+1e-12)
            mask=np.array([not (cfg.get('risk_external_only',True) and o.get('peer',False)) for o in obstacles])[:,None]
            decay=np.exp(-cfg.get('wang_mu',.1)*np.arange(1,self.n+1))
            return float(np.sum(mask*(squares<=cfg.get('wang_radius',1.)**2)*cfg.get('risk_weight',3.)*decay[None,:]/
                (cfg.get('wang_alpha',1.)*distances+cfg.get('wang_iota',.02))))
        cfg=self.config;h=barrier_values(states,obstacles,cfg['margin'])[:,1:]
        if self.risk_tail_steps:
            seconds=self.dt*np.arange(1,self.risk_tail_steps+1)
            velocity=((states[-1,:2]-states[-2,:2])/self.dt if controls is None else
                controls[-1,0]*np.array([np.cos(states[-1,2]),np.sin(states[-1,2])]))
            tail_states=np.column_stack((states[-1,:2]+seconds[:,None]*velocity,np.full(len(seconds),states[-1,2])))
            tail_obstacles=[dict(o,prediction_centers=progress_centers(o,self.n*self.dt+seconds,self.dt),
                prediction_axes=np.tile(obstacle_axes(o,self.n),(len(seconds),1)),
                prediction_angles=np.full(len(seconds),obstacle_angles(o,self.n+1)[-1])) for o in obstacles]
            h=np.column_stack((h,barrier_values(tail_states,tail_obstacles,cfg['margin'])))
        mask=np.array([not (cfg.get('risk_external_only',True) and o.get('peer',False)) for o in obstacles])
        discount=np.exp(-cfg.get('risk_discount',.5)*self.dt*np.arange(1,self.n+self.risk_tail_steps+1))
        proximity=np.maximum(1-h/cfg.get('risk_clearance',.35),0.)
        return float(cfg.get('risk_weight',3.)*np.sum(mask[:,None]*discount[None,:]*proximity**4))

    def candidate_cost(self,candidate,goals,previous,guidance,obstacles):
        vectors,level=guidance[:2]
        headings=guidance[2] if len(guidance)>2 else np.arctan2(vectors[:,1],vectors[:,0])
        controls=candidate['controls'];plan=candidate['plan_controls'];states=candidate['states']
        r=np.vstack((states[0,:2],states[0,:2]+self.dt*np.cumsum(plan,axis=0)))
        base=float(self.cost_function(states,controls,r,plan,goals,
            np.zeros(2) if previous is None else previous,float(previous is not None),vectors,headings,level))
        candidate['risk_cost']=self.prediction_risk_cost(states,obstacles,controls)
        return base+candidate['risk_cost']

    def solve(self, state, goals, obstacles, bounds, previous, guess, plan_guess, guidance=None,
              deadline=None, dual_guess=None):
        begin=time.perf_counter();cpu_begin=time.thread_time()
        self.last_attempt=dict(status='setup',iterations=-1,wall_ms=0.,cpu_ms=0.,
            setup_ms=0.,nlp_ms=0.,validation_ms=0.,deadline_stop=False,feasible=False,
            dual_warm=False,min_cbf_slack=None,max_dynamics_error=None)
        self.last_attempt['constraint_mode']=self.constraint_mode
        if self.constraint_mode=='ellipse' and obstacles:
            initial_h=barrier_values(np.asarray(state)[None,:],obstacles,self.config['margin'])
            if initial_h.min() < -2e-6:
                self.last_attempt.update(status='ellipse_initial_precondition_failed',initial_h_min=float(initial_h.min()))
                raise RuntimeError('Ellipse comparison initial state is outside its admissible safe set')
        op, cfg = self.opti, self.config
        op.set_value(self.initial, state)
        op.set_value(self.goal, goals)
        op.set_value(self.previous, np.zeros(2) if previous is None else previous)
        op.set_value(self.has_previous, float(previous is not None))
        op.set_value(self.v_bounds, bounds)
        vectors, level = guidance[:2] if guidance is not None else (np.zeros((self.n, 2)), 0.)
        op.set_value(self.guide, vectors)
        # atan2(0,0) is harmless as a numerical angle, but its symbolic parameter
        # derivative is undefined even when multiplied by an inactive weight.
        headings=guidance[2] if guidance is not None and len(guidance)>2 else np.arctan2(vectors[:, 1], vectors[:, 0])
        op.set_value(self.guide_heading,headings)
        op.set_value(self.guide_level, level)
        if obstacles:
            if self.risk_mask is not None:
                op.set_value(self.risk_mask,[float(not (cfg.get('risk_external_only',True) and o.get('peer',False))) for o in obstacles])
            if self.risk_tail_centers is not None:
                times=self.dt*np.arange(self.n+1,self.n+self.risk_tail_steps+1)
                op.set_value(self.risk_tail_centers,np.column_stack([progress_centers(o,times,self.dt) for o in obstacles]))
            op.set_value(self.barrier_gamma, np.array([o.get('gamma',cfg['gamma']) for o in obstacles]))
            op.set_value(self.centers, np.column_stack([
                np.asarray(o.get('prediction_centers', np.tile(o['center'], (self.n+1, 1))))
                for o in obstacles]))
            op.set_value(self.angles, np.column_stack([
                obstacle_angles(o, self.n+1) for o in obstacles]))
            op.set_value(self.axes, np.column_stack([
                np.array([obstacle_axes(o, j) for j in range(self.n+1)]) for o in obstacles]))
        op.set_initial(self.u, guess)
        op.set_initial(self.x, rollout(state, guess, self.dt))
        plan_states = np.vstack((state[:2], state[:2]+self.dt*np.cumsum(plan_guess, axis=0)))
        op.set_initial(self.r, plan_states)
        op.set_initial(self.q, plan_guess)
        warm=(cfg.get('realtime',False) and dual_guess is not None
              and np.shape(dual_guess)==(op.ng,) and np.isfinite(dual_guess).all())
        op.set_initial(op.lam_g, dual_guess if warm else 0)
        self.last_attempt['dual_warm']=bool(warm)
        if self.deadline_callback is not None:
            self.deadline_callback.deadline=deadline if deadline is not None else float('inf')
            self.deadline_callback.iterations=0;self.deadline_callback.stopped=False
        self.last_attempt['setup_ms']=1000*(time.perf_counter()-begin)
        if cfg.get('cycle_scheduler_guard',False) and deadline is not None and time.perf_counter()>=deadline-.008:
            self.last_attempt.update(status='setup_exhausted_native_window',native_started=False,
                wall_ms=1000*(time.perf_counter()-begin),cpu_ms=1000*(time.thread_time()-cpu_begin))
            raise RuntimeError('Insufficient native-solve window after parameter setup')
        self.last_attempt['native_started']=True
        solve_begin=time.perf_counter();solve_cpu_begin=time.thread_time();sol=None;error=None
        try:
            sol=op.solve()
        except RuntimeError as exc:
            error=exc
        self.last_attempt['nlp_ms']=1000*(time.perf_counter()-solve_begin)
        self.last_attempt['nlp_cpu_ms']=1000*(time.thread_time()-solve_cpu_begin)
        try:stats=op.stats()
        except RuntimeError:stats={}
        self.last_attempt.update(status=stats.get('return_status','exception'),
            iterations=int(stats.get('iter_count',-1)),
            deadline_stop=bool(self.deadline_callback is not None and self.deadline_callback.stopped))
        validate_begin=time.perf_counter()
        try:
            value=sol.value if sol is not None else op.debug.value
            fast=bool(cfg.get('cycle_budget_guard',False));captured={}
            extract_begin=time.perf_counter()
            if fast:
                packed=np.asarray(value(self.solution_pack)).reshape(-1)
                edge=2*self.n
                controls=packed[:edge].reshape((self.n,2),order='F')
                plans=packed[edge:2*edge].reshape((self.n,2),order='F')
                states=packed[2*edge:-1].reshape((self.n+1,3),order='F')
                packed_cost=float(packed[-1])
            else:
                controls=np.asarray(value(self.u)).reshape(self.n,2)
                plans=np.asarray(value(self.q)).reshape(self.n,2)
                states=np.asarray(value(self.x)).reshape(self.n+1,3)
            self.last_attempt['extraction_ms']=1000*(time.perf_counter()-extract_begin)
            if fast:
                candidate=dict(states=states,controls=controls,plan_controls=plans,
                    cost=packed_cost,status=self.last_attempt['status'],converged=sol is not None)
                check_begin=time.perf_counter()
                valid=self.validate(candidate,state,obstacles,bounds,previous,_diagnostics=captured)
                self.last_attempt['feasibility_ms']=1000*(time.perf_counter()-check_begin)
            finite=all(np.isfinite(v).all() for v in (states,controls,plans))
            self.last_attempt['finite_candidate']=bool(finite)
            self.last_attempt['max_dynamics_error']=(captured['dynamics_error'] if 'dynamics_error' in captured
                else float(np.max(np.abs(rollout(state,controls,self.dt)-states))))
            if finite:
                self.last_attempt['max_control_bound_violation']=float(max(0.,bounds[0]-controls[:,0].min(),
                    controls[:,0].max()-bounds[1],np.abs(controls[:,1]).max()-cfg['omega_max']))
                self.last_attempt['max_plan_bound_violation']=float(max(0.,np.abs(plans).max()-cfg['plan_v_max']))
                h=captured['values'] if 'values' in captured else barrier_values(states,obstacles,cfg['margin'])
                if h.size:
                    slack=captured['slack'] if 'slack' in captured else safety_residuals(h,obstacles,cfg)
                    k,j=np.unravel_index(int(np.argmin(slack)),slack.shape)
                    self.last_attempt.update(raw_min_cbf_slack=float(slack[k,j]),
                        worst_obstacle=obstacles[k].get('name',str(k)),worst_stage=int(j))
                    if sol is None:
                        self.last_attempt['constraint_residuals']=[dict(obstacle=o.get('name',str(i)),
                            initial_h=float(h[i,0]),min_slack=float(slack[i].min()),
                            stage=int(np.argmin(slack[i]))) for i,o in enumerate(obstacles)]
            if not fast:
                candidate=dict(states=states,controls=controls,plan_controls=plans,
                    cost=float(value(op.f)),status=self.last_attempt['status'],converged=sol is not None)
                valid=self.validate(candidate,state,obstacles,bounds,previous)
            candidate['risk_cost']=self.prediction_risk_cost(states,obstacles,controls) if finite else None
            self.last_attempt.update(feasible=bool(valid),min_cbf_slack=candidate.get('min_slack'))
            if valid and (sol is not None or cfg.get('realtime',False)):
                if sol is not None:candidate['lam_g']=np.asarray(sol.value(op.lam_g)).reshape(-1)
                candidate['validated_steps']=self.n
                return candidate
            if cfg.get('realtime',False) and np.isfinite(controls).all() and np.isfinite(plans).all():
                # A time-limited iterate is only a seed until its exact rollout
                # passes the SAME bounds and D-CBF numerical validation.
                projected=dict(controls=controls,plan_controls=plans,
                    states=rollout(state,controls,self.dt),cost=candidate['cost'],
                    status=candidate['status'],converged=False)
                if self.risk_enabled:
                    projected['cost']=self.candidate_cost(projected,goals,previous,
                        guidance if guidance is not None else (np.zeros((self.n,2)),0.),obstacles)
                if self.validate(projected,state,obstacles,bounds,previous):
                    projected['validated_steps']=self.n
                    self.last_attempt.update(feasible=True,min_cbf_slack=projected.get('min_slack'))
                    return projected
                self.last_attempt['iterate_control']=controls[0].tolist()
                self.last_attempt['min_cbf_slack']=projected.get('min_slack')
            if error is not None:raise error
            raise RuntimeError('Solver result failed numerical feasibility validation')
        finally:
            self.last_attempt.update(validation_ms=1000*(time.perf_counter()-validate_begin),
                wall_ms=1000*(time.perf_counter()-begin),cpu_ms=1000*(time.thread_time()-cpu_begin))

    def validate(self, candidate, state, obstacles, bounds, previous, one_step=False, _diagnostics=None):
        cfg, tol = self.config, 2e-6
        controls, states = candidate['controls'], candidate['states']
        if not all(np.isfinite(candidate[k]).all() for k in ('states', 'controls', 'plan_controls')):
            return False
        dynamics_error=float(np.max(np.abs(rollout(state, controls, self.dt)-states)))
        if _diagnostics is not None:_diagnostics['dynamics_error']=dynamics_error
        if dynamics_error > tol:
            return False
        if (np.min(controls[:, 0]) < bounds[0]-tol or np.max(controls[:, 0]) > bounds[1]+tol
                or np.max(np.abs(controls[:, 1])) > cfg['omega_max']+tol
                or np.max(np.abs(candidate['plan_controls'])) > cfg['plan_v_max']+tol):
            return False
        if cfg['delta_limit']:
            increments = np.diff(controls, axis=0)
            if previous is not None:
                increments = np.vstack((controls[0]-previous, increments))
            if np.any(np.abs(increments) > np.array([cfg['delta_v'], cfg['delta_w']])+tol):
                return False
        values = barrier_values(states, obstacles, cfg['margin'])
        if _diagnostics is not None:_diagnostics['values']=values
        if values.size:
            slack=safety_residuals(values,obstacles,cfg)
            if _diagnostics is not None:_diagnostics['slack']=slack
            checked = slack[:, :1] if one_step else slack
            candidate['min_slack'] = float(checked.min())
            candidate['min_h'] = float((values[:, :2] if one_step else values).min())
            if self.constraint_mode=='ellipse' and values[:,0].min() < -tol:return False
            if checked.min() < -tol:
                return False
            if values[:, 0].min() >= -tol and candidate['min_h'] < -tol:
                return False
        else:
            candidate.update(min_slack=float('nan'), min_h=float('nan'))
        if one_step and cfg.get('successor_backup_guard',False):
            candidate.pop('successor_witness',None)
            witness=successor_control_witness(states[1],controls[0],obstacles,bounds,cfg,
                controls[1] if len(controls)>1 else None)
            if witness is None:return False
            candidate['successor_witness']=witness
        return True


def checked_spatial_guidance_carry(problem,state,obstacles,bounds,previous,controls,config):
    """Re-anchor and revalidate a full short prefix against CURRENT inputs."""
    controls=np.asarray(controls,float).copy()
    states=rollout(state,controls,config['dt'])
    vectors=controls[:,:1]*np.column_stack((np.cos(states[1:,2]),np.sin(states[1:,2])))
    candidate=dict(controls=controls,states=states,plan_controls=vectors)
    if not problem.validate(candidate,state,obstacles,bounds,previous):return None
    return candidate


def feasible_objective_certificate(candidate,config,guidance):
    """Absolute model-objective gap from a feasible prefix and lower bound 0.

    Applies only to the original inactive-guidance, risk-free nonnegative
    quadratic objective. Feasibility must already have been checked fully.
    This is not a physical safety or exact-optimality certificate.
    """
    tolerance=float(config.get('budget_objective_gap',0.))
    weights=('q_state','q_terminal','q_plan','q_coupling','r_control','r_plan','r_delta','r_delta_plan')
    if (tolerance<=0 or candidate is None or candidate.get('validated_steps')!=config['horizon']
            or guidance[1]!=0 or config.get('prediction_risk',False)
            or not all(np.isfinite(np.asarray(config[k],float)).all() and np.all(np.asarray(config[k],float)>=0) for k in weights)):
        return None
    cost=float(candidate['cost'])
    if not np.isfinite(cost) or not 0<=cost<=tolerance:return None
    return dict(lower_bound=0.,gap_upper_bound=cost,tolerance=tolerance,
        controls=np.asarray(candidate['controls']).tolist(),states=np.asarray(candidate['states']).tolist(),
        plan_controls=np.asarray(candidate['plan_controls']).tolist())


class MPCSolverManager:
    def __init__(self, config, recovery=True):
        self.config = dict(config)
        if config.get('peer_conflict_window',False) and not (config.get('execution_aware_window',False) and config.get('peer_braking_prediction',False)):
            raise ValueError('Peer-conflict window requires execution response and peer braking')
        if config.get('execution_aware_window',False):
            values=[config.get('execution_response_tau',.06),config.get('execution_response_rate',.4),
                    config.get('execution_response_delay',.025),config.get('execution_wheel_separation',.16)]
            if (not config.get('full_window_beam_backup',False) or not np.isfinite(values).all()
                    or min(values[0],values[1],values[3])<=0 or not 0<=values[2]<=config['dt']):
                raise ValueError('Execution-aware window requires full-window search and valid response parameters')
        if config.get('full_window_beam_backup',False):
            if (not config.get('delta_limit',False) or config.get('constraint_mode','dcbf')!='dcbf'
                    or config.get('body_margin_encoding')!='outer_ellipse' or config['margin']!=0.
                    or not np.isfinite(config.get('body_radius',0.)) or config.get('body_radius',0.)<=0
                    or config['horizon']<2 or not 4<=int(config.get('full_window_beam_width',24))<=64
                    or not 0<float(config.get('full_window_backup_ms',10.))<=20
                    or not 0<float(config.get('full_window_reserve',.01))<=.05):
                raise ValueError('Full-window backup requires bounded DCBF/delta configuration')
        gap=float(config.get('budget_objective_gap',0.))
        if not np.isfinite(gap) or gap<0 or gap>0 and not config.get('cycle_budget_guard',False):
            raise ValueError('Objective-gap admission requires cycle budget guard and finite nonnegative tolerance')
        spatial_shift_durations(config)
        spatial_return_durations(config)
        if config.get('peer_recovery_corridor',False) and (not config.get('spatial_pass',False)
                or config.get('spatial_activation_threshold',-1.)<0):
            raise ValueError('Peer recovery requires spatial pass and explicit nonnegative activation threshold')
        if config.get('peer_recovery_signed_chart',False) and not config.get('peer_recovery_corridor',False):
            raise ValueError('Signed reference chart requires peer recovery corridor')
        if config.get('formation_intent_support',False) and (not config.get('spatial_pass',False)
                or config.get('peer_recovery_corridor',False) or 'robot_id' not in config):
            raise ValueError('Formation intent support requires spatial pass, robot_id, and disabled old recovery experiment')
        if config.get('intent_current_direction',False) and not config.get('formation_intent_support',False):
            raise ValueError('Current direction requires formation intent support')
        if config.get('intent_qualified_publish',False) and not config.get('formation_intent_support',False):
            raise ValueError('Qualified request publication requires formation intent support')
        if config.get('spatial_return_stability', False) and not config.get('spatial_return_admission', False):
            raise ValueError('Forecast stability requires return admission')
        if config.get('spatial_return_admission', False):
            required = ('spatial_pass', 'spatial_predictive_return', 'formation_intent_support')
            incompatible = ('formation_prefix_side', 'spatial_rear_preference', 'intent_return_retime')
            if (not all(config.get(k, False) for k in required)
                    or any(config.get(k, False) for k in incompatible)
                    or config.get('constraint_mode', 'dcbf') != 'dcbf'):
                raise ValueError('Return admission requires the original DCBF predictive return selector')
        if config.get('intent_return_curvature_ff',False) and (not config.get('formation_intent_support',False) or not config.get('intent_cohort_return',False) or config.get('intent_return_retime',False) or config.get('intent_cohort_contraction',False)):
            raise ValueError('Return curvature FF requires original cohort timing and intent support')
        if config.get('intent_single_return_owner',False) and not (config.get('intent_return_retime',False) and config.get('intent_return_retime_scope','both')=='both'):
            raise ValueError('Return ownership requires both-layer retiming')
        if config.get('intent_return_retime_scope','both') not in ('both','local','cohort'):
            raise ValueError('Unknown return retime scope')
        if config.get('intent_return_retime',False) and not (config.get('spatial_predictive_return',False) and config.get('intent_cohort_return',False)):
            raise ValueError('Return retiming requires predictive return and cohort coordination')
        if config.get('intent_cohort_contraction',False) and not config.get('intent_cohort_return',False):
            raise ValueError('Cohort contraction requires cohort return coordination')
        if config.get('intent_cohort_return',False) and (not config.get('formation_intent_support',False)
                or config.get('intent_qualified_publish',False)):
            raise ValueError('Cohort return requires intent support and original request publication')
        if config.get('current_intent_repair',False) and not config.get('formation_intent_support',False):
            raise ValueError('Current intent repair requires formation intent support')
        if config.get('current_worker_projection',False) and (not config.get('formation_intent_support',False)
                or config.get('current_intent_repair',False)):
            raise ValueError('Worker projection requires intent support and disabled alternative reference repair')
        if config.get('intent_aware_screen',False) and (not config.get('formation_intent_support',False)
                or config.get('current_intent_repair',False) or config.get('current_worker_projection',False)):
            raise ValueError('Intent-aware screen requires intent support without the previous repair experiments')
        if config.get('formation_prefix_side',False) and (not config.get('formation_intent_support',False)
                or config.get('spatial_rear_preference',False) or config.get('current_intent_repair',False)
                or config.get('current_worker_projection',False)):
            raise ValueError('Formation prefix side requires intent support, two-sided policy and disabled old repairs')
        activation=float(config.get('spatial_activation_threshold',-1.))
        if config.get('curved_lifecycle',False) and not all(config.get(k,False) for k in
                ('curved_reference','spatial_pass','spatial_focus_by_risk','spatial_predictive_return')):
            raise ValueError('Curve lifecycle requires curved risk-consistent predictive spatial references')
        if config.get('spatial_activation_metric','cbf_h') not in ('cbf_h','euclidean'):
            raise ValueError('Unknown soft activation metric')
        if config.get('intent_distance_gate',False):
            values=[float(config.get('intent_support_clearance',.04)),float(config.get('intent_support_release_hysteresis',.03)),float(config.get('intent_support_preview_seconds',2.))]
            if (not config.get('formation_intent_support',False) or not np.isfinite(values).all()
                    or min(values[:2])<0 or not config['dt']<=values[2]<=config.get('spatial_preview_seconds',8.)):
                raise ValueError('Invalid local intent-distance gate configuration')
        if config.get('spatial_focus_by_risk',False) and (not config.get('spatial_pass',False) or activation<0):
            raise ValueError('Risk-consistent focus requires spatial pass and explicit activation threshold')
        if config.get('spatial_reference_startup_guard',False) and not config.get('spatial_pass',False):
            raise ValueError('Reference startup guard requires spatial pass')
        seconds=float(config.get('spatial_activation_preview_seconds',1.))
        activation_limit=max(config['horizon']*config['dt'],float(config.get('spatial_preview_seconds',8.)))
        if not np.isfinite(activation) or (activation>=0 and
                (not np.isfinite(seconds) or not 0<=seconds<=activation_limit+1e-9)):
            raise ValueError('Invalid activation threshold or prediction window')
        if config.get('spatial_pass',False):spatial_lateral_extras(config)
        if config.get('spatial_compiled_rollout',False):warm_spatial_rollouts(config)
        if config.get('spatial_pass',False) and (not config.get('execution_backup',False)
                or config.get('suppress_guidance',False) or config.get('rear_pass',False)
                or config.get('progress_guidance',False) or config.get('prediction_risk',False)
                or config.get('constraint_mode','dcbf')!='dcbf'):
            raise ValueError('Spatial pass requires checked backup and original DCBF without competing reference candidates')
        if config.get('rear_pass',False) and (not config.get('execution_backup',False) or config.get('suppress_guidance',False)
                or config.get('progress_guidance',False) or config.get('predictive_bypass',False)
                or config.get('prediction_risk',False) or config.get('constraint_mode','dcbf')!='dcbf'):
            raise ValueError('Rear pass requires checked backup and original DCBF, without competing guidance/risk candidates')
        if config.get('rear_pass',False) and (not np.isfinite(config.get('rear_preview_seconds',6.))
                or not config['horizon']*config['dt']<=config.get('rear_preview_seconds',6.)<=8.):
            raise ValueError('Rear preview must be finite, cover the hard window, and not exceed 8 seconds')
        self.recovery = bool(recovery)
        self.problems = {}
        self.histories = {}
        self.robot_memory = {}
        self.last_records = {}
        self.foreground_intent_memory = {}
        self.builds = 0

    def _current_intent_backup(self,problem,state,goals,obstacles,bounds,previous,label,now,message,
                               max_age,deadline,token):
        """Cheap current-state reference, never a second preview/NLP solve."""
        begin=time.perf_counter();n=self.config['horizon']
        report=dict(attempted=False,adopted=False,reason='no_fresh_local_request',budget_ms=10.)
        if message is None or not 0<=now-message['stamp']<=max_age:return None,None,report
        if 'submitted_wall' in message and time.perf_counter()-message['submitted_wall']>max_age:
            report['reason']='stale_wall';return None,None,report
        packet=message.get('record',{}).get('intent_proposal')
        if packet is None:return None,None,report
        valid,reason=validate_formation_intent(packet,now)
        if not valid:report['reason']=reason;return None,None,report
        if packet[1]!=message['sequence']:return None,None,report
        limit=min(deadline-.003,begin+.010)
        if time.perf_counter()>=limit:report['reason']='budget_expired';return None,None,report
        report.update(attempted=True,source_sequence=message['sequence'],source_request=packet)
        memory=self.foreground_intent_memory.setdefault(label,{})
        memory.update(progress_previous=np.asarray(previous).copy(),progress_bounds=list(bounds),
            intent_sequence=token,spatial_time=now,spatial_activation_active=packet[6]!=0)
        if self.config.get('curved_lifecycle',False):
            memory['spatial_request_valid']=bool(message.get('record',{}).get('spatial_pass',{}).get('request_qualification',{}).get('valid'))
        if packet[6]:
            memory['spatial_selected']=dict(returning=packet[6]==2,start=packet[7],duration=packet[8],
                y0=packet[9],dy0=packet[10],target=packet[11])
        else:memory.pop('spatial_selected',None)
        previous_sources=message.get('record',{}).get('formation_intent',{}).get('peer_sources',[])
        memory['intent_members']=sorted(set(memory.get('intent_members',()))|set(previous_sources))
        base=(np.zeros((n,2)),0.)
        try:
            guidance=formation_intent_guidance(np.asarray(state),np.asarray(goals),obstacles,
                dict(self.config,_preview_deadline=limit),memory,base)
            summary=dict(memory.get('intent_summary',{}));report['reference']=summary
            candidate=memory.get('progress_plan') if summary.get('adopted_reference',False) else None
            if candidate is None:
                report['reason']=summary.get('mode','no_reference');return None,None,report
            # Use the exact original validator again at the acceptance boundary.
            candidate={k:np.asarray(candidate[k]).copy() for k in ('states','controls','plan_controls')}
            if not problem.validate(candidate,state,obstacles,bounds,previous):
                report['reason']='current_validation_failed';return None,None,report
            if time.perf_counter()>=limit:report['reason']='budget_expired';return None,None,report
            candidate.update(validated_steps=n,converged=False,success=False,
                status='validated_full_backup',seed='current_intent_repair')
            report.update(adopted=True,reason='accepted')
            return candidate,guidance,report
        except PreviewBudgetExceeded:
            report['reason']='budget_expired';return None,None,report
        finally:report['wall_ms']=1000*(time.perf_counter()-begin)

    def _project_current_worker(self,problem,state,obstacles,bounds,previous,now,message,max_age,deadline):
        begin=time.perf_counter();cfg=self.config;n=cfg['horizon'];guide=(np.zeros((n,2)),0.)
        report=dict(attempted=False,adopted=False,reason='no_fresh_full_worker',budget_ms=10.)
        if message is None or not 0<=now-message['stamp']<=max_age:return None,guide,report
        if 'submitted_wall' in message and time.perf_counter()-message['submitted_wall']>max_age:
            report['reason']='stale_wall';return None,guide,report
        source=message.get('solution')
        if source is None or source.get('validated_steps')!=n:return None,guide,report
        shift=int(math.floor(max(0.,now-message.get('application_stamp',message['stamp']))/cfg['dt']+1e-7))
        if shift>=n:report['reason']='exhausted';return None,guide,report
        arrays=[np.asarray(source.get(k),float) for k in ('controls','plan_controls')]
        if any(a.shape!=(n,2) or not np.isfinite(a).all() for a in arrays):report['reason']='invalid_seed';return None,guide,report
        controls,plans=[np.vstack((a[shift:],np.tile(a[-1],(shift,1)))) for a in arrays]
        report.update(attempted=True,source_sequence=message['sequence'],shift=shift,
            application_stamp=message.get('application_stamp',message['stamp']),
            seed_controls=controls.tolist(),seed_plan_controls=plans.tolist())
        old_guide=message.get('record',{}).get('input_snapshot',{}).get('guidance')
        if old_guide is not None:
            vectors=np.asarray(old_guide['vectors']);headings=np.asarray(old_guide['headings'])
            guide=(np.vstack((vectors[shift:],np.tile(vectors[-1],(shift,1)))),old_guide['level'],
                   np.r_[headings[shift:],np.tile(headings[-1],shift)])
        candidate,diagnostic=checked_trajectory_projection(problem,state,obstacles,bounds,previous,
            controls,plans,cfg,min(deadline-.003,begin+.010))
        report.update(diagnostic,wall_ms=1000*(time.perf_counter()-begin))
        return candidate,guide,report

    def select_local(self,state,goals,obstacles,bounds,previous,label,now,message,last,last_stamp,
                     max_age,deadline,token,measured_velocity=None):
        """Foreground path: no extended preview/Opti, optional cheap current repair."""
        begin=time.perf_counter();cfg=self.config;n=cfg['horizon']
        problem=self.problems[(len(obstacles),bool(cfg['delta_limit']))]
        candidate,reason=current_worker_candidate(problem,message,now,state,obstacles,bounds,previous,max_age)
        guidance=(np.zeros((n,2)),0.)
        projection=dict(attempted=False,adopted=False,reason='worker_accepted' if candidate is not None else 'disabled')
        if candidate is None and cfg.get('current_worker_projection',False):
            candidate,projected_guide,projection=self._project_current_worker(problem,state,obstacles,
                bounds,previous,now,message,max_age,deadline)
            if candidate is not None:guidance=projected_guide
        repair=dict(attempted=False,adopted=False,reason='worker_accepted' if candidate is not None else 'disabled')
        if candidate is None and cfg.get('current_intent_repair',False):
            candidate,current_guide,repair=self._current_intent_backup(problem,state,goals,obstacles,
                bounds,previous,label,now,message,max_age,deadline,token)
            if candidate is not None:guidance=current_guide
        if candidate is None and last is not None and last_stamp is not None:
            retained=dict(stamp=last_stamp,solution=last,sequence=token-1)
            candidate,retained_reason=current_worker_candidate(problem,retained,now,state,obstacles,bounds,previous,max_age)
            if candidate is not None:candidate['seed']='local_retained_current'
        else:retained_reason='not_used'
        checked=valid=0
        screen_intent=dict(attempted=False,mode='not_needed')
        full_window_report=dict(attempted=False,adopted=False,reason='not_needed')
        response_checked=False
        if candidate is None:
            delta=goals[1,:2]-state[:2];angle=math.atan2(delta[1],delta[0])-state[2]
            angle=math.atan2(math.sin(angle),math.cos(angle))
            guess=np.tile([np.clip(cfg['fallback_kv']*np.linalg.norm(delta)*math.cos(angle),*bounds),
                np.clip(cfg['fallback_kw']*angle,-cfg['omega_max'],cfg['omega_max'])],(n,1))
            plan=np.clip(np.diff(goals[:,:2],axis=0)/cfg['dt'],-cfg['plan_v_max'],cfg['plan_v_max'])
            candidate=self._full_backup(problem,state,goals,obstacles,bounds,previous,guess,plan,guidance,'local_tracking_current')
            if candidate is None:
                if cfg.get('intent_aware_screen',False):
                    current,current_guide,detail=self._current_intent_backup(problem,state,goals,obstacles,
                        bounds,previous,label,now,message,max_age,deadline,token)
                    screen_intent=dict(attempted=True,mode='unavailable',construction=detail)
                    if current is not None:
                        candidate=current;candidate['seed']='current_intent_screen_full';guidance=current_guide
                        screen_intent['mode']='fully_validated_current_reference'
                    elif detail.get('reason') not in ('budget_expired','stale_wall'):
                        raw=detail.get('reference',{})
                        if 'reference_controls' in raw and 'reference_states' in raw:
                            u=np.asarray(raw['reference_controls']);x=np.asarray(raw['reference_states'])
                            finite=(u.shape==(n,2) and x.shape==(n+1,3) and np.isfinite(u).all() and np.isfinite(x).all())
                            if finite:
                                vectors=u[:,:1]*np.column_stack((np.cos(x[1:,2]),np.sin(x[1:,2])))
                                guidance=vectors,1.,x[1:,2].copy()
                            # The raw full window was rejected. It supplies a
                            # preference only; every screened command still
                            # needs the original one-step numerical validation.
                            if finite:screen_intent['mode']='unvalidated_direction_only'
                if candidate is None and cfg.get('full_window_beam_backup',False):
                    from cbf_full_window_backup import full_window_backup
                    candidate,full_window_report=full_window_backup(problem,state,goals,obstacles,bounds,previous,cfg,deadline,measured_velocity)
                    response_checked=True
                    if candidate is not None:guidance=(np.zeros((n,2)),0.)
                if candidate is None:
                    candidate,checked,valid=self._screen_backup(problem,state,goals,obstacles,bounds,previous,plan,guess,guidance,deadline)
                screen_intent['accepted_steps']=0 if candidate is None else candidate.get('validated_steps',0)
        if (cfg.get('execution_aware_window',False) and not response_checked and candidate is not None
                and candidate.get('validated_steps')==n):
            from cbf_full_window_backup import full_window_backup
            replacement,full_window_report=full_window_backup(problem,state,goals,obstacles,bounds,previous,
                cfg,deadline,measured_velocity,current_candidate=candidate)
            if replacement is not None:
                candidate=replacement;guidance=(np.zeros((n,2)),0.)
        if candidate is not None:
            candidate.update(success=False,converged=False)
            candidate['cost']=problem.candidate_cost(candidate,goals,previous,guidance,obstacles)
        worker_record={} if message is None else message.get('record',{})
        record=dict(cycle_token=token,attempts=0,failed_attempts=0,success=False,
            recovery_triggered=False,recovery_improved=False,
            accepted_candidate=candidate is not None,status='no_validated_control' if candidate is None else candidate['status'],
            seed=None if candidate is None else candidate['seed'],
            cost=None if candidate is None else candidate['cost'],
            min_cbf_slack=None if candidate is None else candidate.get('min_slack'),
            wall_ms=1000*(time.perf_counter()-begin),guide_level=guidance[1],guide_obstacle=None,
            fallback_ms=1000*(time.perf_counter()-begin),fallback_checked=checked,fallback_screen_valid=valid,
            dual_warm=False,budget_expired=time.perf_counter()>deadline,attempt_trace=[],
            local_worker=dict(sequence=None if message is None else message['sequence'],
                age=None if message is None else now-message['stamp'],decision=reason,
                retained_decision=retained_reason,accepted_source=None if candidate is None else candidate['seed'],
                # Worker snapshots and timing remain explicitly separate from
                # the CURRENT applied-command input_snapshot below.
                record=worker_record))
        if cfg.get('current_intent_repair',False):record['current_intent_repair']=repair
        if cfg.get('current_worker_projection',False):record['current_worker_projection']=projection
        if cfg.get('intent_aware_screen',False):record['intent_aware_screen']=screen_intent
        if cfg.get('full_window_beam_backup',False):record['full_window_backup']=full_window_report
        if cfg.get('successor_backup_guard',False):
            record['successor_guard']=dict(enabled=True,applied=bool(candidate is not None and candidate.get('validated_steps')==1),
                witness=None if candidate is None else candidate.get('successor_witness'))
        if cfg.get('log_mpc_inputs',False):record['input_snapshot']=solver_input_snapshot(state,goals,obstacles,bounds,previous,cfg,guidance)
        if cfg.get('log_mpc_inputs',False) and candidate is not None:
            record['current_candidate']={k:np.asarray(candidate[k]).tolist() for k in ('states','controls','plan_controls')}
            record['current_candidate']['validated_steps']=candidate.get('validated_steps',0)
        self.last_records[label]=record
        self.histories.setdefault(label,[]).append({k:v for k,v in record.items() if k not in ('input_snapshot','local_worker','current_candidate','current_intent_repair','current_worker_projection','intent_aware_screen')})
        if candidate is None:raise RuntimeError('Local foreground: no currently validated command')
        return candidate

    def _screen_backup(self,problem,state,goals,obstacles,bounds,previous,plan,guess,guidance,deadline,
                       _include_edges=False):
        """Prepare a checked FIRST command; repetition is not a full-window claim."""
        cfg=self.config;n=cfg['horizon'];dt=cfg['dt']
        choices=backup_control_choices(guess[0],previous,bounds,cfg,include_boundaries=_include_edges)
        if time.perf_counter()>=deadline:return None,0,0
        valid,positions,angles=first_step_mask(state,choices,obstacles,bounds,previous,cfg)
        errors_xy=positions-goals[1,:2]
        heading=(angles-goals[1,2]+np.pi)%(2*np.pi)-np.pi
        velocities=choices[:,0,None]*np.column_stack((np.cos(angles),np.sin(angles)))
        guide_angle=(guidance[2][0] if len(guidance)>2 else np.arctan2(guidance[0][0,1],guidance[0][0,0]))
        scores=(np.sum(errors_xy**2*np.asarray(cfg['q_state'][:2]),axis=1)+cfg['q_state'][2]*heading**2
            +np.sum(choices**2*np.asarray(cfg['r_control']),axis=1)
            +np.sum((choices-previous)**2*np.asarray(cfg['r_delta']),axis=1)
            +guidance[1]*cfg.get('guide_velocity_weight',600.)*np.sum((velocities-guidance[0][0])**2,axis=1)
            +guidance[1]*cfg.get('guide_heading_weight',2.)*(1-np.cos(angles-guide_angle)))
        if hasattr(problem,'first_step_scores'):
            scores=problem.first_step_scores(positions,angles,choices,goals)
        for index in np.argsort(np.where(valid,scores,np.inf)):
            if not valid[index] or time.perf_counter()>=deadline:break
            command=choices[index]
            short=dict(controls=command[None,:],states=rollout(state,command[None,:],dt),plan_controls=np.zeros((1,2)))
            if not problem.validate(short,state,obstacles,bounds,previous,one_step=True):continue
            u=np.tile(command,(n,1))
            return dict(controls=u,states=rollout(state,u,dt),plan_controls=plan.copy(),cost=float(scores[index]),
                status='validated_one_step',seed='prepared_control',converged=False,
                validated_steps=1,min_slack=short['min_slack'],min_h=short['min_h'],
                **({'successor_witness':short['successor_witness']} if 'successor_witness' in short else {})),len(choices),int(valid.sum())
        if (not _include_edges and cfg.get('backup_increment_boundaries',False)
                and time.perf_counter()<deadline):
            # A nonempty first-step mask can still yield NO usable command
            # after successor validation. Cover the actual increment-box
            # edges then as well; never relax validation or the deadline.
            return self._screen_backup(problem,state,goals,obstacles,bounds,previous,
                plan,guess,guidance,deadline,_include_edges=True)
        if cfg.get('infeasible_escape',False) and not valid.any() and obstacles and time.perf_counter()<deadline:
            # This is explicitly NOT a feasible DCBF solution. Keep input bounds,
            # protect currently safe barriers that zero can keep safe, and require an
            # improvement over the zero-command worst residual before using it.
            packed=obstacle_batch(obstacles,2,cfg['gamma'])
            h0,h1,_,_=first_step_values(state,choices,packed,cfg['margin'],dt)
            _,zero_h,_,_=first_step_values(state,np.zeros((1,2)),packed,cfg['margin'],dt)
            input_valid,_,_=first_step_mask(state,choices,[],bounds,previous,cfg)
            protected=(h0>=-2e-6)&(zero_h[:,0]>=-2e-6)
            input_valid&=np.all(h1[protected]>=-2e-6,axis=0)
            residual=np.min(h1-(1-packed.gamma[:,None])*h0[:,None],axis=0)
            zero_residual=float(np.min(zero_h[:,0]-(1-packed.gamma)*h0))
            if input_valid.any():
                value=float(np.max(residual[input_valid]))
                eligible=input_valid&(residual>=value-1e-9)
                index=int(np.argmin(np.where(eligible,scores,np.inf)))
                if value>zero_residual+2e-6:
                    u=np.tile(choices[index],(n,1))
                    return dict(controls=u,states=rollout(state,u,dt),plan_controls=plan.copy(),cost=float(scores[index]),
                        status='best_effort_escape',seed='escape_control',converged=False,validated_steps=0,
                        min_slack=float(residual[index]),min_h=float(min(h0.min(),h1[:,index].min())),
                        escape_zero_min_slack=zero_residual,escape_next_h=h1[:,index].tolist(),
                        escape_initial_h=h0.tolist()),len(choices),0
        return None,len(choices),int(valid.sum())

    def _full_backup(self,problem,state,goals,obstacles,bounds,previous,controls,plan,guidance,source):
        """Use the original validator and symbolic MPC cost, not preview scores."""
        candidate=dict(controls=np.array(controls,copy=True),plan_controls=np.array(plan,copy=True),
            states=rollout(state,controls,self.config['dt']),status='validated_full_backup',
            seed=source,converged=False,validated_steps=self.config['horizon'])
        if not problem.validate(candidate,state,obstacles,bounds,previous):return None
        vectors,level=guidance[:2]
        headings=guidance[2] if len(guidance)>2 else np.arctan2(vectors[:,1],vectors[:,0])
        candidate['cost']=problem.candidate_cost(candidate,goals,previous,guidance,obstacles)
        return candidate if np.isfinite(candidate['cost']) else None

    def solve(self, state, goals, obstacles, bounds, last_solution, label,
              deadline=None, applied_previous=None, seed_shift=1, cycle_token=None):
        if self.config.get('realtime',False):
            return self._solve_realtime(state,goals,obstacles,bounds,last_solution,label,
                deadline,applied_previous,seed_shift,cycle_token)
        return self._solve_legacy(state,goals,obstacles,bounds,last_solution,label,cycle_token)

    def _solve_realtime(self,state,goals,obstacles,bounds,last,label,deadline,previous,shift,token):
        begin=time.perf_counter();cfg=self.config;n=cfg['horizon'];dt=cfg['dt']
        command_deadline=deadline if deadline is not None else begin+cfg.get('manager_wall_time',.085)
        budget_guard=bool(cfg.get('cycle_budget_guard',False))
        finish_reserve=cfg.get('cycle_finish_reserve',.015 if cfg.get('cycle_scheduler_guard',False) else .008) if budget_guard else 0.
        deadline=min(command_deadline-finish_reserve,begin+cfg.get('manager_wall_time',.085))
        state=np.asarray(state,float);goals=np.asarray(goals,float)
        if previous is None:previous=np.zeros(2)
        previous=np.asarray(previous,float)
        key=(len(obstacles),bool(cfg['delta_limit']))
        if key not in self.problems:
            self.problems[key]=make_mpc_problem(cfg,*key);self.builds+=1
        problem=self.problems[key]
        memory=self.robot_memory.setdefault(label,dict(positions=deque(maxlen=11),cooldown=0,preferred=1,hold=0))
        if budget_guard:
            post_history=memory.setdefault('postprocess_history',deque(maxlen=16));post_history.append(0.)
            measured_reserve=.008+1.25*max(post_history)
        else:measured_reserve=0.
        memory['positions'].append(state[:2].copy())
        if cfg.get('formation_intent_support',False):memory['intent_sequence']=token
        memory['cooldown']=max(0,memory['cooldown']-1)
        if cfg.get('progress_guidance',False) or cfg.get('rear_pass',False) or cfg.get('spatial_pass',False):memory.update(progress_previous=previous.copy(),progress_bounds=list(bounds))
        signature=tuple((o.get('name',str(i)),o.get('gamma',cfg['gamma'])) for i,o in enumerate(obstacles))
        usable=last is not None and np.shape(last.get('controls'))==(n,2)
        shift=min(n,max(1,int(shift)))
        if usable:
            controls=np.asarray(last['controls'])
            guess=np.vstack((controls[shift:],np.tile(controls[-1],(shift,1))))
            q=np.asarray(last.get('plan_controls',np.zeros((n,2))))
            plan=np.vstack((q[shift:],np.tile(q[-1],(shift,1))))
        else:
            delta=goals[1,:2]-state[:2]
            target=np.arctan2(delta[1],delta[0]) if np.linalg.norm(delta)>1e-8 else goals[0,2]
            angle=(target-state[2]+np.pi)%(2*np.pi)-np.pi
            guess=np.tile([cfg['fallback_kv']*np.linalg.norm(delta)*np.cos(angle),cfg['fallback_kw']*angle],(n,1))
            plan=np.diff(goals[:,:2],axis=0)/dt
        guess[:,0]=np.clip(guess[:,0],*bounds)
        guess[:,1]=np.clip(guess[:,1],-cfg['omega_max'],cfg['omega_max'])
        plan=np.clip(plan,-cfg['plan_v_max'],cfg['plan_v_max'])
        seed='shifted' if usable else 'tracking';side=None
        prepared=None;full_backup=None;prepare_ms=0.;checked=0;screen_valid=0
        execution_backup=cfg.get('execution_backup',False)
        if execution_backup:
            prepare_begin=time.perf_counter()
            # Do this before reference preview or NLP can spend the remaining budget.
            prepared,checked,screen_valid=self._screen_backup(problem,state,goals,obstacles,bounds,
                previous,plan,guess,(np.zeros((n,2)),0.),deadline if budget_guard else command_deadline)
            prepare_ms=1000*(time.perf_counter()-prepare_begin)
        preview_begin=time.perf_counter();preview_budget_hit=False;timeout_carry=False
        preview_config=(dict(cfg,bounded_local_reference=cfg.get('bounded_local_reference',True),
            align_reference_hypotheses=cfg.get('align_reference_hypotheses',True),
            predictive_obstruction=cfg.get('predictive_obstruction',cfg.get('predictive_bypass',False)),
            active_side_lock=cfg.get('active_side_lock',cfg.get('predictive_bypass',False)),
            relative_avoidance_flow=cfg.get('relative_avoidance_flow',cfg.get('predictive_bypass',False)),_preview_deadline=min(deadline-.030,
            preview_begin+cfg.get('progress_wall_time',.025))) if execution_backup else cfg)
        try:guidance=continuous_guidance(state,goals,obstacles,preview_config,memory)
        except PreviewBudgetExceeded:
            memory.pop('return_admission_previous',None)
            memory.pop('return_admission_external',None)
            memory.pop('progress_plan',None)
            if cfg.get('rear_pass',False):memory['rear_summary']=dict(mode='budget_abstain')
            if cfg.get('spatial_pass',False):memory['spatial_summary']=dict(mode='budget_abstain')
            memory['progress_summary']=dict(mode='budget_deferred',decision_id=memory.get('progress_counter',0))
            guidance=np.zeros((n,2)),0.;preview_budget_hit=True
            if (cfg.get('spatial_timeout_carry',False) and cfg.get('spatial_pass',False)
                    and usable and time.perf_counter()<deadline-.005):
                carried=checked_spatial_guidance_carry(problem,state,obstacles,bounds,previous,guess,cfg)
                if carried is not None:
                    memory['progress_plan']=carried
                    guidance=carried['plan_controls'],1.,carried['states'][1:,2].copy()
                    memory['spatial_summary']=dict(mode='budget_validated_carry',
                        preview_scope='original_hard_prefix_only',validated_steps=n,
                        min_model_slack=carried.get('min_slack'))
                    timeout_carry=True
        preview_ms=1000*(time.perf_counter()-preview_begin)
        if execution_backup and time.perf_counter()<deadline-.005:
            prepare_begin=time.perf_counter()
            proposals=[(seed,guess,plan)]
            preview=memory.get('progress_plan')
            if preview is not None:proposals.append(('progress_prefix',preview['controls'],preview['plan_controls']))
            for source,u,q in proposals:
                if time.perf_counter()>=deadline-.005:break
                candidate=self._full_backup(problem,state,goals,obstacles,bounds,previous,u,q,guidance,source)
                if candidate is not None and (full_backup is None or candidate['cost']<full_backup['cost']):full_backup=candidate
            prepare_ms+=1000*(time.perf_counter()-prepare_begin)
        pending=memory.setdefault('pending_turns',[])
        if self.recovery and pending and (full_backup is None or cfg.get('pending_seed_with_backup',False)):
            side=pending.pop(0);guess=np.tile([min(.12,bounds[1]),side*min(1.2,cfg['omega_max'])],(n,1))
            seed='turn_left' if side>0 else 'turn_right'
        dual=None
        if (usable and side is None and last.get('signature')==signature and last.get('converged',False)
                and cfg.get('dual_warm_start',True) and np.shape(last.get('lam_g'))==(problem.opti.ng,)
                and np.linalg.norm(state[:2]-last['states'][0,:2])<.25):
            dual=np.asarray(last['lam_g']).copy()
            for _ in range(shift):dual=dual[problem.dual_shift]
        if full_backup is not None and side is None:
            guess=full_backup['controls'].copy();plan=full_backup['plan_controls'].copy()
            if full_backup['seed']!=seed:dual=None
            seed=full_backup['seed']
        trace=[];best=None;errors=[]
        # Exactly one NLP per period. Alternative seeds are carried to later
        # periods rather than serially consuming this period's control budget.
        reserve=max(cfg.get('fallback_reserve',.010),.020 if execution_backup else 0.,measured_reserve)
        objective_certificate=feasible_objective_certificate(full_backup,cfg,guidance) if budget_guard else None
        if objective_certificate is None and time.perf_counter()<deadline-reserve-.005:
            try:
                best=problem.solve(state,goals,obstacles,bounds,previous,guess,plan,guidance,
                    deadline=deadline-reserve,dual_guess=dual)
                best['seed']=seed
            except RuntimeError as exc:errors.append(str(exc).splitlines()[-1])
            trace.append(dict(problem.last_attempt,seed=seed))
            if budget_guard:post_history[-1]=max(0.,problem.last_attempt.get('validation_ms',0.)/1000.)
        elif objective_certificate is None:errors.append('No remaining NLP budget')
        if full_backup is not None and (best is None or full_backup['cost']<best['cost']):best=full_backup
        if best is None and prepared is not None:best=prepared
        full_candidate=best is not None
        if execution_backup:full_candidate=best is not None and best['validated_steps']==n
        converged=bool(full_candidate and best.get('converged',False))
        current_h=barrier_values(np.tile(state,(n+1,1)),obstacles,cfg['margin'])
        near=bool(current_h.size and current_h[:,0].min()<.08)
        stopped=(len(memory['positions'])==11 and np.linalg.norm(state[:2]-memory['positions'][0])<.008)
        quiet=best is None or (abs(best['controls'][0,0])<.01 and abs(best['controls'][0,1])<.4)
        recovery=(self.recovery and (best is None or (near and stopped and quiet
                    and np.linalg.norm(goals[0,:2]-state[:2])>.15 and memory['cooldown']==0)))
        if recovery and not pending:
            if side is None:pending.extend([memory['preferred'],-memory['preferred']])
            else:pending.extend([-side])
            memory['cooldown']=max(1,int(1.5/dt))
        if (best is not None and side is not None and not quiet
                and (not cfg.get('pending_seed_with_backup',False) or best.get('seed')==seed)):
            memory['preferred']=side;pending.clear()
        fallback_begin=time.perf_counter()
        if best is None and not execution_backup:
            choices=backup_control_choices(guess[0],previous,bounds,cfg,include_boundaries=False)
            if trace and 'iterate_control' in trace[-1]:choices=np.vstack((np.asarray(trace[-1]['iterate_control']),choices))
            valid,positions,angles=first_step_mask(state,choices,obstacles,bounds,previous,cfg)
            if cfg.get('backup_increment_boundaries',False) and not valid.any() and time.perf_counter()<command_deadline:
                choices=backup_control_choices(guess[0],previous,bounds,cfg)
                if trace and 'iterate_control' in trace[-1]:choices=np.vstack((np.asarray(trace[-1]['iterate_control']),choices))
                valid,positions,angles=first_step_mask(state,choices,obstacles,bounds,previous,cfg)
            screen_valid=int(valid.sum())
            errors_xy=positions-goals[1,:2]
            heading=(angles-goals[1,2]+np.pi)%(2*np.pi)-np.pi
            velocities=choices[:,0,None]*np.column_stack((np.cos(angles),np.sin(angles)))
            guide_angle=np.arctan2(guidance[0][0,1],guidance[0][0,0])
            scores=(np.sum(errors_xy**2*np.asarray(cfg['q_state'][:2]),axis=1)+cfg['q_state'][2]*heading**2
                +np.sum(choices**2*np.asarray(cfg['r_control']),axis=1)
                +np.sum((choices-previous)**2*np.asarray(cfg['r_delta']),axis=1)
                +guidance[1]*cfg.get('guide_velocity_weight',600.)*np.sum((velocities-guidance[0][0])**2,axis=1)
                +guidance[1]*cfg.get('guide_heading_weight',2.)*(1-np.cos(angles-guide_angle)))
            checked=len(choices)
            for index in np.argsort(np.where(valid,scores,np.inf)):
                if not valid[index] or time.perf_counter()>command_deadline:break
                command=choices[index]
                short=dict(controls=command[None,:],states=rollout(state,command[None,:],dt),
                           plan_controls=np.zeros((1,2)))
                if not problem.validate(short,state,obstacles,bounds,previous,one_step=True):continue
                u=np.tile(command,(n,1))
                best=dict(controls=u,states=rollout(state,u,dt),plan_controls=plan.copy(),cost=float(scores[index]),
                    status='validated_one_step',seed='screened_control',converged=False,
                    validated_steps=1,min_slack=short['min_slack'],min_h=short['min_h'],
                    **({'successor_witness':short['successor_witness']} if 'successor_witness' in short else {}))
                break
        fallback_ms=1000*(time.perf_counter()-fallback_begin)
        result_status=('no_validated_control' if best is None else 'best_effort_escape' if best.get('status')=='best_effort_escape' else
                       'converged' if converged else 'validated_full_backup' if best.get('status')=='validated_full_backup'
                       else 'feasible_iterate' if full_candidate else 'validated_one_step')
        record=dict(cycle_token=token,attempts=len(trace),failed_attempts=sum(not t.get('feasible',False) for t in trace),
            success=converged,accepted_candidate=best is not None,status=result_status,
            recovery_triggered=bool(recovery or side is not None),recovery_improved=False,
            recovery_candidate_found=bool(best is not None and side is not None),
            seed=seed,cost=best['cost'] if best is not None else None,
            prediction_risk=bool(cfg.get('prediction_risk',False)),
            constraint_mode=cfg.get('constraint_mode','dcbf'),risk_penalty=cfg.get('risk_penalty','clearance_quartic'),
            explored_with_backup=bool(side is not None and full_backup is not None),
            risk_cost=best.get('risk_cost') if best is not None else None,
            min_cbf_slack=best.get('min_slack') if best is not None else None,
            wall_ms=1000*(time.perf_counter()-begin),guide_level=guidance[1],
            guide_obstacle=memory.get('guide_index'),errors=errors,attempt_trace=trace,
            fallback_ms=fallback_ms,fallback_checked=checked,fallback_screen_valid=screen_valid,dual_warm=dual is not None,
            budget_expired=time.perf_counter()>deadline,pending_turns=list(pending))
        if cfg.get('successor_backup_guard',False):
            record['successor_guard']=dict(enabled=True,applied=bool(best is not None and best.get('validated_steps')==1),
                witness=None if best is None else best.get('successor_witness'))
        if execution_backup:
            record.update(execution_backup=True,backup_prepare_ms=prepare_ms,
                preview_ms=preview_ms,preview_budget_hit=preview_budget_hit,
                preview_budget_ms=1000*cfg.get('progress_wall_time',.025),
                backup_prepared=prepared is not None and prepared.get('validated_steps',0)>0,
                escape_prepared=prepared is not None and prepared.get('status')=='best_effort_escape',
                full_backup_prepared=full_backup is not None,
                accepted_source=best.get('seed') if best is not None else None,
                accepted_validated_steps=best.get('validated_steps',0) if best is not None else 0)
            if best is not None and best.get('status')=='best_effort_escape':
                record.update(escape_zero_min_slack=best['escape_zero_min_slack'],
                    escape_initial_h=best['escape_initial_h'],escape_next_h=best['escape_next_h'])
        if budget_guard:
            record['cycle_budget']=dict(command_deadline=command_deadline,work_deadline=deadline,
                finish_reserve_ms=1000*finish_reserve,postprocess_reserve_ms=1000*reserve,
                nlp_started=any(a.get('native_started',True) for a in trace),observed_postprocess_ms=1000*post_history[-1],
                remaining_at_return_ms=1000*(command_deadline-time.perf_counter()),
                objective_certificate=objective_certificate)
        if current_h.size:record['min_model_h0']=float(current_h[:,0].min())
        if cfg.get('progress_guidance',False):attach_progress_record(record,memory)
        if cfg.get('rear_pass',False):record['rear_pass']=dict(memory.get('rear_summary',{}))
        if cfg.get('spatial_pass',False):record['spatial_pass']=dict(memory.get('spatial_summary',{}))
        if cfg.get('peer_recovery_corridor',False):record['peer_recovery']=dict(memory.get('peer_recovery_summary',{}))
        if cfg.get('formation_intent_support',False):
            record['formation_intent']=dict(memory.get('intent_summary',{}))
            record['intent_proposal']=memory.get('intent_proposal')
        if cfg.get('spatial_timeout_carry',False):record['spatial_timeout_carry']=timeout_carry
        if cfg.get('log_mpc_inputs',False):record['input_snapshot']=solver_input_snapshot(state,goals,obstacles,bounds,previous,cfg,guidance)
        history_record=({k:v for k,v in record.items() if k!='input_snapshot'}
            if cfg.get('compact_solver_history',False) else record)
        self.histories.setdefault(label,[]).append(history_record);self.last_records[label]=record
        if best is None:
            raise RuntimeError(label+': no validated control within the current computation budget')
        best.update(success=converged,signature=signature,obstacle_count=len(obstacles))
        return best

    def _solve_legacy(self, state, goals, obstacles, bounds, last_solution, label, cycle_token=None):
        begin = time.perf_counter()
        cfg, n = self.config, self.config['horizon']
        state, goals = np.asarray(state, float), np.asarray(goals, float)
        controls = None if last_solution is None else last_solution.get('controls')
        plans = None if last_solution is None else last_solution.get('plan_controls')
        valid_last = controls is not None and np.shape(controls) == (n, 2)
        previous = np.asarray(controls)[0].copy() if valid_last else None
        key = (len(obstacles), bool(cfg['delta_limit'] and previous is not None))
        if key not in self.problems:
            self.problems[key] = make_mpc_problem(cfg, *key)
            self.builds += 1
        problem = self.problems[key]
        if valid_last:
            guess = np.vstack((controls[1:], controls[-1:])).copy()
        else:
            difference = goals[1, :2]-state[:2]
            angle = np.arctan2(difference[1], difference[0]) if np.linalg.norm(difference)>1e-8 else goals[0, 2]
            heading_error = (angle-state[2]+np.pi)%(2*np.pi)-np.pi
            command = [np.clip(cfg['fallback_kv']*np.linalg.norm(difference)*np.cos(heading_error), *bounds),
                       np.clip(cfg['fallback_kw']*heading_error, -cfg['omega_max'], cfg['omega_max'])]
            guess = np.tile(command, (n, 1))
        guess[:, 0] = np.clip(guess[:, 0], *bounds)
        guess[:, 1] = np.clip(guess[:, 1], -cfg['omega_max'], cfg['omega_max'])
        if cfg.get('feasible_seed_search', False) and obstacles:
            # A changing visible-contour envelope can invalidate the shifted
            # primal guess. Screen cheap rollouts before calling the NLP; this
            # changes initialization only, never the objective or constraints.
            def seed_score(seed):
                predicted = rollout(state, seed, cfg['dt'])
                h = barrier_values(predicted, obstacles, cfg['margin'])
                gammas = np.array([o.get('gamma',cfg['gamma']) for o in obstacles])[:,None]
                slack = h[:, 1:]-(1-gammas)*h[:, :-1]
                worst = float(slack.min())
                tracking = float(np.sum((predicted[:, :2]-goals[:, :2])**2))
                return worst, tracking
            initial_slack, initial_error = seed_score(guess)
            if initial_slack < -2e-4:
                candidates = [(guess, initial_slack, initial_error)]
                for speed in (-.2, -.1, 0., .1, .2):
                    for yaw_rate in (-1.2, 0., 1.2):
                        seed = np.tile([np.clip(speed,*bounds),
                            np.clip(yaw_rate,-cfg['omega_max'],cfg['omega_max'])],(n,1))
                        slack, tracking = seed_score(seed)
                        candidates.append((seed,slack,tracking))
                feasible = [item for item in candidates if item[1]>=-2e-6]
                choice = min(feasible,key=lambda item:item[2]) if feasible else max(candidates,key=lambda item:item[1])
                guess = choice[0].copy()
        if plans is not None and np.shape(plans) == (n, 2):
            plan_guess = np.vstack((plans[1:], plans[-1:]))
        else:
            plan_guess = np.diff(goals[:, :2], axis=0)/cfg['dt']
        plan_guess = np.clip(plan_guess, -cfg['plan_v_max'], cfg['plan_v_max'])
        memory = self.robot_memory.setdefault(label, {'positions': deque(maxlen=11),
                   'cooldown': 0, 'preferred': 1, 'hold': 0})
        if cfg.get('progress_guidance',False):memory.update(progress_previous=np.zeros(2) if previous is None else np.array(previous),progress_bounds=list(bounds))
        guidance = continuous_guidance(state, goals, obstacles, cfg, memory)
        attempts, errors, trace = 0, [], []

        def attempt(seed, name):
            nonlocal attempts
            attempts += 1
            try:
                result = problem.solve(state, goals, obstacles, bounds, previous, seed, plan_guess, guidance)
                result['seed'] = name
                trace.append(dict(problem.last_attempt,seed=name))
                return result
            except RuntimeError as error:
                errors.append(str(error).splitlines()[-1])
                trace.append(dict(problem.last_attempt,seed=name))
                return None

        best = attempt(guess, 'shifted' if valid_last else 'tracking')
        memory['positions'].append(state[:2].copy())
        memory['cooldown'] = max(0, memory['cooldown']-1)
        memory['hold'] = max(0, memory['hold']-1)
        error_norm = np.linalg.norm(goals[0, :2]-state[:2])
        current_h = barrier_values(np.tile(state, (n+1, 1)), obstacles, cfg['margin'])
        near = bool(current_h.size and current_h[:, 0].min() < .08)
        stopped = (len(memory['positions']) == memory['positions'].maxlen
                   and np.linalg.norm(state[:2]-memory['positions'][0]) < .008)
        quiet = best is None or (abs(best['controls'][0, 0]) < .01
                                 and abs(best['controls'][0, 1]) < .4)
        trigger = self.recovery and (best is None or (near and error_norm > .15 and quiet
                   and memory['cooldown'] == 0 and (stopped or memory['hold'] > 0)))
        improved = False
        if trigger:
            for side in (memory['preferred'], -memory['preferred']):
                seed = np.tile([min(.12, bounds[1]), side*min(1.2, cfg['omega_max'])], (n, 1))
                candidate = attempt(seed, 'turn_left' if side > 0 else 'turn_right')
                if candidate is not None and (best is None or candidate['cost'] < best['cost']-1e-5*max(1., abs(best['cost']))):
                    best = candidate
                    memory['preferred'] = side
                    improved = True
            memory['cooldown'] = max(1, int(1.5/cfg['dt']))
            if improved:
                memory['hold'] = max(1, int(3.0/cfg['dt']))
        success = best is not None
        if best is None:
            # Only validated fallback controls may reach the plant.
            for seed, name in ((guess, 'validated_shift'), (np.zeros((n, 2)), 'validated_stop')):
                candidate = {'states': rollout(state, seed, cfg['dt']), 'controls': seed.copy(),
                             'plan_controls': plan_guess.copy(), 'cost': float('nan'),
                             'status': name, 'seed': name}
                if problem.validate(candidate, state, obstacles, bounds, previous, one_step=True):
                    best = candidate
                    break
            if best is None:
                record=dict(cycle_token=cycle_token,attempts=attempts,failed_attempts=len(errors),success=False,
                    recovery_triggered=bool(trigger),recovery_improved=False,seed='none',status='no_validated_control',
                    cost=None,min_cbf_slack=None,wall_ms=1000*(time.perf_counter()-begin),
                    guide_level=guidance[1],guide_obstacle=memory.get('guide_index'),errors=errors,attempt_trace=trace)
                self.histories.setdefault(label,[]).append(record);self.last_records[label]=record
                raise RuntimeError(label+': no validated one-step fallback; refusing an unchecked control')
            values = barrier_values(best['states'], obstacles, cfg['margin'])
            best['min_h'] = float(values.min()) if values.size else float('nan')
        record = {'attempts': attempts, 'failed_attempts': len(errors), 'success': success,
                  'cycle_token':cycle_token,'attempt_trace':trace,
                  'recovery_triggered': bool(trigger), 'recovery_improved': bool(improved),
                  'seed': best['seed'], 'status': best['status'], 'cost': best['cost'],
                  'min_cbf_slack': best['min_slack'], 'wall_ms': 1000*(time.perf_counter()-begin),
                  'guide_level': guidance[1], 'guide_obstacle': memory.get('guide_index'),
                  'guide_side': memory.get('guide_side'),
                  'route_switches': memory.get('route_switches', 0),
                  'route_cost_ccw': memory.get('route_cost_ccw', float('nan')),
                  'route_cost_cw': memory.get('route_cost_cw', float('nan')),
                  'projected_follow': memory.get('projected_follow', False),
                  'errors': errors}
        if cfg.get('progress_guidance',False):attach_progress_record(record,memory)
        self.histories.setdefault(label, []).append(record);self.last_records[label]=record
        best.update(success=success, obstacle_count=len(obstacles))
        return best

    def summary(self):
        summary = {'cached_problem_builds': self.builds, 'recovery_enabled': self.recovery, 'robots': {}}
        for label, records in self.histories.items():
            times = [r['wall_ms'] for r in records]
            summary['robots'][label] = {'cycles': len(records),
                'solver_attempts': sum(r['attempts'] for r in records),
                'failed_attempts': sum(r['failed_attempts'] for r in records),
                'failed_cycles': sum(not r.get('accepted_candidate',r['status']!='no_validated_control') for r in records),
                'nonconverged_cycles':sum(not r['success'] for r in records),
                'validated_limited_cycles':sum(r.get('accepted_candidate',r['status']!='no_validated_control') and not r['success'] for r in records),
                'recovery_triggers': sum(r['recovery_triggered'] for r in records),
                'recovery_improvements': sum(r['recovery_improved'] for r in records),
                'recovery_candidates_found':sum(r.get('recovery_candidate_found',False) for r in records),
                'cycle_mean_ms': float(np.mean(times)), 'cycle_max_ms': float(np.max(times)),
                'cycle_p95_ms':float(np.percentile(times,95)),'cycle_p99_ms':float(np.percentile(times,99)),
                'ipopt_iterations':sum(max(0,t.get('iterations',0)) for r in records for t in r.get('attempt_trace',[])),
                'deadline_stops':sum(t.get('deadline_stop',False) or 'WallTime' in t.get('status','')
                    for r in records for t in r.get('attempt_trace',[]))}
        return summary
