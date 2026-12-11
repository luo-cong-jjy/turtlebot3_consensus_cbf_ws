"""Reference MPC-D-CBF control-core adaptation for the common Burger plant.

Source: MPC-D-CBF-main/local_planner/scripts/local_planner.py:MPC_ellip.
Only x/y/theta and v/omega are optimized. Full N-step indexing, shared
heading-first dynamics, Burger bounds/increments, timed goals, caching and
current-model/deadline checks are explicit platform adaptations. This is not
the original complete perception/path-planning system or its published result.
"""
import time
import numpy as np
import casadi as ca
from mpc_dcbf_cached_solver import (IterationDeadline,rollout,barrier_values,
                                   safety_residuals,obstacle_batch)


def physical_velocity_transport(states,controls):
    """IPC compatibility only, never an auxiliary optimized planning signal."""
    return controls[:,:1]*np.column_stack((np.cos(states[1:,2]),np.sin(states[1:,2])))


def reference_objective(states,controls,goals):
    n=len(controls);value=0.
    for j in range(n):
        weights=np.array([1.+.05*j,1.+.05*j,.02+.005*j])
        error=states[j+1]-goals[j+1]
        value+=.1*float(np.sum(error**2*weights))+float(np.sum(controls[j]**2*[.1,.02]))
    return value+float(np.sum((states[n]-goals[n])**2*[5.,5.,.1]))


class ReferenceMPCDCBFProblem:
    """Independent direct-state NLP; no r/q variables or guidance objective."""
    def __init__(self,config,obstacle_count,first_delta_bound):
        if config.get('constraint_mode','dcbf')!='dcbf' or not config.get('suppress_guidance',False):
            raise ValueError('Reference core requires DCBF and suppressed added guidance')
        if any(config.get(k,False) for k in ('spatial_pass','rear_pass','prediction_risk','formation_intent_support','cycle_budget_guard')):
            raise ValueError('Reference core does not contain the proposed guidance/coordination')
        self.config=dict(config);self.n=config['horizon'];self.dt=config['dt'];self.constraint_mode='dcbf'
        self.opti=op=ca.Opti();n=self.n
        self.x=x=op.variable(n+1,3);self.u=u=op.variable(n,2)
        self.initial=op.parameter(3);self.goal=op.parameter(n+1,3)
        self.previous=op.parameter(2);self.v_bounds=op.parameter(2)
        self.centers=op.parameter(n+1,2*obstacle_count) if obstacle_count else None
        self.axes=op.parameter(n+1,2*obstacle_count) if obstacle_count else None
        self.angles=op.parameter(n+1,obstacle_count) if obstacle_count else None
        self.gamma=op.parameter(obstacle_count) if obstacle_count else None
        op.subject_to(x[0,:]==self.initial.T)
        op.subject_to(op.bounded(self.v_bounds[0],u[:,0],self.v_bounds[1]))
        op.subject_to(op.bounded(-config['omega_max'],u[:,1],config['omega_max']))
        if config['delta_limit']:
            if first_delta_bound:
                op.subject_to(op.bounded(-config['delta_v'],u[0,0]-self.previous[0],config['delta_v']))
                op.subject_to(op.bounded(-config['delta_w'],u[0,1]-self.previous[1],config['delta_w']))
            for j in range(1,n):
                op.subject_to(op.bounded(-config['delta_v'],u[j,0]-u[j-1,0],config['delta_v']))
                op.subject_to(op.bounded(-config['delta_w'],u[j,1]-u[j-1,1],config['delta_w']))
        for j in range(n):
            angle=x[j,2]+self.dt*u[j,1]
            op.subject_to(x[j+1,0]==x[j,0]+self.dt*u[j,0]*ca.cos(angle))
            op.subject_to(x[j+1,1]==x[j,1]+self.dt*u[j,0]*ca.sin(angle))
            op.subject_to(x[j+1,2]==angle)
        for k in range(obstacle_count):
            h=[]
            for j in range(n+1):
                dx=x[j,0]-self.centers[j,2*k];dy=x[j,1]-self.centers[j,2*k+1]
                c=ca.cos(self.angles[j,k]);s=ca.sin(self.angles[j,k])
                a=self.axes[j,2*k];b=self.axes[j,2*k+1]
                h.append(b*(ca.sqrt(((c*dx+s*dy)/a)**2+((-s*dx+c*dy)/b)**2+1e-12)-1)-config['margin'])
            for j in range(n):op.subject_to(h[j+1]>=(1-self.gamma[k])*h[j])
        objective=0
        for j in range(n):
            error=x[j+1,:]-self.goal[j+1,:]
            q=ca.diag(ca.DM([1.+.05*j,1.+.05*j,.02+.005*j]))
            objective+=.1*ca.mtimes([error,q,error.T])+ca.mtimes([u[j,:],ca.diag(ca.DM([.1,.02])),u[j,:].T])
        error=x[n,:]-self.goal[n,:]
        objective+=ca.mtimes([error,ca.diag(ca.DM([5.,5.,.1])),error.T])
        op.minimize(objective)
        self.cost_function=ca.Function('reference_cost_'+str(id(self)),[x,u,self.goal],[objective])
        self.dual_shift=np.arange(op.ng);offset=3
        def shift(start,count,width=1):
            for j in range(count):
                self.dual_shift[start+j*width:start+(j+1)*width]=np.arange(start+min(j+1,count-1)*width,start+(min(j+1,count-1)+1)*width)
        for _ in range(2):shift(offset,n);offset+=n
        if config['delta_limit']:
            count=n-1+int(first_delta_bound);shift(offset,count,2);offset+=2*count
        shift(offset,n,3);offset+=3*n
        for _ in range(obstacle_count):shift(offset,n);offset+=n
        if offset!=op.ng:raise RuntimeError('Reference direct-NLP dual layout mismatch')
        options={'ipopt.max_iter':config['max_iter'],'ipopt.print_level':0,'print_time':False,
                 'ipopt.acceptable_tol':1e-3,'ipopt.acceptable_obj_change_tol':1e-3}
        self.deadline_callback=None;self.last_attempt={}
        if config.get('realtime',False):
            self.deadline_callback=IterationDeadline('reference_deadline_'+str(id(self)),op.nx,op.ng,op.np)
            options.update({'ipopt.max_wall_time':config.get('nlp_wall_time',.065),
                'iteration_callback':self.deadline_callback,'iteration_callback_step':1,
                'ipopt.warm_start_init_point':'yes','ipopt.warm_start_bound_push':1e-6,
                'ipopt.warm_start_mult_bound_push':1e-6,'ipopt.warm_start_slack_bound_push':1e-6})
        op.solver('ipopt',options)

    def candidate_cost(self,candidate,goals,previous,guidance,obstacles):
        candidate['risk_cost']=0.
        candidate['plan_controls']=physical_velocity_transport(candidate['states'],candidate['controls'])
        candidate['has_auxiliary_plan']=False
        return reference_objective(candidate['states'],candidate['controls'],goals)

    def first_step_scores(self,positions,angles,controls,goals):
        error=np.column_stack((positions,angles))-goals[1]
        return .1*np.sum(error**2*[1.,1.,.02],axis=1)+np.sum(controls**2*[.1,.02],axis=1)

    def validate(self,candidate,state,obstacles,bounds,previous,one_step=False,_diagnostics=None):
        cfg=self.config;tol=2e-6
        u=np.asarray(candidate['controls']);x=np.asarray(candidate['states'])
        if u.ndim!=2 or not len(u) or u.shape[1]!=2 or x.shape!=(len(u)+1,3):return False
        if not np.isfinite(u).all() or not np.isfinite(x).all():return False
        error=float(np.max(np.abs(rollout(state,u,self.dt)-x)))
        if _diagnostics is not None:_diagnostics['dynamics_error']=error
        if error>tol:return False
        if np.min(u[:,0])<bounds[0]-tol or np.max(u[:,0])>bounds[1]+tol or np.max(np.abs(u[:,1]))>cfg['omega_max']+tol:return False
        if cfg['delta_limit']:
            increments=np.diff(u,axis=0)
            if previous is not None:increments=np.vstack((u[0]-previous,increments))
            if np.any(np.abs(increments)>np.array([cfg['delta_v'],cfg['delta_w']])+tol):return False
        h=barrier_values(x,obstacles,cfg['margin'])
        if h.size:
            slack=safety_residuals(h,obstacles,cfg);checked=slack[:,:1] if one_step else slack
            candidate['min_slack']=float(checked.min());candidate['min_h']=float((h[:,:2] if one_step else h).min())
            if checked.min() < -tol or h[:,0].min()>=-tol and candidate['min_h'] < -tol:return False
        else:candidate.update(min_slack=float('nan'),min_h=float('nan'))
        candidate['plan_controls']=physical_velocity_transport(x,u)
        candidate['has_auxiliary_plan']=False
        return True

    def solve(self,state,goals,obstacles,bounds,previous,guess,plan_guess=None,guidance=None,deadline=None,dual_guess=None):
        begin=time.perf_counter();cpu=time.thread_time();op=self.opti
        self.last_attempt=dict(status='setup',iterations=-1,deadline_stop=False,feasible=False,
                               dual_warm=False,constraint_mode='dcbf',control_core='reference_mpc_dcbf',
                               optimization_variables=op.nx,constraint_count=op.ng)
        op.set_value(self.initial,state);op.set_value(self.goal,goals)
        op.set_value(self.previous,np.zeros(2) if previous is None else previous);op.set_value(self.v_bounds,bounds)
        if obstacles:
            packed=obstacle_batch(obstacles,self.n+1,self.config['gamma'])
            op.set_value(self.centers,np.column_stack([packed.centers[k] for k in range(len(obstacles))]))
            op.set_value(self.axes,np.column_stack([packed.axes[k] for k in range(len(obstacles))]))
            op.set_value(self.angles,np.column_stack([np.arctan2(packed.sine[k],packed.cosine[k]) for k in range(len(obstacles))]))
            op.set_value(self.gamma,packed.gamma)
        op.set_initial(self.u,guess);op.set_initial(self.x,rollout(state,guess,self.dt))
        warm=dual_guess is not None and np.shape(dual_guess)==(op.ng,) and np.isfinite(dual_guess).all()
        op.set_initial(op.lam_g,dual_guess if warm else 0);self.last_attempt['dual_warm']=bool(warm)
        if self.deadline_callback is not None:
            self.deadline_callback.deadline=float('inf') if deadline is None else deadline
            self.deadline_callback.stopped=False;self.deadline_callback.iterations=0
        self.last_attempt['setup_ms']=1000*(time.perf_counter()-begin)
        started=time.perf_counter();sol=None;error=None
        try:sol=op.solve()
        except RuntimeError as exc:error=exc
        self.last_attempt['nlp_ms']=1000*(time.perf_counter()-started)
        stats=op.stats();self.last_attempt.update(status=stats.get('return_status','exception'),
            iterations=int(stats.get('iter_count',-1)),deadline_stop=bool(self.deadline_callback is not None and self.deadline_callback.stopped))
        check_begin=time.perf_counter()
        try:
            value=sol.value if sol is not None else op.debug.value
            u=np.asarray(value(self.u)).reshape(self.n,2);x=np.asarray(value(self.x)).reshape(self.n+1,3)
            candidate=dict(controls=u,states=x,plan_controls=physical_velocity_transport(x,u),
                           status=self.last_attempt['status'],converged=sol is not None,risk_cost=0.,has_auxiliary_plan=False)
            candidate['cost']=reference_objective(x,u,goals)
            valid=self.validate(candidate,np.asarray(state),obstacles,bounds,previous)
            if not valid and sol is None and self.config.get('realtime',False) and np.isfinite(u).all():
                candidate['states']=rollout(state,u,self.dt);candidate['cost']=reference_objective(candidate['states'],u,goals)
                valid=self.validate(candidate,np.asarray(state),obstacles,bounds,previous)
            self.last_attempt.update(feasible=bool(valid),finite_candidate=bool(np.isfinite(u).all() and np.isfinite(x).all()),
                                     min_cbf_slack=candidate.get('min_slack'))
            if valid and (sol is not None or self.config.get('realtime',False)):
                if sol is not None:candidate['lam_g']=np.asarray(sol.value(op.lam_g)).reshape(-1)
                candidate['validated_steps']=self.n;return candidate
            if np.isfinite(u).all():self.last_attempt['iterate_control']=u[0].tolist()
            if error is not None:raise error
            raise RuntimeError('Reference direct-MPC result failed original model checks')
        finally:
            self.last_attempt.update(validation_ms=1000*(time.perf_counter()-check_begin),wall_ms=1000*(time.perf_counter()-begin),cpu_ms=1000*(time.thread_time()-cpu))
