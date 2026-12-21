"""Finite full-window control witnesses for the unchanged safety model.

No truth input or prescribed bypass side. A witness is for the frozen model,
not recursive feasibility, real-time guarantees or physical safety.
"""
import time
import numpy as np


def beam_path(state,goals,obstacles,bounds,previous,config,focus,deadline=float('inf')):
    from mpc_dcbf_cached_solver import obstacle_batch
    n,dt=config['horizon'],config['dt'];width=int(config.get('full_window_beam_width',24))
    batch=obstacle_batch(obstacles,n+1,config['gamma'])
    def values(poses,stage):
        delta=poses[None,:,:2]-batch.centers[:,stage,None,:]
        c,s=batch.cosine[:,stage,None],batch.sine[:,stage,None]
        local=np.stack((c*delta[...,0]+s*delta[...,1],-s*delta[...,0]+c*delta[...,1]),axis=-1)
        return batch.axes[:,stage,1,None]*(np.sqrt(np.sum((local/batch.axes[:,stage,None,:])**2,axis=-1)+1e-12)-1)-config['margin']
    states=np.asarray(state,float)[None,None,:];controls=np.empty((1,0,2));last=np.asarray(previous,float)[None]
    old_h=values(states[:,-1],0);cost=np.zeros(1)
    dv,dw=config['delta_v'],config['delta_w']
    changes=np.array([(v,w) for v in [-dv,0.,dv] for w in [-dw,-.5*dw,0.,.5*dw,dw]])
    for j in range(n):
        if time.perf_counter()>=deadline:return None,dict(reason='budget_expired',stage=j)
        count=len(states);branch=len(changes);parent=np.repeat(np.arange(count),branch)
        u=np.clip((last[:,None]+changes[None]).reshape(-1,2),[bounds[0],-config['omega_max']],[bounds[1],config['omega_max']])
        pose=states[parent,-1].copy();pose[:,2]+=dt*u[:,1]
        pose[:,:2]+=dt*u[:,:1]*np.c_[np.cos(pose[:,2]),np.sin(pose[:,2])]
        h=values(pose,j+1);res=h-(1-batch.gamma[:,None])*old_h[:,parent]
        valid=(h.min(axis=0)>=0.)&(res.min(axis=0)>=-2e-6)
        indexes=np.flatnonzero(valid)
        if not len(indexes):return None,dict(reason='no_full_window_witness',stage=j)
        error=pose[:,:2]-goals[j+1,:2]
        score=cost[parent]+dt*np.sum(error*error,axis=1)+.002*np.sum(((u-last[parent])/[dv,dw])**2,axis=1)
        # Keep tracking and escape alternatives. Otherwise a greedy tracking
        # beam may prune the brake/reverse branch before its benefit appears.
        indexes=indexes[np.argsort(score[indexes],kind='stable')]
        _,unique=np.unique(np.round(np.c_[pose[indexes],u[indexes]],7),axis=0,return_index=True)
        indexes=indexes[np.sort(unique)]
        near=indexes[np.argsort(score[indexes],kind='stable')[:max(1,width//2)]]
        escape=indexes[np.argsort(-h[focus,indexes],kind='stable')[:width]]
        keep=list(near)
        for k in escape:
            if k not in keep:keep.append(int(k))
            if len(keep)>=width:break
        keep=np.array(keep,int);p=parent[keep]
        states=np.concatenate((states[p],pose[keep,None,:]),axis=1)
        controls=np.concatenate((controls[p],u[keep,None,:]),axis=1)
        last=u[keep];old_h=h[:,keep];cost=score[keep]
    if config.get('curved_lifecycle',False):
        from mpc_dcbf_curve_lifecycle import motion_qualification
        moving=motion_qualification(controls,goals,dt)[0]
    else:moving=np.mean(np.abs(controls[:,:,0]),axis=1)>=.09
    # A momentary zero during reversal is allowed; a wait-to-miss plan is not.
    for k,path in enumerate(controls):
        run=longest=0
        for v in path[:,0]:
            run=run+1 if abs(v)<.02 else 0;longest=max(longest,run)
        moving[k]&=longest<=2 and np.linalg.norm(states[k,-1,:2]-state[:2])>=.04
    if not moving.any():return None,dict(reason='no_moving_full_window_witness',stage=n)
    k=int(np.argmin(np.where(moving,cost,np.inf)));x=states[k];u=controls[k]
    vectors=u[:,:1]*np.c_[np.cos(x[1:,2]),np.sin(x[1:,2])]
    return dict(states=x,controls=u,plan_controls=vectors),dict(reason='full_window_witness',stage=n)


def full_window_backup(problem,state,goals,obstacles,bounds,previous,config,deadline):
    """Search only when gated, then use the original full validator twice."""
    from mpc_dcbf_cached_solver import barrier_values
    from cbf_body_margin import outer_axes
    begin=time.perf_counter();report=dict(attempted=False,adopted=False,reason='not_enabled')
    def finish(candidate,reason):
        report.update(reason=reason,wall_ms=1000*(time.perf_counter()-begin))
        return candidate,report
    if not config.get('full_window_beam_backup',False):return finish(None,'not_enabled')
    if config.get('body_margin_encoding')!='outer_ellipse' or config['margin']!=0.:
        return finish(None,'unqualified_margin_encoding')
    if any(o.get('name')!='inactive' and o.get('body_margin_encoded')!=config.get('body_radius') for o in obstacles):
        return finish(None,'missing_encoded_body_margin')
    if previous is None:return finish(None,'no_applied_previous')
    state=np.asarray(state,float);goals=np.asarray(goals,float);previous=np.asarray(previous,float)
    if (state.shape!=(3,) or goals.shape!=(config['horizon']+1,3) or previous.shape!=(2,)
            or not all(np.isfinite(v).all() for v in (state,goals,previous,np.asarray(bounds)))):
        return finish(None,'invalid_input')
    h0=barrier_values(state[None],obstacles,config['margin'])[:,0]
    if not len(h0) or not np.isfinite(h0).all() or h0.min()<0:
        return finish(None,'outside_positive_model_domain')
    reserve=float(config.get('full_window_reserve',.01));eligible=[]
    ego=previous[0]*np.array([np.cos(state[2]),np.sin(state[2])])
    for i,o in enumerate(obstacles):
        if o.get('peer',False) or o.get('name')=='inactive' or not reserve+.01<=h0[i]<=.25:continue
        centers=np.asarray(o.get('prediction_centers',[]),float)
        if centers.ndim!=2 or len(centers)<2:continue
        velocity=(centers[1]-centers[0])/config['dt']
        if np.linalg.norm(velocity)<.02:continue
        relative=state[:2]-np.asarray(o['center'])
        closing=-float(relative@(ego-velocity))/max(np.linalg.norm(relative),1e-9)
        if closing>.01:eligible.append((h0[i]/closing,i,closing))
    if not eligible:return finish(None,'no_close_moving_external_target')
    _,focus,closing=min(eligible);report.update(attempted=True,focus=obstacles[focus]['name'],
        initial_h=float(h0[focus]),closing_rate=closing,reserve=reserve,unchanged_gamma=True)
    limit=min(deadline-.003,begin+float(config.get('full_window_backup_ms',10.))/1000.)
    if time.perf_counter()>=limit:return finish(None,'budget_expired')
    expanded=[dict(o) for o in obstacles];o=expanded[focus]
    axes=outer_axes([o['a'],o['b']],reserve);o.update(a=float(axes[0]),b=float(axes[1]))
    if 'prediction_axes' in o:o['prediction_axes']=outer_axes(o['prediction_axes'],reserve)
    if barrier_values(state[None],expanded,config['margin']).min()<0:
        return finish(None,'reserve_already_violated')
    candidate,detail=beam_path(state,goals,expanded,bounds,previous,config,focus,limit)
    report['search']=detail
    if candidate is None:return finish(None,detail['reason'])
    if time.perf_counter()>=limit:return finish(None,'budget_expired')
    if not problem.validate(candidate,state,expanded,bounds,previous):return finish(None,'reserve_validation_failed')
    report['minimum_reserved_h']=candidate.get('min_h')
    if not problem.validate(candidate,state,obstacles,bounds,previous):return finish(None,'original_validation_failed')
    if time.perf_counter()>=min(limit,deadline-.001):return finish(None,'budget_expired')
    report.update(adopted=True,minimum_original_h=candidate.get('min_h'),validated_steps=config['horizon'])
    candidate.update(validated_steps=config['horizon'],status='validated_full_backup',
                     seed='full_window_beam_backup',converged=False,success=False)
    return finish(candidate,'original_full_window_validated')
