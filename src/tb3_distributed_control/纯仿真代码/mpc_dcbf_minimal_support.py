"""Bounded, continuity-anchored support candidates; no changes to hard MPC."""
import numpy as np


def support_trials(state,goals,peers,requests,desired,derivative,previous,now,config):
    from mpc_dcbf_cached_solver import sample_formation_intent
    from mpc_dcbf_compact_distance import intent_distance_context
    from mpc_dcbf_static_obstacles import obstacle_axes
    dt=config['dt'];n=config['horizon']
    context=intent_distance_context(state,goals,peers,previous,now,config)
    clock=context['clock'];normals=context['normals'];targets=context['targets']
    feed=context['feed'];normal=normals[0]
    lateral=float((state[:2]-goals[0,:2])@normal)
    rate=float(previous[0]*np.array([np.cos(state[2]),np.sin(state[2])])@normal)
    # An anchored return preserves current lateral position and its rate.
    return_packet=[1.,0.,now,*goals[0,:2],context['yaw'],2.,now,4.5,lateral,rate,0.]
    back,back_rate=sample_formation_intent(return_packet,clock)
    full=np.interp(clock,now+np.arange(n+1)*dt,desired)
    full_rate=np.interp(clock,now+np.arange(n+1)*dt,derivative)
    sources=[]
    by_name={p['name']:p for p in peers}
    for owner,packet in requests:
        peer=by_name.get('peer_'+str(owner))
        if peer is None:continue
        p=np.asarray(packet,float);offset,_=sample_formation_intent(p,clock)
        angle=p[5]-context['yaw'];c,s=np.cos(angle),np.sin(angle)
        source_normal=np.c_[c*normals[:,0]-s*normals[:,1],s*normals[:,0]+c*normals[:,1]]
        origin=p[3:5]+max(0.,now-p[2])*feed
        requested=origin+targets-goals[0,:2]+offset[:,None]*source_normal
        axes=np.array([obstacle_axes(peer,j) for j in range(n+1)])
        radius=float((axes*(1+config['margin']/axes[:,1,None])).max())
        sources.append((requested,radius))
    trials=[];clearance=float(config.get('intent_support_clearance',.04))
    for scale in (0.,.25,.5,.75):
        profile=back+scale*(full-back);rates=back_rate+scale*(full_rate-back_rate)
        intended=targets+profile[:,None]*normals
        if sources and all(float((np.linalg.norm(intended-p,axis=1)-r).min())>=clearance for p,r in sources):
            trials.append((scale,profile[:n+1],rates[:n+1]))
    # Original amplitude is always retained as the final fallback, with its
    # original hard-prefix/motion check in the caller. Never certify it here.
    trials.append((1.,desired,derivative))
    return trials
