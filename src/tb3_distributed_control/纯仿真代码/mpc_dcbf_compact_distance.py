"""Soft trigger/support distances. Original MPC obstacles and DCBF stay intact."""
import numpy as np


def ellipse_exterior_distance(local,axes):
    """Exact outside Euclidean distance to an axis-aligned ellipse; zero inside.

    Monotone Lagrange-multiplier bisection. Interior depth is deliberately not
    reported: zero already triggers every nonnegative soft threshold.
    """
    p=np.asarray(local,float);a=np.broadcast_to(np.asarray(axes,float),p.shape)
    if not np.isfinite(p).all() or not np.isfinite(a).all() or np.any(a<=0):raise ValueError('Invalid ellipse distance inputs')
    outside=np.sum((p/a)**2,axis=-1)>1.;lower=np.zeros(p.shape[:-1]);upper=np.linalg.norm(a*p,axis=-1)
    aa=a*a
    for _ in range(40):
        middle=(lower+upper)/2
        value=np.sum((a*p/(middle[...,None]+aa))**2,axis=-1)
        lower=np.where(value>1,middle,lower);upper=np.where(value>1,upper,middle)
    multiplier=(lower+upper)/2;closest=aa*p/(multiplier[...,None]+aa)
    return np.where(outside,np.linalg.norm(closest-p,axis=-1),0.)


def exterior_gaps(states,obstacles,config):
    from mpc_dcbf_cached_solver import obstacle_batch
    batch=obstacle_batch(obstacles,len(states),config['gamma'])
    delta=np.asarray(states)[None,:,:2]-batch.centers;c,s=batch.cosine,batch.sine
    local=np.stack((c*delta[:,:,0]+s*delta[:,:,1],-s*delta[:,:,0]+c*delta[:,:,1]),axis=-1)
    # This is exactly the original h>=0 ellipse, not a smaller body or margin.
    expanded=batch.axes*(1+config['margin']/batch.axes[:,:,1,None])
    return ellipse_exterior_distance(local,expanded)


def intent_distance_context(state,goals,peers,previous,now,config):
    from mpc_dcbf_cached_solver import rollout,progress_targets
    dt=config['dt'];n=config['horizon'];seconds=float(config.get('intent_support_preview_seconds',2.))
    steps=max(1,round(seconds/dt));times=np.arange(steps+1)*dt
    targets=progress_targets(goals,times,dt,config)
    feed=(goals[1,:2]-goals[0,:2])/dt;f=feed/np.linalg.norm(feed);normal=np.array([-f[1],f[0]])
    normals=np.tile(normal,(len(times),1));kind='constant_tangent'
    if config.get('curved_reference',False):
        from mpc_dcbf_curve_reference import geometry
        try:normals=geometry(targets,dt)[1];kind='local_curved_nominal'
        except ValueError:kind='constant_tangent_fallback'
    actual=rollout(np.asarray(state),np.tile(previous,(n,1)),dt)
    gaps=exterior_gaps(actual,peers,config).min(axis=1)
    return dict(targets=targets,normals=normals,clock=now+times,now=now,feed=feed,
        yaw=float(np.arctan2(f[1],f[0])),motion_gaps={p['name']:float(v) for p,v in zip(peers,gaps)},
        preview_seconds=steps*dt,frame=kind)


def intent_request_relevance(peer,packet,goals,context,config,was_member=False):
    from mpc_dcbf_cached_solver import sample_formation_intent
    from mpc_dcbf_static_obstacles import obstacle_axes
    p=np.asarray(packet,float);offset,_=sample_formation_intent(p,context['clock'])
    angle=p[5]-context['yaw'];c,s=np.cos(angle),np.sin(angle);n=context['normals']
    source_normals=np.c_[c*n[:,0]-s*n[:,1],s*n[:,0]+c*n[:,1]]
    age=max(0.,context['now']-p[2]);origin=p[3:5]+age*context['feed']
    requested=origin+(context['targets']-goals[0,:2])+offset[:,None]*source_normals
    # Enclose the ORIGINAL hard safety ellipse over its available window,
    # including its radial ego-margin expansion. A max(raw_axis)+margin
    # circle would be too small for a long anisotropic safety ellipse.
    axes=np.array([obstacle_axes(peer,j) for j in range(config['horizon']+1)])
    radius=float((axes*(1+config['margin']/axes[:,1,None])).max())
    request_gap=float((np.linalg.norm(context['targets']-requested,axis=1)-radius).min())
    motion_gap=context['motion_gaps'][peer['name']]
    on=float(config.get('intent_support_clearance',.04));off=on+float(config.get('intent_support_release_hysteresis',.03))
    threshold=off if was_member else on
    return dict(accepted=min(motion_gap,request_gap)<=threshold+1e-9,
        actual_motion_min_clearance=motion_gap,requested_path_circle_gap=request_gap,
        threshold=threshold,was_member=was_member,preview_seconds=context['preview_seconds'],
        frame=context['frame'],scope='Soft demand relevance, not a peer execution promise; all hard peer constraints retained')
