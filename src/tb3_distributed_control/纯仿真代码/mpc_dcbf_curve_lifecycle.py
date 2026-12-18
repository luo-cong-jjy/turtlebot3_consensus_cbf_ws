"""Opt-in curved soft-reference rules; no change to the hard safety model."""
import numpy as np


def motion_qualification(controls, targets, dt):
    """Require moving windows relative to the local nominal route speed.

    A low-speed turn in the task is not a stop-to-wait strategy. Preserve
    three quarters of its nominal path-speed floor, capped by the old .09.
    This is reference screening only, never a hard lower bound on command v.
    """
    u=np.asarray(controls,float)
    if u.ndim==2:u=u[None]
    window=min(u.shape[1],max(1,round(1./dt)))
    nominal=np.linalg.norm(np.diff(np.asarray(targets)[:u.shape[1]+1,:2],axis=0),axis=1)
    actual=np.abs(u[:,:,0])*dt
    def sums(a):
        c=np.concatenate((np.zeros(a.shape[:-1]+(1,)),np.cumsum(a,axis=-1)),axis=-1)
        return c[...,window:]-c[...,:-window]
    floor=np.minimum(.09,.75*sums(nominal)/(window*dt))
    speed=sums(actual)/(window*dt)
    # Degenerate nominal input must not qualify a stationary reference.
    floor=np.maximum(floor,.02)
    return np.all(speed>=floor[None]-1e-9,axis=1),dict(
        minimum_window_speed=speed.min(axis=1).tolist(),
        nominal_relative_floor_min=float(floor.min()),nominal_relative_floor_max=float(floor.max()),
        window_seconds=window*dt,scope='soft_reference_only')


def corridor_section_offsets(targets,centers,axes,cosine,sine,normals,lateral):
    """Use only ellipse sections intersecting the current-to-nominal corridor.

    A far-away intersection of an infinite rotating normal is not a request
    to cross that far obstacle. All obstacles still enter the hard checks.
    """
    delta=np.asarray(targets)-np.asarray(centers);a=np.asarray(axes)
    c,s=np.asarray(cosine),np.asarray(sine);nn=np.broadcast_to(normals,delta.shape)
    local=np.c_[c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]]
    direction=np.c_[c*nn[:,0]+s*nn[:,1],-s*nn[:,0]+c*nn[:,1]]
    aa=np.sum((direction/a)**2,axis=1);bb=2*np.sum(local*direction/a**2,axis=1)
    cc=np.sum((local/a)**2,axis=1)-1.;disc=bb*bb-4*aa*cc
    root=np.sqrt(np.maximum(disc,0.));lo=(-bb-root)/(2*aa);hi=(-bb+root)/(2*aa)
    contact=(disc>=0)&(lo<=max(0.,lateral))&(hi>=min(0.,lateral))
    return dict(positive=max(0.,float(hi[contact].max())) if contact.any() else 0.,
        negative=max(0.,float(-lo[contact].min())) if contact.any() else 0.,
        contact_steps=int(contact.sum()),ignored_far_sections=int(((disc>=0)&~contact).sum()),
        scope='measured_lateral_to_nominal_corridor')


def focus_transition(old, gate):
    """Change a cleared focus for a triggered one, or request a checked return."""
    if old is None:return None,False,None
    rows=gate.get('obstacles',[]);threshold=gate['threshold']
    distance=lambda row:row.get('predicted_trigger_distance',row['predicted_min_h'])
    own=next((q for q in rows if q['name']==old['name']),None)
    if own is None or distance(own)<=threshold+.05:return None,False,None
    risks=[q for q in rows if q['name']!=old['name'] and distance(q)<=threshold+1e-9]
    if risks:
        other=min(risks,key=lambda q:(distance(q),q['predicted_min_h']))
        return other['name'],False,dict(mode='replace_cleared_focus',previous=old['name'],
            next=other['name'],previous_preview_gap=distance(own))
    return None,True,dict(mode='checked_return_from_cleared_focus',previous=old['name'],
        previous_preview_gap=distance(own),scope='Return still requires all-obstacle validation')
