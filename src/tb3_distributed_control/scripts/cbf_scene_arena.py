"""Fence-aware environment preview transforms, never a controller reference."""
import copy
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'tests'))
from design_cbf_scenario_suite import reference,actor_motion,OFFSETS

ARENAS={
    'simulation':dict(inner_min=[-4.085,-4.015],inner_max=[4.115,4.185],wall_model='Untitled',source='consensus_empty.world'),
    'real':dict(inner_min=[-1.325,-.575],inner_max=[4.225,4.375],wall_model='boundary_walls',source='consensus_empty_real_experiment.world')}


def preview_reference(case,t):
    if case.get('reference_mode')=='exact_baseline':
        from cbf_baseline_scene import baseline_reference
        return baseline_reference(case['kind'],np.asarray(t)-.1 if case.get('scene_profile')=='one_shot' else t)
    transform=case.get('preview_transform',{});scale=transform.get('scale',1.);shift=np.array(transform.get('translation',[0.,0.]))
    p,v=reference(case['kind'],np.asarray(t)/scale)
    return scale*p+shift,v


def transformed(case,scale,shift):
    out=copy.deepcopy(case);out['duration']=case['duration']*scale
    out['preview_transform']=dict(scale=float(scale),translation=np.asarray(shift).tolist(),speeds_and_actor_radius_scaled=False,
        limitation='New boundary-preview geometry; original CPA roles/control qualifications are not inherited')
    out['source_reference_geometry']=out.pop('reference_geometry',{})
    for old,a in zip(case['actors'],out['actors']):
        event=old['event']*scale;q=reference(case['kind'],old['event'])[0]*scale+OFFSETS[old['target_slot']]+shift
        direction=np.array(old['direction']);a.update(event=event,back=old['back']*scale,forward=old['forward']*scale)
        a['start']=event-a['back']/a['speed']-.5*a['ramp_seconds'];a['end']=event+a['forward']/a['speed']+.5*a['ramp_seconds']
        a['initial']=(q-a['back']*direction).tolist();a['final']=(q+a['forward']*direction).tolist()
        a['source_design_diagnostics']={k:a.pop(k) for k in ('roles','closest_times','closest_distances','threat_window','parking_before','parking_after') if k in a}
    return out


def occupied(case):
    t=np.linspace(0,case['duration'],1001);p,_=preview_reference(case,t)
    robots=p[None]+OFFSETS[:,None];cloud=[robots.reshape(-1,2)-.13,robots.reshape(-1,2)+.13]
    paths=[]
    for a in case['actors']:
        points,_=actor_motion(a,t);paths.append(points);cloud.extend((points-a['radius'],points+a['radius']))
    all_points=np.concatenate(cloud)
    minimum_pair=min((np.linalg.norm(a-b,axis=1).min()-.24 for i,a in enumerate(paths) for b in paths[i+1:]),default=float('inf'))
    return all_points.min(axis=0),all_points.max(axis=0),float(minimum_pair)


def prepare_case(case,arena='simulation',margin=.35):
    if arena=='none':return copy.deepcopy(case)
    if arena not in ARENAS:raise ValueError('Unknown arena')
    bounds=ARENAS[arena];lo=np.array(bounds['inner_min']);hi=np.array(bounds['inner_max']);center=(lo+hi)/2
    # Preserve exact original eight coordinates when they already fit.
    original=transformed(case,1.,np.zeros(2));a,b,_=occupied(original)
    if np.all(a>=lo+margin) and np.all(b<=hi-margin):result=original
    else:
        result=None
        for scale in np.arange(1.,.19,-.01):
            scale=round(float(scale),2);candidate=transformed(case,scale,np.zeros(2));a,b,_=occupied(candidate)
            if np.all(b-a<=hi-lo-2*margin):
                result=transformed(case,scale,center-(a+b)/2);break
        if result is None:raise ValueError('No layout fits requested fence')
    a,b,pair=occupied(result)
    if np.any(a<lo+margin-1e-9) or np.any(b>hi-margin+1e-9) or pair<=0:raise ValueError('Boundary/actor overlap screening failed')
    for actor in result['actors']:
        if min(actor['back'],actor['forward'])<.5*actor['speed']*actor['ramp_seconds']:raise ValueError('Transit too short for fixed acceleration ramps')
    result['arena']=dict(name=arena,**bounds,margin=margin,occupied_min=a.tolist(),occupied_max=b.tolist(),actor_pair_proxy_min=pair,
        scope='Nominal footprints and actor-route boundary screen only; no formation/avoidance experiment')
    return result
