#!/usr/bin/env python3
"""Offline scene-design audit/figures only; never publishes or changes control.

References preserve the prior line/eight/double-semicircle S geometries.
Actor movements use physical m/s with one-second acceleration/braking ramps,
fixed timing independent of robot reactions, and stationary parking otherwise.
Nominal geometry checks are not a bounded-controller/KF/physical-safety proof.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[4]
MANIFEST=REPO/'docs/scenario_design/scene_suite_proposal_v1.json'
OFFSETS=np.array([[.4*np.cos(2*np.pi*i/5),.4*np.sin(2*np.pi*i/5)] for i in range(5)])


def reference(kind,t):
    t=np.asarray(t,float)
    if kind=='line':
        return np.stack((.12*t,np.zeros_like(t)),axis=-1),np.stack((np.full_like(t,.12),np.zeros_like(t)),axis=-1)
    if kind=='eight':
        a=2.5;w=.12/(a*np.sqrt(5));phase=w*t
        return np.stack((a*np.sin(2*phase),a*np.sin(phase)),axis=-1),np.stack((2*a*w*np.cos(2*phase),a*w*np.cos(phase)),axis=-1)
    if kind!='s':raise ValueError('Unknown reference kind')
    radius=.75;scale=1.5;duration=np.pi*radius/.15;old_t=t/scale
    second=old_t>duration;local=np.where(second,old_t-duration,old_t);phase=local/duration
    term=.03*duration*(np.cos(2*np.pi*phase)-1)/(2*np.pi)
    distance=np.where(second,.15*local-term,.15*local+term)
    angle=np.where(second,np.pi+distance/radius,np.pi-distance/radius)
    x=np.where(second,3*radius,radius)+radius*np.cos(angle);y=radius*np.sin(angle)
    speed=np.where(second,.15+.03*np.sin(2*np.pi*phase),.15-.03*np.sin(2*np.pi*phase))/scale
    velocity=np.stack((np.where(second,-1,1)*speed*np.sin(angle),np.where(second,1,-1)*speed*np.cos(angle)),axis=-1)
    return np.stack((x,y),axis=-1),velocity


def actor_motion(actor,t):
    t=np.asarray(t,float);ramp=actor['ramp_seconds'];speed=actor['speed'];length=actor['back']+actor['forward']
    duration=length/speed+ramp;z=t-actor['start']
    distance=np.where(z<=0,0,np.where(z<ramp,.5*speed*z*z/ramp,
        np.where(z<=duration-ramp,speed*(z-.5*ramp),np.where(z<duration,length-.5*speed*(duration-z)**2/ramp,length))))
    position=np.asarray(actor['initial'])+distance[...,None]*np.asarray(actor['direction'])
    magnitude=np.where((z<=0)|(z>=duration),0,np.where(z<ramp,speed*z/ramp,np.where(z>duration-ramp,speed*(duration-z)/ramp,speed)))
    return position,magnitude[...,None]*np.asarray(actor['direction'])


def swept_center_min(delta):
    change=np.diff(delta,axis=0);fraction=np.clip(-np.sum(delta[:-1]*change,axis=1)/np.maximum(np.sum(change**2,axis=1),1e-15),0,1)
    return float(np.linalg.norm(delta[:-1]+fraction[:,None]*change,axis=1).min())


def intervals(t,mask):
    indices=np.flatnonzero(mask)
    if not len(indices):return []
    groups=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
    return [[float(t[g[0]]),float(t[g[-1]])] for g in groups]


def audit_case(case):
    duration=case['duration'];t=np.linspace(0,duration,int(np.ceil(duration/.05))+1);p,v=reference(case['kind'],t)
    robots=p[None]+OFFSETS[:,None];paths={};actors={};all_bounds=[robots.reshape(-1,2)-.13,robots.reshape(-1,2)+.13];maximum_gap=float(np.diff(t).max())
    for a in case['actors']:
        if not a['found']:raise ValueError('Rejected proposal cannot pass the audit')
        position,velocity=actor_motion(a,t);paths[a['name']]=position;distance=np.linalg.norm(robots-position[None],axis=-1)
        sampled=distance.min(axis=1);swept=np.array([swept_center_min(robot-position) for robot in robots]);roles=(swept<.25).tolist()
        if roles!=a['roles']:raise ValueError('Dense/swept nominal role mismatch')
        before=t<a['start'];after=t>a['end'];park_before=float(distance[:,before].min()) if before.any() else None;park_after=float(distance[:,after].min()) if after.any() else None
        endpoint,_=actor_motion(a,np.array([a['start'],a['end']]))
        checks=dict(physical_speed_bounded=bool(np.linalg.norm(velocity,axis=1).max()<=a['speed']+1e-12),
            exact_parking_endpoints=bool(np.allclose(endpoint,np.array([a['initial'],a['final']]),atol=1e-10)),
            before_parking_clear=park_before is not None and park_before>=.70,after_parking_clear=park_after is not None and park_after>=.70,
            nominal_target_threatened=bool(roles[a['target_slot']]),no_initial_pose_overlap=bool(distance[:,0].min()>.25))
        actors[a['name']]=dict(checks=checks,sampled_nominal_cpa=sampled.tolist(),linear_swept_nominal_cpa=swept.tolist(),
            nominal_roles=roles,nominal_cpa_times=t[distance.argmin(axis=1)].tolist(),nominal_threat_intervals=intervals(t,(distance<.25).any(axis=0)),
            parked_before_center_distance=park_before,parked_after_center_distance=park_after,
            acceleration_magnitude_limit=a['speed']/a['ramp_seconds'],stable_motion_before_event=a['event']-a['start']-a['ramp_seconds'])
        all_bounds.extend((position-a['radius'],position+a['radius']))
    pairs={};names=list(paths)
    for i,name in enumerate(names):
        for other in names[i+1:]:
            delta=paths[name]-paths[other];sample=float(np.linalg.norm(delta,axis=1).min()-.24);swept=swept_center_min(delta)-.24
            # Between samples relative distance changes by at most sum(speed)*dt/2.
            speeds=[a['speed'] for a in case['actors'] if a['name'] in (name,other)]
            bound=sample-sum(speeds)*maximum_gap/2
            pairs[name+' / '+other]=dict(sampled_proxy_clearance=sample,linear_swept_proxy_clearance=swept,lipschitz_clearance_lower_bound=bound)
    cloud=np.concatenate(all_bounds);lo=cloud.min(axis=0);hi=cloud.max(axis=0)
    conflict_times=[i[1] for a in actors.values() for i in a['nominal_threat_intervals']];last=max(conflict_times)
    speed=np.linalg.norm(v,axis=1);head=np.unwrap(np.arctan2(v[:,1],v[:,0]));omega=np.gradient(head,t)
    geometry_ok=all(all(a['checks'].values()) for a in actors.values()) and all(a['lipschitz_clearance_lower_bound']>0 for a in pairs.values())
    return dict(kind=case['kind'],duration=duration,nominal_geometry_screen_passed=bool(geometry_ok),nominal_speed_min=float(speed.min()),nominal_speed_max=float(speed.max()),
        nominal_omega_max=float(abs(omega).max()),old_absolute_075_rule_would_reject_nominal=bool(speed.min()<.075),
        nominal_peer_proxy_clearance=float(.8*np.sin(np.pi/5)-.26),actors=actors,actor_pairs=pairs,
        last_nominal_conflict=last,nominal_recovery_tail=duration-last,nominal_and_actor_occupied_bbox=dict(minimum=lo.tolist(),maximum=hi.tolist(),size=(hi-lo).tolist()),
        classification='nominal_geometry_only_not_controller_qualified'),t,p,robots,paths


def generate(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    manifest=json.loads(MANIFEST.read_text());output.mkdir(parents=True,exist_ok=True)
    if (output/'design_audit.json').exists():raise FileExistsError('Choose a new design output directory')
    reports=[];fig,axes=plt.subplots(3,2,figsize=(15,13),constrained_layout=True)
    for row,case in enumerate(manifest['primary_cases']):
        report,t,p,robots,paths=audit_case(case);reports.append(report);ax=axes[row,0]
        for i in range(5):ax.plot(robots[i,:,0],robots[i,:,1],color='.75',lw=.6);ax.scatter(*robots[i,0],s=15,color='C'+str(i))
        ax.plot(p[:,0],p[:,1],color='black',lw=1.4,label='Leader nominal');ax.plot(np.r_[robots[:,0,0],robots[0,0,0]],np.r_[robots[:,0,1],robots[0,0,1]],'--',color='.4',lw=.8)
        timeline=axes[row,1]
        for index,a in enumerate(case['actors']):
            path=paths[a['name']];color='C'+str(index+1);ax.plot(path[:,0],path[:,1],color=color,lw=1.4,label=f"O{index+1}: {a['speed']:.2f} m/s")
            ax.add_patch(Circle(a['initial'],a['radius'],color=color,fill=False));ax.scatter(*a['final'],marker='s',s=20,color=color)
            anchor,_=actor_motion(a,np.array([a['event']]));ax.scatter(*anchor[0],marker='x',s=45,color=color);ax.text(*anchor[0],f" O{index+1}@{a['event']:.1f}s",fontsize=8)
            timeline.barh(index,a['end']-a['start'],left=a['start'],height=.45,color=color,alpha=.35)
            timeline.axvline(a['event'],color=color,ls=':',lw=.8)
            for lo,hi in report['actors'][a['name']]['nominal_threat_intervals']:timeline.barh(index,hi-lo,left=lo,height=.2,color='crimson')
        ax.set_aspect('equal',adjustable='datalim');ax.set(xlabel='x (m)',ylabel='y (m)',title=f"{case['kind']} — proposed nominal layout");ax.grid(alpha=.2);ax.legend(fontsize=7)
        timeline.axvspan(report['last_nominal_conflict'],case['duration'],color='green',alpha=.08,label='Nominal conflict-free tail')
        timeline.set(xlabel='Time (s)',yticks=range(len(case['actors'])),yticklabels=['O'+str(i+1) for i in range(len(case['actors']))],xlim=(0,case['duration']),title='Fixed movement windows; red = nominal threat intervals');timeline.grid(alpha=.2)
    fig.suptitle('SCENE DESIGN ONLY — no controller run, no avoidance performance claim',fontsize=13)
    fig.savefig(output/'three_trajectory_scene_proposal.png',dpi=190);fig.savefig(output/'three_trajectory_scene_proposal.pdf');plt.close(fig)
    result=dict(status='geometry_audited_proposal_not_controller_qualified',manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=reports,
        limits=['No bounded continuous-avoidance witness for the full proposed suite yet','Nominal parking clearance does not guarantee clearance from an actually deviating formation','Field sizes are nominal occupied boxes, not required avoidance-space bounds','Existing line-only controller/evaluator guards remain unchanged'])
    (output/'design_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=generate(a.output)
    print(json.dumps([dict(kind=c['kind'],geometry_screen=c['nominal_geometry_screen_passed'],duration=c['duration'],nominal_speed=[c['nominal_speed_min'],c['nominal_speed_max']],tail=c['nominal_recovery_tail'],nominal_bbox=c['nominal_and_actor_occupied_bbox']['size']) for c in r['cases']],indent=2))
