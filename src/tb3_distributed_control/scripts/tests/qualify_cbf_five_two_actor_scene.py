#!/usr/bin/env python3
"""Offline formation/input witness before any five-robot/two-actor trial.

Rigid translation below the two actors is a conservative existence witness,
not a reference supplied to the distributed controller and not a minimum-width
solution. Fixed 0.30m external circles +0.12m margin illustrate a DCBF model,
not the actual changing scan/KF envelopes or physical/recursive safety.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import yaml
PACKAGE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PACKAGE/'scripts'),str(PACKAGE/'纯仿真代码')]
from evaluate_cbf_five_multi_actor import evaluate_five_multi,validate_scene,SCENARIO
from mpc_dcbf_cached_solver import rollout


def qualify():
    scene=PACKAGE/'config/cbf_five_two_actor_scenarios.yaml';rule=PACKAGE/'config/cbf_five_two_actor_protocol.yaml'
    specs=yaml.safe_load(scene.read_text())[SCENARIO];protocol=yaml.safe_load(rule.read_text());nominal_roles=validate_scene(protocol,specs,SCENARIO)
    dt=.1;t=np.arange(401)*dt
    def smooth(s):
        s=np.clip(s,0,1);return 10*s**3-15*s**4+6*s**5
    y=-1.35*(smooth(t/13)-smooth((t-25)/13));vx=[];last=0.
    for now in t[:-1]:
        desired=.08 if now<13 else .22 if now<23 else .10
        last+=np.clip(desired-last,-.059,.059);vx.append(last)
    x=np.r_[0.,dt*np.cumsum(vx)];center=np.column_stack((x,y));dif=np.diff(center,axis=0)
    angles=np.r_[0.,np.unwrap(np.arctan2(dif[:,1],dif[:,0]))]
    controls=np.c_[np.linalg.norm(dif,axis=1)/dt,np.diff(angles)/dt]
    states=rollout(np.r_[center[0],0.],controls,dt);np.testing.assert_allclose(states[:,:2],center,atol=1e-11)
    offsets=np.array(protocol['robot_offsets']);positions=center[None]+offsets[:,None]
    actors={s['name']:dict(radius=s['radius'],positions=np.asarray(s['start'])+t[:,None]*s['velocity']) for s in specs}
    motion=evaluate_five_multi(t,positions,actors,protocol)
    increments=np.diff(np.vstack((np.zeros(2),controls)),axis=0)
    bounded=bool(controls[:,0].max()<=.22+1e-12 and np.abs(controls[:,1]).max()<=2.84 and np.all(np.abs(increments)<=np.array([.06,.5])+1e-12))
    h_min=float('inf');residual_min=float('inf');fixed={}
    for i in range(5):
        fixed['tb3_'+str(i)]={}
        for name,actor in actors.items():
            h=np.linalg.norm(positions[i]-actor['positions'],axis=1)-.30-.12;minimum=float(h.min());residual=float((h[1:]-.7*h[:-1]).min())
            fixed['tb3_'+str(i)][name]=dict(minimum_h=minimum,minimum_dcbf_residual=residual)
            h_min=min(h_min,minimum);residual_min=min(residual_min,residual)
    names=list(actors);pair=np.linalg.norm(actors[names[0]]['positions']-actors[names[1]]['positions'],axis=1)-sum(s['radius'] for s in specs)
    initial=np.array([[np.linalg.norm(p[0]-a['positions'][0]) for a in actors.values()] for p in positions])
    return dict(qualified=bool(bounded and motion['passed'] and h_min>=0 and residual_min>=-2e-6 and pair.min()>0 and initial.max()<=3.5),
        protocol=protocol,nominal_roles=nominal_roles,input_bounds_and_increments=bounded,max_speed=float(controls[:,0].max()),
        max_abs_omega=float(abs(controls[:,1]).max()),max_delta=abs(increments).max(axis=0).tolist(),
        fixed_model=fixed,actor_pair_proxy_clearance_min=float(pair.min()),maximum_initial_center_distance=float(initial.max()),
        witness_motion=motion,times=t.tolist(),witness_positions=positions.tolist(),witness_controls=controls.tolist(),
        witness_occupied_width=float(np.ptp(positions[:,:,1])+2*protocol['body_radius']),
        source_sha256={str(p.relative_to(PACKAGE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (scene,rule,Path(__file__).resolve())},
        scope=__doc__,limits='Initial center range is not a ray-visibility guarantee; this conservative witness is not the minimum required field width or an actual controller/KF guarantee')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=qualify()
    with a.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps({k:r[k] for k in ('qualified','max_speed','max_abs_omega','max_delta','witness_occupied_width','nominal_roles')},indent=2))
    if not r['qualified']:raise SystemExit(1)
