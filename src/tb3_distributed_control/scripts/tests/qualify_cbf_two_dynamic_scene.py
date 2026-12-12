#!/usr/bin/env python3
"""Controller-independent geometric/input witness, fixed before Gazebo trials.

The prescribed path and actor future positions are OFFLINE diagnostics only.
They are never supplied to control. Fixed 0.30m circular model radius checks a
declared illustrative DCBF envelope; it is not the actual sensor/KF uncertainty
process or a proof for its changing envelopes.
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
from evaluate_cbf_multi_actor_motion import evaluate_multi_motion
from mpc_dcbf_cached_solver import rollout


def qualify():
    scene=PACKAGE/'config/cbf_two_dynamic_actor_scenarios.yaml'
    rule=PACKAGE/'config/cbf_two_dynamic_actor_protocol.yaml'
    specs=yaml.safe_load(scene.read_text())['active_double_crossing_v1'];protocol=yaml.safe_load(rule.read_text())
    dt=.1;t=np.arange(401)*dt
    def smooth(s):
        s=np.clip(s,0,1);return 10*s**3-15*s**4+6*s**5
    y=.52*(smooth((t-2.5)/6.)-smooth((t-18.)/6.))
    vx=[];last=0.
    for now in t[:-1]:
        desired=.12 if now<10 else .20 if now<16 else .12 if now<25 else .09
        last+=np.clip(desired-last,-.06,.06);vx.append(last)
    x=.4+np.r_[0.,dt*np.cumsum(vx)];points=np.column_stack((x,y))
    difference=np.diff(points,axis=0)
    angles=np.r_[0.,np.unwrap(np.arctan2(difference[:,1],difference[:,0]))]
    controls=np.column_stack((np.linalg.norm(difference,axis=1)/dt,np.diff(angles)/dt))
    states=rollout(np.r_[points[0],0.],controls,dt)
    np.testing.assert_allclose(states[:,:2],points,atol=1e-11)
    increments=np.diff(np.vstack((np.zeros(2),controls)),axis=0)
    bounds=bool(np.max(np.abs(controls[:,0]))<=.22 and np.max(np.abs(controls[:,1]))<=2.84
                and np.all(np.abs(increments)<=np.array([.06,.5])+1e-12))
    nominal=np.asarray(protocol['reference_start'])+t[:,None]*np.asarray(protocol['reference_velocity'])
    actors={s['name']:dict(radius=s['radius'],positions=np.asarray(s['start'])+t[:,None]*np.asarray(s['velocity'])) for s in specs}
    motion=evaluate_multi_motion(t,points,actors,protocol)
    per_actor={}
    for s in specs:
        actual=actors[s['name']]['positions']
        nominal_clearance=np.linalg.norm(nominal-actual,axis=1)-.13-s['radius']
        h=np.linalg.norm(points-actual,axis=1)-.30-.12
        per_actor[s['name']]=dict(specification=s,nominal_min_proxy_clearance=float(nominal_clearance.min()),
            initial_detection_distance=float(np.linalg.norm(points[0]-actual[0])),
            fixed_circle_model_h_min=float(h.min()),fixed_circle_dcbf_residual_min=float(np.min(h[1:]-.7*h[:-1])))
    names=list(actors);pair=np.linalg.norm(actors[names[0]]['positions']-actors[names[1]]['positions'],axis=1)-sum(s['radius'] for s in specs)
    qualified=bool(bounds and motion['passed'] and pair.min()>0 and all(
        r['nominal_min_proxy_clearance']<0 and r['initial_detection_distance']<=3.5 and r['fixed_circle_dcbf_residual_min']>=-2e-6 for r in per_actor.values()))
    return dict(qualified=qualified,input_bounds_and_increments=bounds,witness_motion=motion,
        max_v=float(controls[:,0].max()),max_abs_omega=float(np.abs(controls[:,1]).max()),
        max_delta=np.max(np.abs(increments),axis=0).tolist(),actor_pair_proxy_clearance_min=float(pair.min()),
        per_actor=per_actor,times=t.tolist(),witness_positions=points.tolist(),witness_controls=controls.tolist(),
        nominal_positions=nominal.tolist(),protocol=protocol,
        source_sha256={str(p.relative_to(PACKAGE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [scene,rule,Path(__file__).resolve()]},scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    result=qualify();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ['qualified','input_bounds_and_increments','max_v','max_abs_omega','max_delta','actor_pair_proxy_clearance_min','per_actor']},indent=2))
    if not result['qualified']:raise SystemExit(1)
