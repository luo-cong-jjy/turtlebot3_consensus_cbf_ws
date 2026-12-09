#!/usr/bin/env python3
"""Read-only post-run diagnosis of the first failed control in a comparison.

For a circular obstacle, maximize the original first-step DCBF residual over
the entire admissible control rectangle. The position norm is convex in v,
so its maximum occurs at a v endpoint. At each endpoint, the angular extrema
are interval endpoints and alignment/anti-alignment with the relative vector.
This is a one-step, recorded-model certificate, not a physical/global claim.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'纯仿真代码'))
from mpc_dcbf_cached_solver import obstacle_batch, first_step_values


def circular_first_step_maximum(snapshot, obstacle_index=0):
    cfg=snapshot['config'];obstacle=snapshot['obstacles'][obstacle_index]
    state=np.asarray(snapshot['state']);previous=np.asarray(snapshot['previous'])
    batch=obstacle_batch([obstacle],2,cfg['gamma'])
    if not np.array_equal(batch.axes[0,:,0],batch.axes[0,:,1]):
        return dict(applicable=False,reason='Non-circular recorded geometry')
    tol=2e-6;lo,hi=snapshot['bounds'];wmax=cfg['omega_max']
    lower=np.array([lo-tol,-wmax-tol]);upper=np.array([hi+tol,wmax+tol])
    if cfg['delta_limit']:
        delta=np.array([cfg['delta_v'],cfg['delta_w']])+tol
        lower=np.maximum(lower,previous-delta);upper=np.minimum(upper,previous+delta)
    if np.any(lower>upper):return dict(applicable=True,empty_control_rectangle=True)
    dt=cfg['dt'];angles=state[2]+dt*np.array([lower[1],upper[1]])
    relative=state[:2]-batch.centers[0,1]
    phase=np.arctan2(relative[1],relative[0]);candidates=list(angles)
    begin=int(np.floor((angles[0]-phase)/np.pi))-1
    end=int(np.ceil((angles[1]-phase)/np.pi))+1
    candidates.extend(phase+k*np.pi for k in range(begin,end+1)
                      if angles[0]<=phase+k*np.pi<=angles[1])
    controls=np.array([[v,(a-state[2])/dt] for v in (lower[0],upper[0]) for a in candidates])
    h0,h1,_,_=first_step_values(state,controls,batch,cfg['margin'],dt)
    residual=h1[0]-(1-batch.gamma[0])*h0[0]
    index=int(np.argmax(residual));maximum=float(residual[index])
    return dict(applicable=True,initial_h=float(h0[0]),maximum_residual=maximum,
                tolerance=tol,certified_no_admissible_first_step=maximum < -tol,
                maximizing_control=controls[index].tolist(),
                relaxed_control_lower=lower.tolist(),relaxed_control_upper=upper.tolist(),
                candidate_count=len(controls),scope=__doc__)


def diagnose(directory):
    directory=Path(directory)
    with (directory/'tb3_0.csv').open() as stream:
        rows={int(r['cycle_id']):r for r in csv.DictReader(stream)}
    first=None
    with (directory/'tb3_0_solver_trace.jsonl').open() as stream:
        for line in stream:
            record=json.loads(line)
            if record['status'] not in ('ok','feasible_iterate','validated_one_step'):
                first=record;break
    if first is None:return dict(first_failure=None,scope=__doc__)
    manager=first['manager'];snapshot=manager['input_snapshot'];row=rows[first['cycle_id']]
    report=dict(cycle_id=first['cycle_id'],time=float(row['evaluation_time']),
                status=first['status'],previous=snapshot['previous'],state=snapshot['state'],
                attempts=manager.get('attempt_trace'),fallback_screen_valid=manager.get('fallback_screen_valid'),
                circle_certificate=circular_first_step_maximum(snapshot),
                input_sha256=None,scope=__doc__)
    # This counterfactual changes only the diagnostic rectangle, never control.
    from copy import deepcopy
    without=deepcopy(snapshot);without['config']['delta_limit']=False
    report['diagnostic_without_increment_bound']=circular_first_step_maximum(without)
    import hashlib
    report['input_sha256']=hashlib.sha256(json.dumps(snapshot,sort_keys=True).encode()).hexdigest()
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    with args.output.open('x') as stream:json.dump(diagnose(args.directory),stream,indent=2,allow_nan=False)
