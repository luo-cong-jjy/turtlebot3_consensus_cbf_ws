#!/usr/bin/env python3
"""Post-run circular first-fault certificates; no controller inputs changed.

For each active recorded obstacle, reuse the analytic maximum over the relaxed
physical/increment rectangle. One negative maximum proves that the recorded
first step has no admissible command in that model, not physical inevitability.
Removing increment limits is diagnostic only; positive individual maxima do
not establish joint feasibility, a full horizon, or a recoverable trajectory.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from diagnose_cbf_single_comparison import circular_first_step_maximum


def diagnose(directory):
    first=None
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if row['status']=='solver_failed_stop':
                first=row
                break
    if first is None:return dict(applicable=False,reason='No failed control')
    s=first['manager']['input_snapshot'];m=first['manager'];specs=json.loads((directory/'dynamic_scenario.json').read_text())['specifications']
    with (directory/'gazebo_truth.csv').open() as f:
        truth=min(csv.DictReader(f),key=lambda row:abs(float(row['time'])-first['trajectory_time']))
    reports=[]
    for i,o in enumerate(s['obstacles']):
        if o['name']=='inactive':continue
        original=circular_first_step_maximum(s,i)
        relaxed=copy.deepcopy(s);relaxed['config']['delta_limit']=False
        distances={actor['name']:sum((float(truth[actor['name']+'_'+axis])-o['center'][j])**2 for j,axis in enumerate(('x','y')))**.5 for actor in specs}
        reports.append(dict(obstacle=o['name'],center=o['center'],with_original_bounds=original,
            diagnostic_without_increment=circular_first_step_maximum(relaxed,i),
            nearest_truth_actor=min(distances,key=distances.get),truth_distances=distances))
    record=m.get('local_worker',{}).get('record',{})
    return dict(applicable=True,cycle_id=first['cycle_id'],trajectory_time=first['trajectory_time'],
        input_sha256=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest(),
        worker_status=record.get('status'),worker_attempts=record.get('attempt_trace'),
        fallback_checked=m.get('fallback_checked'),fallback_screen_valid=m.get('fallback_screen_valid'),
        recorded_first_step_infeasible=any(r['with_original_bounds'].get('certified_no_admissible_first_step',False) for r in reports),
        obstacles=reports,scope=__doc__,truth_use='Post-run nearest-center diagnostic only; not a sensor association guarantee or control input')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with args.output.open('x') as f:json.dump(diagnose(args.directory),f,indent=2,allow_nan=False)
