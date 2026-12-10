#!/usr/bin/env python3
"""Same-time geometry/pose counterfactuals around a first failed control.

The prior first command's zero-delay unicycle prediction is compared with
the next measured pose. This difference includes timing, execution and model
effects, and is not a pure actuator-error estimate or a causal attribution.
Prior geometry is interpolated only inside its recorded prediction window.
All feasibility statements cover the selected recorded circular first step.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import numpy as np
from diagnose_cbf_single_comparison import circular_first_step_maximum

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'纯仿真代码'))
from mpc_dcbf_cached_solver import rollout


def diagnose(directory):
    with (directory/'tb3_0.csv').open() as f:
        rows={int(r['cycle_id']):r for r in csv.DictReader(f)}
    previous=None
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            current=json.loads(line)
            if current['status']=='solver_failed_stop':break
            previous=current
        else:return dict(applicable=False,reason='No failed control')
    if previous is None:return dict(applicable=False,reason='No prior source')
    if not previous.get('manager',{}).get('input_snapshot') or not current.get('manager',{}).get('input_snapshot'):
        return dict(applicable=False,reason='Missing source snapshot')
    old=previous['manager']['input_snapshot'];new=current['manager']['input_snapshot']
    if not np.allclose(new['previous'],previous['command'],rtol=0,atol=1e-12):
        return dict(applicable=False,reason='Prior published command does not match current input')
    a,b=rows[previous['cycle_id']],rows[current['cycle_id']]
    dt=float(new['config']['dt']);gap=float(b['evaluation_ros_time'])-float(a['evaluation_ros_time'])
    forecast_gap=float(b['ros_time'])-float(a['ros_time'])
    if abs(gap-dt)>1e-8 or abs(forecast_gap-dt)>1e-8:
        return dict(applicable=False,reason='Not an exact adjacent control interval',gap=gap,forecast_gap=forecast_gap)
    shifted=[]
    for obstacle in old['obstacles']:
        target=copy.deepcopy(obstacle)
        for key in ('prediction_centers','prediction_axes','prediction_angles'):
            if key not in obstacle:continue
            values=np.asarray(obstacle[key],float)
            if len(values)<3:return dict(applicable=False,reason='Insufficient prior forecast')
            target[key]=values[1:3].tolist()
        if 'prediction_centers' in target:target['center']=target['prediction_centers'][0]
        if 'prediction_axes' in target:target['a'],target['b']=target['prediction_axes'][0]
        shifted.append(target)
    if [o['name'] for o in shifted]!=[o['name'] for o in new['obstacles']]:
        return dict(applicable=False,reason='Obstacle identities changed')
    predicted=rollout(np.asarray(old['state']),np.asarray([previous['command']]),dt)[1]
    results={}
    for pose,state in [('measured',new['state']),('zero_delay_prediction',predicted)]:
        for geometry,obstacles in [('current',new['obstacles']),('prior_aligned',shifted)]:
            s=copy.deepcopy(new);s['state']=np.asarray(state).tolist();s['obstacles']=obstacles
            results[pose+'__'+geometry]=circular_first_step_maximum(s)
    return dict(applicable=True,current_cycle=current['cycle_id'],previous_cycle=previous['cycle_id'],
                time=float(b['evaluation_time']),measured_state=new['state'],predicted_state=predicted.tolist(),
                next_pose_minus_zero_delay_model=(np.asarray(new['state'])-predicted).tolist(),
                prior_command_wall_ms=previous.get('command_wall_ms'),
                prior_status=previous['status'],prior_validated_steps=previous['manager'].get('accepted_validated_steps'),
                counterfactuals=results,scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    with a.output.open('x') as f:json.dump(diagnose(a.directory),f,indent=2,allow_nan=False)
