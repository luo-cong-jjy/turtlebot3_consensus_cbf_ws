"""Measured five-body circular-proxy footprint and unchanged-config audit.

    Positions are independent Gazebo samples, not exact body meshes or a room
    boundary certificate. Actor movement range is reported separately.
"""
from pathlib import Path
import csv,json
import numpy as np


def audit(directory,reference):
    root=Path(directory);reference=Path(reference);meta=json.loads((root/'run_metadata.json').read_text())
    r=json.loads((root/'evaluation.json').read_text());levels=meta['spatial_lateral_extras']
    expected=[.12,.22,.32] if 'wide' in root.name else [.06,.12,.18] if root.name.startswith('V1_') else [.03,.06,.10]
    assert levels==expected
    checked=0
    for i in range(5):
        name=f'tb3_{i}_solver_trace.jsonl';baseline=json.loads(next((reference/name).open()))['manager']['input_snapshot']['config']
        unchanged={k:v for k,v in baseline.items() if k not in ('spatial_lateral_extras','spatial_section_candidates')}
        for event in map(json.loads,(root/name).open()):
            cfg=event['manager']['input_snapshot']['config'];assert cfg['spatial_lateral_extras']==levels
            assert {k:v for k,v in cfg.items() if k not in ('spatial_lateral_extras','spatial_section_candidates')}==unchanged,(root.name,i,event['cycle_id'])
            checked+=1
    proto=meta['active_protocol'];rows=[row for row in csv.DictReader((root/'gazebo_truth.csv').open()) if 0<=float(row['time'])<=proto['duration']]
    t=np.array([float(row['time']) for row in rows]);xy=np.array([[[float(row[f'tb3_{i}_{axis}']) for axis in ('x','y')] for i in range(5)] for row in rows]);radius=proto['body_radius']
    nominal=np.asarray(proto['reference_start'])[None,None,:]+t[:,None,None]*np.asarray(proto['reference_velocity'])[None,None,:]+np.asarray(proto['robot_offsets'])[None,:,:]
    per=np.max(abs(xy[:,:,1]-nominal[:,:,1]),axis=0)
    lower=xy.min(axis=(0,1))-radius;upper=xy.max(axis=(0,1))+radius
    spec=json.loads((root/'dynamic_scenario.json').read_text())['specifications'][0];a=np.array([[float(row[spec['name']+'_'+axis]) for axis in ('x','y')] for row in rows])
    all_lower=np.minimum(lower,a.min(axis=0)-spec['radius']);all_upper=np.maximum(upper,a.max(axis=0)+spec['radius'])
    return dict(passed=True,configuration_samples_checked=checked,lateral_extras=levels,body_radius_proxy=radius,
        whole_run_robot_box_min=lower.tolist(),whole_run_robot_box_max=upper.tolist(),
        whole_run_robot_box_size=(upper-lower).tolist(),maximum_instantaneous_robot_width=float(np.ptp(xy[:,:,1],axis=1).max()+2*radius),
        per_robot_peak_lateral_error=per.tolist(),maximum_lateral_error=float(per.max()),
        sampled_actor_and_robot_box_size=(all_upper-all_lower).tolist(),sampled_rows=len(rows),
        motion_passed=r['passed'],scope=__doc__)
