#!/usr/bin/env python3
"""Strict input-box witness at the first failed command, without changing control.

Use the recorded circular first-step extremum, clip back to the EXACT original
physical/increment box, and require the original mask and original validator.
A one-step witness is not a full-window plan, recovery or physical guarantee.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from diagnose_cbf_single_comparison import diagnose

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'纯仿真代码'))
from mpc_dcbf_cached_solver import CachedMPCProblem,rollout,first_step_mask


def witness(directory):
    diagnosis=diagnose(directory)
    if 'circle_certificate' not in diagnosis or not diagnosis['circle_certificate'].get('applicable'):
        return dict(applicable=False,reason='No circular first-failure input')
    with (directory/'tb3_0_solver_trace.jsonl').open() as stream:
        for line in stream:
            record=json.loads(line)
            if record['cycle_id']==diagnosis['cycle_id']:break
    manager=record['manager'];s=manager['input_snapshot'];cfg=s['config'];previous=np.asarray(s['previous'])
    lower=np.array([s['bounds'][0],-cfg['omega_max']],float)
    upper=np.array([s['bounds'][1],cfg['omega_max']],float)
    if cfg['delta_limit']:
        delta=np.array([cfg['delta_v'],cfg['delta_w']])
        lower=np.maximum(lower,previous-delta);upper=np.minimum(upper,previous+delta)
    if np.any(lower>upper):return dict(applicable=False,reason='Empty strict control box')
    command=np.clip(diagnosis['circle_certificate']['maximizing_control'],lower,upper)
    controls=np.tile(command,(cfg['horizon'],1));state=np.asarray(s['state'])
    plans=np.clip(np.diff(np.asarray(s['goals'])[:,:2],axis=0)/cfg['dt'],-cfg['plan_v_max'],cfg['plan_v_max'])
    candidate=dict(controls=controls,plan_controls=plans,states=rollout(state,controls,cfg['dt']))
    checker=CachedMPCProblem.__new__(CachedMPCProblem)
    checker.config=cfg;checker.dt=cfg['dt'];checker.constraint_mode=cfg['constraint_mode']
    return dict(applicable=True,cycle_id=record['cycle_id'],command=command.tolist(),
        strict_lower=lower.tolist(),strict_upper=upper.tolist(),
        mask_valid=bool(first_step_mask(state,command[None,:],s['obstacles'],s['bounds'],previous,cfg)[0][0]),
        one_step_valid=bool(checker.validate(candidate,state,s['obstacles'],s['bounds'],previous,one_step=True)),
        full_window_valid=bool(checker.validate(candidate,state,s['obstacles'],s['bounds'],previous)),
        actual_fallback_checked=manager.get('fallback_checked'),
        actual_fallback_screen_valid=manager.get('fallback_screen_valid'),scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    with a.output.open('x') as f:json.dump(witness(a.directory),f,indent=2,allow_nan=False)
