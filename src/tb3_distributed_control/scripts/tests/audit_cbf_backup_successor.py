#!/usr/bin/env python3
"""Independently replay logged backup witnesses with the original two-step validator."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'纯仿真代码'))
from mpc_dcbf_cached_solver import make_validation_problem,rollout


def audit(directory,robot='tb3_0'):
    checked=0;errors=[]
    with (directory/(robot+'_solver_trace.jsonl')).open() as f:
        for line in f:
            e=json.loads(line);m=e['manager'];s=m['input_snapshot']
            if not s['config'].get('successor_backup_guard'):errors.append([e['cycle_id'],'guard not enabled']);continue
            if e['status']!='validated_one_step':continue
            guard=m.get('successor_guard',{});w=guard.get('witness')
            if not guard.get('applied') or not w:errors.append([e['cycle_id'],'missing witness']);continue
            state=np.array(s['state']);u=np.array([e['command'],w['control']]);states=rollout(state,u,s['config']['dt'])
            candidate=dict(controls=u,states=states,plan_controls=np.zeros((2,2)))
            cfg=dict(s['config'],successor_backup_guard=False);checker=make_validation_problem(cfg)
            if not checker.validate(candidate,state,s['obstacles'],s['bounds'],np.array(s['previous'])) or np.max(np.abs(states[2]-w['state']))>2e-6:
                errors.append([e['cycle_id'],'original two-step replay failed'])
            checked+=1
    return dict(passed=not errors,checked_backup_witnesses=checked,errors=errors,scope=__doc__,
        limits='Witness is not a published second command or a recursive/physical safety guarantee; fault zero commands are not certified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x') as f:json.dump(audit(a.directory),f,indent=2,allow_nan=False)
