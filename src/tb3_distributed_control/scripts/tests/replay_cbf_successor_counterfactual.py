#!/usr/bin/env python3
"""Reproduce the first-fault successor diagnosis on saved single-actor inputs.

Alternatives are isolated offline witnesses, not closed-loop substitutions.
The zero-delay model uses its original 0.1 s step; measured publication times
need not be exactly 0.1 s apart. No pure actuator/causal conclusion is implied.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'纯仿真代码'))
from mpc_dcbf_cached_solver import CachedMPCProblem,MPCSolverManager,rollout
from diagnose_cbf_single_comparison import circular_first_step_maximum


def replay(directory):
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:events=list(map(json.loads,f))
    i=next(i for i,e in enumerate(events) if e['status']=='solver_failed_stop')
    old,new=events[i-1],events[i];a=old['manager']['input_snapshot'];b=new['manager']['input_snapshot']
    with (directory/'tb3_0.csv').open() as f:rows={int(r['cycle_id']):r for r in csv.DictReader(f)}
    predicted=rollout(np.array(a['state']),np.array([old['command']]),b['config']['dt'])[1]
    aligned=copy.deepcopy(a['obstacles'])
    for o in aligned:
        for key in ('prediction_centers','prediction_axes','prediction_angles'):
            if key in o:o[key]=o[key][1:3]
        if 'prediction_centers' in o:o['center']=o['prediction_centers'][0]
        if 'prediction_axes' in o:o.update(a=o['prediction_axes'][0][0],b=o['prediction_axes'][0][1])
    hypotheses={}
    for pose,state in [('measured',b['state']),('model_prediction',predicted.tolist())]:
        for geometry,obstacles in [('current',b['obstacles']),('prior_aligned',aligned)]:
            snapshot=copy.deepcopy(b);snapshot.update(state=state,obstacles=obstacles)
            hypotheses[pose+'__'+geometry]=circular_first_step_maximum(snapshot)
    alternatives=[]
    for e in events[i-2:i]:
        s=e['manager']['input_snapshot'];cfg=dict(s['config'],successor_backup_guard=True)
        checker=CachedMPCProblem.__new__(CachedMPCProblem);checker.config=cfg;checker.dt=cfg['dt'];checker.constraint_mode=cfg['constraint_mode']
        state=np.array(s['state']);u=np.array([e['command']]);previous=np.array(s['previous'])
        candidate=dict(controls=u,states=rollout(state,u,cfg['dt']),plan_controls=np.zeros_like(u))
        rejected=not checker.validate(candidate,state,s['obstacles'],s['bounds'],previous,one_step=True)
        manager=MPCSolverManager.__new__(MPCSolverManager);manager.config=cfg
        result,_,_=manager._screen_backup(checker,state,np.array(s['goals']),s['obstacles'],s['bounds'],previous,
            np.zeros((cfg['horizon'],2)),np.tile(u[0],(cfg['horizon'],1)),(np.zeros((cfg['horizon'],2)),0.),time.perf_counter()+1.)
        assert rejected and result is not None and result.get('successor_witness')
        alternatives.append(dict(cycle=e['cycle_id'],original_command=e['command'],original_rejected=rejected,
            alternative=result['controls'][0].tolist(),successor_witness=result['successor_witness']))
    return dict(source=str(directory.resolve()),input_sha256=hashlib.sha256(json.dumps(b,sort_keys=True).encode()).hexdigest(),
        before_cycle=old['cycle_id'],fault_cycle=new['cycle_id'],before_status=old['status'],
        original_model_step=b['config']['dt'],measured_evaluation_interval=float(rows[new['cycle_id']]['evaluation_ros_time'])-float(rows[old['cycle_id']]['evaluation_ros_time']),
        next_pose_minus_model=(np.array(b['state'])-predicted).tolist(),first_step_hypotheses=hypotheses,
        isolated_offline_alternatives=alternatives,scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x') as f:json.dump(replay(a.directory),f,indent=2,allow_nan=False)
