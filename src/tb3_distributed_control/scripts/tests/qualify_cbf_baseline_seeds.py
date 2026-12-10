#!/usr/bin/env python3
"""Fixed-input, no-wall-deadline baseline qualification before new Gazebo runs.

Seven selected times, three bounded initial guesses, the recorded N10/N25
model/weights/constraints. No simulated truth, no closed-loop or real-time claim.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

PACKAGE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PACKAGE/'scripts'),str(PACKAGE/'纯仿真代码')]
from mpc_dcbf_cached_solver import CachedMPCProblem
from diagnose_cbf_single_comparison import circular_first_step_maximum

TIMES=(5.,7.,8.5,9.5,10.,10.3,10.6)


def bounded_seed(snapshot,side):
    cfg=snapshot['config'];previous=np.array(snapshot['previous'],float);rows=[]
    for j in range(cfg['horizon']):
        target=previous.copy() if side==0 else np.array([.12,side*.8 if j<5 else 0.])
        target[0]=np.clip(target[0],*snapshot['bounds'])
        target[1]=np.clip(target[1],-cfg['omega_max'],cfg['omega_max'])
        if cfg['delta_limit']:
            target=np.clip(target,previous-[cfg['delta_v'],cfg['delta_w']],
                           previous+[cfg['delta_v'],cfg['delta_w']])
        rows.append(target);previous=target.copy()
    return np.asarray(rows)


def run(directory,output):
    output.mkdir(parents=True,exist_ok=False)
    trace=directory/'tb3_0_solver_trace.jsonl'
    with trace.open() as stream:
        records=[json.loads(line) for line in stream]
    records=[r for r in records if r.get('manager',{}).get('input_snapshot')]
    result=dict(scope=__doc__,times=list(TIMES),source_trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                source_files={str(p.relative_to(PACKAGE)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [Path(__file__).resolve(),PACKAGE/'纯仿真代码/mpc_dcbf_cached_solver.py']},frames=[])
    problem=None
    for target in TIMES:
        record=min(records,key=lambda r:abs(r['trajectory_time']-target))
        snapshot=copy.deepcopy(record['manager']['input_snapshot']);cfg=snapshot['config']
        if cfg['horizon'] not in (10,25) or not cfg['suppress_guidance']:
            raise ValueError('Expected recorded suppressed-guidance N10/N25 baseline')
        # Omit the wall deadline only for this offline diagnostic. All physical
        # limits, increments, geometry, costs, max_iter and numerical checks stay.
        cfg['realtime']=False
        if problem is None:problem=CachedMPCProblem(cfg,len(snapshot['obstacles']),cfg['delta_limit'])
        goals=np.asarray(snapshot['goals']);q=np.clip(np.diff(goals[:,:2],axis=0)/cfg['dt'],
                                                   -cfg['plan_v_max'],cfg['plan_v_max'])
        frame=dict(target_time=target,source_time=record['trajectory_time'],cycle_id=record['cycle_id'],
                   snapshot=snapshot,first_step_certificate=circular_first_step_maximum(snapshot),attempts=[])
        for name,side in [('previous',0),('left',1),('right',-1)]:
            begin=time.perf_counter();candidate=None
            try:
                candidate=problem.solve(np.asarray(snapshot['state']),goals,snapshot['obstacles'],
                    snapshot['bounds'],np.asarray(snapshot['previous']),bounded_seed(snapshot,side),q)
                entry=dict(seed=name,valid=True,cost=candidate['cost'],controls=candidate['controls'].tolist(),
                           states=candidate['states'].tolist(),first_control=candidate['controls'][0].tolist(),
                           peak_lateral=float(np.max(np.abs(candidate['states'][:,1]-goals[:,1]))))
            except RuntimeError:
                entry=dict(seed=name,valid=False)
            entry.update(attempt=copy.deepcopy(problem.last_attempt),wall_ms=1000*(time.perf_counter()-begin))
            frame['attempts'].append(entry)
        valid=[a for a in frame['attempts'] if a['valid']]
        frame['best_seed']=min(valid,key=lambda a:a['cost'])['seed'] if valid else None
        result['frames'].append(frame)
        print('time',frame['source_time'],'valid',len(valid),'best',frame['best_seed'],flush=True)
        (output/'seed_qualification.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.directory.resolve(),a.output.resolve())
