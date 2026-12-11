#!/usr/bin/env python3
"""Replay two archived omissions through the actual original backup selector.

Only the optional boundary-proposal switch changes. A recovered first command
is not a valid repeated full-window plan or a closed-loop success claim.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'纯仿真代码'))
from mpc_dcbf_cached_solver import CachedMPCProblem,MPCSolverManager


def replay(directory):
    witness=json.loads((directory/'strict_boundary_witness_reproduced.json').read_text())
    trace=directory/'tb3_0_solver_trace.jsonl'
    with trace.open() as stream:
        for line in stream:
            event=json.loads(line)
            if event['cycle_id']==witness['cycle_id']:break
    snapshot=event['manager']['input_snapshot'];results={}
    for enabled in (False,True):
        s=copy.deepcopy(snapshot);cfg=s['config'];cfg['backup_increment_boundaries']=enabled
        state=np.asarray(s['state']);previous=np.asarray(s['previous']);goals=np.asarray(s['goals'])
        delta=goals[1,:2]-state[:2];angle=np.arctan2(delta[1],delta[0])-state[2]
        angle=np.arctan2(np.sin(angle),np.cos(angle))
        guess=np.tile([np.clip(cfg['fallback_kv']*np.linalg.norm(delta)*np.cos(angle),*s['bounds']),
                       np.clip(cfg['fallback_kw']*angle,-cfg['omega_max'],cfg['omega_max'])],(cfg['horizon'],1))
        plan=np.clip(np.diff(goals[:,:2],axis=0)/cfg['dt'],-cfg['plan_v_max'],cfg['plan_v_max'])
        g=s.get('guidance');guidance=(np.zeros((cfg['horizon'],2)),0.) if g is None else (
            np.asarray(g['vectors']),g['level'],np.asarray(g['headings']))
        problem=CachedMPCProblem.__new__(CachedMPCProblem)
        problem.config=cfg;problem.dt=cfg['dt'];problem.constraint_mode=cfg['constraint_mode']
        manager=MPCSolverManager(cfg);start=time.perf_counter()
        candidate,checked,valid=manager._screen_backup(problem,state,goals,s['obstacles'],s['bounds'],previous,
            plan,guess,guidance,time.perf_counter()+1.)
        r=dict(found=candidate is not None,checked=checked,mask_valid=valid,wall_ms=1000*(time.perf_counter()-start))
        if candidate is not None:
            r.update(command=candidate['controls'][0].tolist(),validated_steps=candidate['validated_steps'],
                one_step_valid=bool(problem.validate(candidate,state,s['obstacles'],s['bounds'],previous,one_step=True)),
                full_window_valid=bool(problem.validate(candidate,state,s['obstacles'],s['bounds'],previous)))
        results['enabled' if enabled else 'disabled']=r
    assert not results['disabled']['found'] and results['enabled']['found']
    assert results['enabled']['one_step_valid'] and results['enabled']['validated_steps']==1
    return dict(directory=str(directory),cycle_id=event['cycle_id'],source_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                results=results,scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directories',nargs='+',type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    records=[replay(d) for d in a.directories]
    with a.output.open('x') as stream:json.dump(records,stream,indent=2,allow_nan=False)
    print(json.dumps(records,indent=2))
