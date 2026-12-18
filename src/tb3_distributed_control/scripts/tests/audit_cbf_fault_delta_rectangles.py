#!/usr/bin/env python3
"""Finite failure-input rectangles with/without delta, offline diagnosis only."""
import argparse,csv,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'scripts/tests'),str(P/'纯仿真代码')]
from mpc_dcbf_cached_solver import first_step_mask
from diagnose_cbf_first_step import certify


def audit(directory):
    result={}
    for i in range(5):
        counts=Counter();frames=[]
        with (directory/('tb3_'+str(i)+'.csv')).open() as f:
            metric={int(r['cycle_id']):float(r['evaluation_time']) for r in csv.DictReader(f)}
        for line in (directory/('tb3_'+str(i)+'_solver_trace.jsonl')).open():
            r=json.loads(line)
            if r['status']!='solver_failed_stop' or not 0<=metric[r['cycle_id']]<=180:continue
            s=r['manager']['input_snapshot'];cfg=s['config'];x=np.array(s['state']);prev=np.array(s['previous']);b=s['bounds'];obs=s['obstacles']
            if not cfg['delta_limit']:raise ValueError('This audit requires a recorded delta-enabled source')
            lo=np.maximum([b[0],-cfg['omega_max']],prev-[cfg['delta_v'],cfg['delta_w']]);hi=np.minimum([b[1],cfg['omega_max']],prev+[cfg['delta_v'],cfg['delta_w']])
            v,w=np.meshgrid(np.linspace(lo[0],hi[0],101),np.linspace(lo[1],hi[1],101));local=np.c_[v.ravel(),w.ravel()]
            v,w=np.meshgrid(np.linspace(*b,101),np.linspace(-cfg['omega_max'],cfg['omega_max'],101));whole=np.c_[v.ravel(),w.ravel()]
            a=first_step_mask(x,local,obs,b,prev,cfg)[0]
            z=first_step_mask(x,whole,obs,b,prev,dict(cfg,delta_limit=False))[0]
            label='local_witness' if a.any() else 'only_without_delta_witness' if z.any() else 'no_global_grid_witness'
            counts[label]+=1;certificate=certify(x,obs,b,cfg)
            counts['certified_even_without_delta']+=certificate['certified_model_infeasible']
            frames.append(dict(time=metric[r['cycle_id']],cycle=r['cycle_id'],classification=label,
                local_points=int(a.sum()),without_delta_points=int(z.sum()),certificate=certificate))
        result[str(i)]=dict(counts=counts,frames=frames)
    return dict(robots=result,scope='Frozen failure frames, 101x101 finite grids in each respective rectangle. No grid witness is not continuous infeasibility; certificate is for recorded model only. Not a new closed loop or recommendation to relax deployed constraints.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=audit(args.directory)
    with args.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({i:r['counts'] for i,r in result['robots'].items()},indent=2))
