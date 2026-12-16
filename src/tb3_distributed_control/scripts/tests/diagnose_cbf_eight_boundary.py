#!/usr/bin/env python3
"""Finite first-fault replay on exact recorded model; no safety guarantee."""
import argparse,json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from mpc_dcbf_cached_solver import obstacle_batch,first_step_values,first_step_mask


def diagnose(path):
    previous=[];fault=None
    with (path/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['status']=='solver_failed_stop':fault=r;break
            previous=(previous+[r])[-2:]
    if fault is None:return dict(applicable=False,reason='No first solver_failed_stop for robot 0')
    s=fault['manager']['input_snapshot'];c=s['config'];state=np.array(s['state']);prior=np.array(s['previous']);obs=s['obstacles'];bounds=s['bounds']
    lower=np.maximum([bounds[0],-c['omega_max']],prior-[c['delta_v'],c['delta_w']]);upper=np.minimum([bounds[1],c['omega_max']],prior+[c['delta_v'],c['delta_w']])
    v,w=np.meshgrid(np.linspace(lower[0],upper[0],101),np.linspace(lower[1],upper[1],101));commands=np.c_[v.ravel(),w.ravel()]
    b=obstacle_batch(obs,2,c['gamma']);h0,h1,_,_=first_step_values(state,commands,b,c['margin'],c['dt']);residual=h1-(1-b.gamma[:,None])*h0[:,None]
    valid,_,_=first_step_mask(state,commands,obs,bounds,prior,c)
    best=int(np.argmax(residual.min(axis=0)));limiting=int(np.argmin(residual[:,best]));name=obs[limiting]['name']
    history=[]
    for r in previous+[fault]:
        o=next((o for o in r['manager']['input_snapshot']['obstacles'] if o['name']==name),None)
        history.append(dict(cycle=r['cycle_id'],time=r['trajectory_time'],status=r['status'],limiting_track_present=o is not None,limiting_center=o['center'] if o else None,external_tracks=[dict(name=a['name'],center=a['center']) for a in r['manager']['input_snapshot']['obstacles'] if not a.get('peer') and a['name']!='inactive']))
    return dict(applicable=True,cycle=fault['cycle_id'],time=fault['trajectory_time'],state=state.tolist(),previous=prior.tolist(),control_lower=lower.tolist(),control_upper=upper.tolist(),grid_size=len(commands),valid_points=int(valid.sum()),best_minimum_dcbf_residual=float(residual[:,best].min()),best_command=commands[best].tolist(),limiting_obstacle=obs[limiting],limiting_initial_h=float(h0[limiting]),history=history,limits='Finite 101x101 sampled input rectangle including edges, not a proof of continuous/global infeasibility or physical safety. Zero stop commands are not certified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    report=diagnose(args.directory);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('applicable','cycle','time','grid_size','valid_points','best_minimum_dcbf_residual','limiting_initial_h')},indent=2))
