#!/usr/bin/env python3
"""Offline first-fault/backup analysis of user-run five-robot static diagnostic."""
import argparse,json,csv,sys,time,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from mpc_dcbf_cached_solver import (obstacle_batch,first_step_values,first_step_mask,
    backup_control_choices,successor_control_witness,rollout,make_validation_problem,MPCSolverManager)
from audit_cbf_solver_inputs import audit as audit_commands
from audit_cbf_local_worker import audit as audit_workers


def first_fault(path,robot):
    before=[];fault=None
    with (path/(robot+'_solver_trace.jsonl')).open() as f:
        for line in f:
            r=json.loads(line)
            if r['status']=='solver_failed_stop':fault=r;break
            before=(before+[r])[-2:]
    if fault is None:return dict(fault=False)
    s=fault['manager']['input_snapshot'];c=s['config'];x=np.array(s['state']);previous=np.array(s['previous']);obs=s['obstacles'];bounds=s['bounds']
    lower=np.maximum([bounds[0],-c['omega_max']],previous-[c['delta_v'],c['delta_w']]);upper=np.minimum([bounds[1],c['omega_max']],previous+[c['delta_v'],c['delta_w']])
    v,w=np.meshgrid(np.linspace(lower[0],upper[0],101),np.linspace(lower[1],upper[1],101));u=np.c_[v.ravel(),w.ravel()]
    batch=obstacle_batch(obs,2,c['gamma']);h0,h1,_,_=first_step_values(x,u,batch,c['margin'],c['dt']);residual=h1-(1-batch.gamma[:,None])*h0[:,None]
    valid,_,_=first_step_mask(x,u,obs,bounds,previous,c);best=int(np.argmax(residual.min(0)));j=int(np.argmin(residual[:,best]))
    predecessors=[]
    for r in before:
        old=r['manager']['input_snapshot'];cfg=dict(old['config'],successor_backup_guard=True)
        state=np.array(old['state']);command=np.array(r['command']);prior=np.array(old['previous']);goals=np.array(old['goals'])
        nxt=rollout(state,command[None],cfg['dt'])[1];witness=successor_control_witness(nxt,command,old['obstacles'],old['bounds'],cfg)
        # Use the existing grid, with its original default and NO extra boundary option.
        choices=backup_control_choices(command,prior,old['bounds'],cfg,include_boundaries=False)
        mask,pos,angles=first_step_mask(state,choices,old['obstacles'],old['bounds'],prior,cfg)
        count=0
        for k in np.flatnonzero(mask):
            count+=successor_control_witness(np.r_[pos[k],angles[k]],choices[k],old['obstacles'],old['bounds'],cfg) is not None
        checker=make_validation_problem(cfg);manager=MPCSolverManager.__new__(MPCSolverManager);manager.config=cfg
        raw=old.get('guidance');guide=(np.array(raw['vectors']),raw['level'],np.array(raw['headings'])) if raw else (np.zeros((cfg['horizon'],2)),0.)
        selected,_,_=manager._screen_backup(checker,state,goals,old['obstacles'],old['bounds'],prior,np.zeros((cfg['horizon'],2)),np.tile(command,(cfg['horizon'],1)),guide,time.perf_counter()+1.)
        alternative=None
        if selected is not None and selected.get('successor_witness'):
            controls=np.array([selected['controls'][0],selected['successor_witness']['control']]);states=rollout(state,controls,cfg['dt'])
            base=make_validation_problem(dict(cfg,successor_backup_guard=False))
            checked=base.validate(dict(controls=controls,states=states,plan_controls=np.zeros_like(controls)),state,old['obstacles'],old['bounds'],prior)
            assert checked
            alternative=dict(control=controls[0].tolist(),successor=controls[1].tolist(),original_two_step_validator_passed=checked)
        predecessors.append(dict(cycle=r['cycle_id'],time=r['trajectory_time'],status=r['status'],original_control=r['command'],original_has_finite_successor=witness is not None,
            original_grid_one_step_candidates=int(mask.sum()),original_grid_successor_candidates=int(count),isolated_alternative=alternative))
    return dict(fault=True,cycle=fault['cycle_id'],time=fault['trajectory_time'],input_sha256=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest(),
        state=s['state'],previous=s['previous'],control_lower=lower.tolist(),control_upper=upper.tolist(),dense_grid_points=len(u),valid_grid_points=int(valid.sum()),
        best_minimum_dcbf_residual=float(residual[:,best].min()),limiting_obstacle=obs[j]['name'],limiting_center=obs[j]['center'],limiting_initial_h=float(h0[j]),
        predecessors=predecessors,scope='Finite original-model candidates and isolated offline alternatives only. Not continuous infeasibility, recursive feasibility, updated-geometry robustness or closed-loop improvement.')


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    e=json.loads((a.directory/'evaluation.json').read_text());m=json.loads((a.directory/'run_manifest.json').read_text());assert e['completed'] and m['static_tracking_diagnostic']
    commands=audit_commands(a.directory);workers=audit_workers(a.directory)
    assert commands['passed'] and workers['passed']
    robots={}
    for i in range(5):
        name='tb3_'+str(i)
        with (a.directory/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
        robots[str(i)]=dict(e['robots'][str(i)],statuses=dict(Counter(r['status'] for r in rows)),first_fault=first_fault(a.directory,name))
    report=dict(source=str(a.directory.resolve()),source_commit=m['source_commit'],recording_exit=json.loads((a.directory/'exit_status.json').read_text()),
        robots=robots,command_audit=commands,worker_audit=workers,minimum_peer_proxy_gap=e['minimum_peer_proxy_gap'],
        next_test='Opt-in existing successor-backup guard on this diagnostic only; user-run, not yet validated',
        limits='Single user diagnostic; guidance/coordination off. One-step alternatives do not replace closed-loop validation; negative circular proxy gap is not a measured contact.')
    (a.output/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
    for ax,i in zip(axes,(0,3,4)):
        with (a.directory/('tb3_'+str(i)+'.csv')).open() as f:rows=list(csv.DictReader(f))
        t=np.array([float(r['evaluation_time']) for r in rows]);speed=np.array([float(r['v']) for r in rows]);fault=np.array([r['status']=='solver_failed_stop' for r in rows])
        ax.plot(t,speed,lw=1.2,label='Applied command');ax.scatter(t[fault],speed[fault],s=8,c='red',label='Solver-failed stop')
        first=robots[str(i)]['first_fault'];ax.axvline(first['time'],ls='--',c='.4',lw=.8)
        ax.set(title='Robot '+str(i+1)+': first fault '+str(round(first['time'],3))+' s',ylabel='v (m/s)',ylim=(-.24,.24));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);axes[-1].set_xlabel('Logical time (s)');fig.savefig(a.output/'first_fault_commands.png',dpi=180);plt.close(fig)
    print(json.dumps({i:dict(final_error=r['final_position_error'],first_fault=r['first_fault'].get('time'),limiting=r['first_fault'].get('limiting_obstacle')) for i,r in robots.items()},indent=2))


if __name__=='__main__':main()
