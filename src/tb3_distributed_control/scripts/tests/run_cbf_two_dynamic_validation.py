#!/usr/bin/env python3
"""Three preregistered single-robot two-actor trials with unchanged control.

Scene/protocol are qualified offline before trials. Offline witness and truth
never enter control. All outcomes stay, no scene/parameter tuning between runs.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from run_cbf_single_comparison import HERE,REPO
from qualify_cbf_two_dynamic_scene import qualify
from audit_cbf_solver_inputs import audit
from audit_cbf_local_worker import audit as audit_worker
from audit_cbf_metrics import audit as audit_metrics


def plan():
    return [dict(seed=seed,case='O_double_crossing_'+str(seed)) for seed in (6103,6203,6301)]


def summarize(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    rows=[];fig,axes=plt.subplots(3,3,figsize=(15,12),constrained_layout=True)
    for i,c in enumerate(plan()):
        d=output/c['case'];file=d/'evaluation.json'
        if not file.exists():rows.append(dict(c,completed=False));continue
        e=json.loads(file.read_text());m=e.get('active_motion',{});stats=e.get('robot_statistics',{}).get('0',{})
        rows.append(dict(c,completed=bool(stats) and (d/'RESULTS_SAVED').exists(),passed=e.get('passed'),
            failure=e.get('failure'),checks=m.get('checks'),per_actor=m.get('per_actor'),
            minimum_rolling_speed=m.get('minimum_rolling_speed'),standstill_seconds=m.get('total_standstill_seconds'),
            fault_stops=m.get('fault_stop_count'),final_position_error=m.get('final_position_error'),
            minimum_proxy_clearance=m.get('linear_swept_proxy_clearance_min'),publication_p95_ms=stats.get('timing_p95_ms')))
        truth=d/'gazebo_truth.csv'
        if not truth.exists():continue
        with truth.open() as f:r=list(csv.DictReader(f))
        t=np.array([float(v['time']) for v in r]);valid=(t>=0)&(t<=40)
        actual=np.array([[float(v['tb3_0_x']),float(v['tb3_0_y'])] for v in r])
        ax=axes[i,0];ax.plot(actual[valid,0],actual[valid,1],lw=1.8,label='Robot actual')
        ax.plot(.4+.12*t[valid],np.zeros(valid.sum()),ls='--',color='.5',label='Nominal reference')
        specs=json.loads((d/'dynamic_scenario.json').read_text())['specifications']
        for j,s in enumerate(specs):
            p=np.array([[float(v[s['name']+'_x']),float(v[s['name']+'_y'])] for v in r]);color=('C1','C4')[j]
            ax.plot(p[valid,0],p[valid,1],ls='-.',color=color,label=s['name'])
            stamp=(12.,24.)[j];center=np.array([np.interp(stamp,t,p[:,k]) for k in (0,1)])
            ax.add_patch(Circle(center,s['radius'],fill=False,color=color,lw=1.2))
            clearance=np.linalg.norm(actual-p,axis=1)-.13-s['radius']
            axes[i,1].plot(t[valid],clearance[valid],color=color,label=s['name'])
        ax.set_aspect('equal',adjustable='datalim');ax.set(xlabel='x (m)',ylabel='y (m)',title='Seed '+str(c['seed']))
        axes[i,1].axhline(0,color='.5',ls='--');axes[i,1].set(xlabel='Time (s)',ylabel='Proxy clearance (m)')
        with (d/'tb3_0.csv').open() as f:commands=list(csv.DictReader(f))
        times=np.array([float(v['evaluation_time']) for v in commands]);mask=(times>=0)&(times<=40)
        axes[i,2].plot(times[mask],np.array([float(v['v']) for v in commands])[mask])
        axes[i,2].set(xlabel='Time (s)',ylabel='v command (m/s)',ylim=(-.24,.24))
        for a in axes[i]:a.grid(alpha=.25)
    axes[0,0].legend(fontsize=7);axes[0,1].legend(fontsize=7)
    fig.suptitle('Fixed two-dynamic-actor single-robot validation — actual data, all outcomes')
    fig.savefig(output/'two_actor_validation.png',dpi=180);fig.savefig(output/'two_actor_validation.pdf');plt.close(fig)
    summary=dict(cases=rows,scope=__doc__,limits=['Three development trials, not a new formal method ranking',
        'Fixed offline witness is not an actual estimated-envelope or sensor uncertainty guarantee',
        'Clearance/passing covers both actors, shared continuous-motion thresholds unchanged'])
    (output/'two_actor_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();output=args.output.resolve()
    for name in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==0:
            raise RuntimeError('Existing '+name+'; no user processes stopped')
    if (output/'pre_registration.json').exists():raise FileExistsError('Choose a new output directory')
    q=qualify();assert q['qualified']
    output.mkdir(parents=True,exist_ok=True)
    (output/'offline_qualification.json').write_text(json.dumps(q,indent=2,allow_nan=False))
    (output/'pre_registration.json').write_text(json.dumps(dict(cases=plan(),scope=__doc__,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        scene_source_sha256=q['source_sha256'],policy='No scene or method tuning; keep all algorithm outcomes. Infrastructure/model/data errors stop.'),indent=2))
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for c in plan():
            d=output/c['case'];cmd=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),
                '--two-dynamic-actor-scene','--scenario','active_double_crossing_v1',
                '--single-comparison-profile','cv_spatial','--single-comparison-runtime','worker',
                '--backup-increment-boundaries','--robots','1','--duration','40','--gazebo-seed',str(c['seed']),
                '--output',str(d),'--wall-timeout','300']
            print('START',c['case'],flush=True)
            with (output/(c['case']+'.log')).open('x') as f:r=subprocess.run(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
            if not (d/'evaluation.json').exists():raise RuntimeError('No evaluation retained')
            e=json.loads((d/'evaluation.json').read_text())
            print('FINISH',c['case'],'exit',r.returncode,'passed',e.get('passed'),'failure',e.get('failure'),flush=True)
            if e.get('failure') or not e.get('robot_statistics') or not e.get('single_comparison',{}).get('passed'):
                raise RuntimeError('Infrastructure/completion/profile error retained')
            assert e['own_scan_only'] and e['no_truth_input_passed'] and e['active_motion']['actor_count']==2
            assert set(e['active_motion']['per_actor'])=={'cbf_dynamic_0','cbf_dynamic_1'}
            for filename,func in [('first_step_audit.json',audit),('worker_model_audit.json',audit_worker)]:
                a=func(d);(d/filename).write_text(json.dumps(a,indent=2));assert a['passed']
            assert audit_metrics(d)['passed']
            with (d/'active_truth.csv').open() as f:
                header=next(csv.reader(f));assert all(name+'_'+axis in header for name in ('cbf_dynamic_0','cbf_dynamic_1') for axis in ('x','y'))
            counts=[]
            with (d/'obstacle_predictions.jsonl').open() as f:
                for line in f:counts.append(len(json.loads(line)['tracks']))
            assert any(n>=2 for n in counts),'No recorded two-track observation'
            (d/'multi_actor_data_audit.json').write_text(json.dumps(dict(passed=True,actor_count=2,truth_columns_complete=True,
                forecast_frames=len(counts),frames_with_at_least_two_tracks=sum(n>=2 for n in counts),
                note='Track-count diagnostic only, not a truth-associated detection guarantee'),indent=2))
    finally:summarize(output)


if __name__=='__main__':main()
