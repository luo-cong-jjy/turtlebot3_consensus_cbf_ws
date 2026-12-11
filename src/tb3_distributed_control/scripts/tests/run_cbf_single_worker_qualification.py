#!/usr/bin/env python3
"""Matched N10 single-robot runtime qualification, six fixed Gazebo attempts.

Four compensated-worker baseline/guidance runs and two contemporary head-on
synchronous controls. Original geometry, costs, input/increment limits and
continuous-motion acceptance stay fixed. No external-paper reproduction claim.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from run_cbf_single_comparison import summarize, HERE, REPO
from audit_cbf_solver_inputs import audit
from audit_cbf_local_worker import audit as audit_worker


def plan():
    items=[(scene,seed,'worker',method)
           for scene,seed in [('active_head_on',733),('active_oblique_crossing',211)]
           for method in ('cv_dcbf','cv_spatial')]
    items += [('active_head_on',733,'sync',method) for method in ('cv_dcbf','cv_spatial')]
    return [dict(scenario=scene,seed=seed,runtime=runtime,method=method,horizon=10,
                 case=runtime+'_'+scene+'_'+method+'_'+str(seed))
            for scene,seed,runtime,method in items]


def boundary_plan():
    cases=[]
    for case in plan():
        if case['runtime']!='worker':continue
        cases.append(dict(case,boundary_fix=True,case='boundary_on_'+case['case']))
    cases.append(dict(cases[0],boundary_fix=False,case='boundary_off_worker_active_head_on_cv_dcbf_733'))
    return cases


def audit_boundary_mode(directory,enabled):
    samples=expanded=recovered=failed=0
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            row=json.loads(line);manager=row.get('manager',{});s=manager.get('input_snapshot')
            if not s:continue
            if bool(s['config'].get('backup_increment_boundaries',False))!=enabled:
                raise RuntimeError('Boundary configuration differs from declared case')
            samples+=1
            if manager.get('fallback_checked',0)>1092:
                expanded+=1
                if row['status']=='validated_one_step':recovered+=1
                elif row['status'] not in ('ok','feasible_iterate'):failed+=1
    return dict(passed=samples>0,enabled=enabled,input_snapshots=samples,
                augmented_searches=expanded,one_step_adoptions_from_augmented_search=recovered,
                failed_commands_after_augmented_search=failed)


def plot(output,cases=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    cases=plan() if cases is None else cases
    fig,axes=plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
    for i,scene in enumerate(('active_head_on','active_oblique_crossing')):
        for case in (c for c in cases if c['scenario']==scene):
            file=output/case['case']/'tb3_0.csv'
            if not file.exists():continue
            with file.open() as f:rows=list(csv.DictReader(f))
            if not rows:continue
            col=lambda k:np.array([float(r[k]) for r in rows])
            t=col('evaluation_time');valid=(t>=0)&(t<=40)
            label=('CV DCBF' if case['method']=='cv_dcbf' else 'Continuous guidance')+' / '+case['runtime']
            if 'boundary_fix' in case:label+=' / boundaries '+('on' if case['boundary_fix'] else 'off')
            style=dict(color='C0' if case['method']=='cv_dcbf' else 'C2',
                       ls='-' if case.get('boundary_fix',case['runtime']=='worker') else '--',lw=1.4,label=label)
            axes[i,0].plot(col('x')[valid],col('y')[valid],**style)
            axes[i,1].plot(t[valid],col('consensus_error_y')[valid],**style)
            axes[i,2].plot(t[valid],col('v')[valid],**style)
        axes[i,0].axhline(0,color='.6',ls=':',lw=1)
        axes[i,0].set(xlabel='x (m)',ylabel='y (m)',title=scene.replace('active_','').replace('_',' '))
        axes[i,1].set(xlabel='Time (s)',ylabel='Lateral error (m)')
        axes[i,2].set(xlabel='Time (s)',ylabel='Linear command (m/s)',ylim=(-.24,.24))
        for ax in axes[i]:ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8)
    title='N10 boundary candidate fix' if any('boundary_fix' in c for c in cases) else 'N10 runtime qualification'
    fig.suptitle(title+' (development pilots, not paper reproductions)')
    fig.savefig(output/'runtime_comparison.png',dpi=180);fig.savefig(output/'runtime_comparison.pdf')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--summarize-only',action='store_true')
    p.add_argument('--boundary-fix-qualification',action='store_true')
    args=p.parse_args();output=args.output.resolve()
    cases=boundary_plan() if args.boundary_fix_qualification else plan()
    if args.summarize_only:summarize(output,cases);plot(output,cases);return
    for process in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',process],stdout=subprocess.DEVNULL).returncode==0:
            raise RuntimeError('Existing '+process+'; no user processes stopped')
    if (output/'pre_registration.json').exists():raise FileExistsError('Choose a new result directory')
    output.mkdir(parents=True,exist_ok=True)
    scope=('Five fixed boundary-fix attempts: four enabled method/scene cells and one same-code head-on disabled ablation. No retuning, original validation/limits unchanged.' if args.boundary_fix_qualification else __doc__)
    (output/'pre_registration.json').write_text(json.dumps(dict(scope=scope,cases=cases,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        policy='Keep all outcomes, no tuning between cases. Infrastructure/profile/model-audit errors stop; virtual proxy collision remains an algorithm outcome.',
        limits='Development seeds, one attempt per cell; runtime includes background computation and compensation jointly, not isolated compensation causality.'),indent=2))
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for c in cases:
            directory=output/c['case']
            command=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),
                '--single-comparison-profile',c['method'],'--single-comparison-runtime',c['runtime'],
                '--robots','1','--duration','40','--scenario',c['scenario'],'--gazebo-seed',str(c['seed']),
                '--output',str(directory),'--wall-timeout','300']
            if c.get('boundary_fix',False):command.append('--backup-increment-boundaries')
            print('START',c['case'],flush=True)
            with (output/(c['case']+'.log')).open('x') as stream:
                run=subprocess.run(command,cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT)
            path=directory/'evaluation.json'
            if not path.exists():raise RuntimeError('Missing evaluation retained: '+c['case'])
            r=json.loads(path.read_text())
            print('FINISH',c['case'],'exit',run.returncode,'passed',r.get('passed'),'failure',r.get('failure'),flush=True)
            if r.get('failure') or not r.get('robot_statistics') or not r.get('single_comparison',{}).get('passed'):
                raise RuntimeError('Infrastructure/completion/profile error retained: '+c['case'])
            if 'boundary_fix' in c:
                modes=audit_boundary_mode(directory,c['boundary_fix'])
                (directory/'boundary_mode_audit.json').write_text(json.dumps(modes,indent=2))
                if not modes['passed']:raise RuntimeError('No boundary mode inputs recorded')
            checked=audit(directory);(directory/'first_step_audit.json').write_text(json.dumps(checked,indent=2))
            if not checked['passed']:raise RuntimeError('Current first-step model audit failed: '+c['case'])
            if c['runtime']=='worker':
                w=audit_worker(directory);(directory/'worker_model_audit.json').write_text(json.dumps(w,indent=2))
                if not w['passed'] or w['current_candidates_unrecorded']:
                    raise RuntimeError('Worker provenance/current-model audit failed: '+c['case'])
    finally:
        summarize(output,cases);plot(output,cases)


if __name__=='__main__':main()
