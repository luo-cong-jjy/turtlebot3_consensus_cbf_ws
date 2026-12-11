#!/usr/bin/env python3
"""Two fixed N10 single-robot reference-control-core wiring attempts.

Common observed CV geometry, Burger model/limits, timed goal and compensated
worker. Independent direct-state objective/variables, not auxiliary-MPC
ablation and not a complete reproduction of the reference paper's system.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from run_cbf_single_comparison import summarize,HERE,REPO
from audit_cbf_solver_inputs import audit
from audit_cbf_local_worker import audit as audit_worker
from audit_cbf_metrics import audit as audit_metrics


def plan():
    return [dict(scenario=scene,seed=seed,method='reference_mpc_dcbf',horizon=10,
                 case='reference_'+scene+'_'+str(seed))
            for scene,seed in [('active_head_on',733),('active_oblique_crossing',211)]]


def audit_structure(directory):
    meta=json.loads((directory/'run_metadata.json').read_text())
    assert meta['control_core']=='reference_mpc_dcbf' and meta['auxiliary_plan_available'] is False
    count=attempts=0
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            r=json.loads(line);assert r['control_core']=='reference_mpc_dcbf'
            assert r['optimization_variables']==53 and r['auxiliary_plan_available'] is False
            assert r['accepted_auxiliary_plan'] is None
            assert r['manager']['input_snapshot']['config']['control_core']=='reference_mpc_dcbf'
            for attempt in r['manager'].get('local_worker',{}).get('record',{}).get('attempt_trace',[]):
                assert attempt['control_core']=='reference_mpc_dcbf' and attempt['optimization_variables']==53
                attempts+=1
            count+=1
    with (directory/'tb3_0.csv').open() as f:
        for r in csv.DictReader(f):
            assert float(r['plan_reference_valid'])==0
            assert np.isnan(float(r['plan_execution_error_x'])) and np.isnan(float(r['plan_execution_error_y']))
    categories=json.loads((directory/'chart_categories.json').read_text())
    assert categories['tracking_error_xy']['status']=='not_applicable'
    return dict(passed=count>0 and attempts>0,records=count,worker_attempt_records=attempts,
                optimized_variables=53,auxiliary_variables=0,auxiliary_metric='not_applicable')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();output=a.output.resolve()
    for name in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==0:
            raise RuntimeError('Existing '+name+'; no processes stopped')
    if (output/'pre_registration.json').exists():raise FileExistsError('Choose a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    (output/'pre_registration.json').write_text(json.dumps(dict(scope=__doc__,cases=plan(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        policy='Wiring/model/structure/metric errors stop; algorithm outcomes retained, no tuning between cases.',
        claims='Two development wiring runs, not formal ranking or original-paper reproduction'),indent=2))
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for c in plan():
            directory=output/c['case'];cmd=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),
                '--single-comparison-profile','cv_dcbf','--single-comparison-runtime','worker',
                '--reference-control-core','--backup-increment-boundaries','--robots','1','--duration','40',
                '--scenario',c['scenario'],'--gazebo-seed',str(c['seed']),'--output',str(directory),'--wall-timeout','300']
            print('START',c['case'],flush=True)
            with (output/(c['case']+'.log')).open('x') as f:
                result=subprocess.run(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
            if not (directory/'evaluation.json').exists():raise RuntimeError('No evaluation retained: '+c['case'])
            r=json.loads((directory/'evaluation.json').read_text())
            print('FINISH',c['case'],'exit',result.returncode,'passed',r.get('passed'),'failure',r.get('failure'),flush=True)
            if r.get('failure') or not r.get('robot_statistics') or not r.get('single_comparison',{}).get('passed'):
                raise RuntimeError('Infrastructure/completion/profile error retained')
            for fn,func in [('first_step_audit.json',audit),('worker_model_audit.json',audit_worker),
                            ('reference_structure_audit.json',audit_structure)]:
                checked=func(directory);(directory/fn).write_text(json.dumps(checked,indent=2))
                if not checked['passed']:raise RuntimeError('Audit failed: '+fn)
            assert audit_metrics(directory)['passed']
    finally:
        summary=summarize(output,plan())
        summary['interpretation']=__doc__
        summary['limitations']=['Two wiring runs on development scenarios, not formal ranking',
            'Independent direct-state MPC with common Burger/perception/runtime adaptations',
            'No auxiliary planning variables or fabricated internal-plan error',
            'Not the reference full perception/path-planning system reproduction']
        (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':main()
