#!/usr/bin/env python3
"""Four preregistered N25 baseline/guidance pilots, not paper reproduction.

Full tracker mean/covariance predictions and 25 optimized controls. Same
physical/increment constraints and 100/65 ms budgets as the N10 pilots.
Gazebo proxy collisions are kept as algorithm outcomes and do not retune the
next fixed case. Infrastructure/profile/model-audit failures stop the batch.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from run_cbf_single_comparison import summarize, HERE, REPO
from audit_cbf_solver_inputs import audit


def plan():
    return [dict(scenario=scene,seed=seed,method=method,horizon=25,
                 case='N25_'+scene+'_'+method+'_'+str(seed))
            for scene,seed in [('active_head_on',733),('active_oblique_crossing',211)]
            for method in ('cv_dcbf','cv_spatial')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--summarize-only',action='store_true')
    args=p.parse_args();output=args.output.resolve()
    if args.summarize_only:summarize(output,plan());return
    for name in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==0:
            raise RuntimeError('Existing '+name+' detected; no processes stopped')
    if (output/'pre_registration.json').exists():raise FileExistsError('Choose a new result directory')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'pre_registration.json').open('x') as stream:
        json.dump(dict(scope=__doc__,cases=plan(),
            commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
            prior_seed_diagnostic='Seven recorded N10 frames, three seeds, no wall deadline',
            tuning_policy='No cost/input/scene/acceptance adjustment between cases',
            limits='Development seeds, one run per cell, no statistical ranking'),stream,indent=2)
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for case in plan():
            directory=output/case['case']
            cmd=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),
                 '--single-comparison-profile',case['method'],'--single-comparison-horizon','25',
                 '--robots','1','--duration','40','--scenario',case['scenario'],
                 '--gazebo-seed',str(case['seed']),'--output',str(directory),'--wall-timeout','300']
            print('START',case['case'],flush=True)
            with (output/(case['case']+'.log')).open('x') as stream:
                result=subprocess.run(cmd,cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT)
            path=directory/'evaluation.json'
            if not path.exists():raise RuntimeError('Missing evaluation retained: '+case['case'])
            e=json.loads(path.read_text())
            print('FINISH',case['case'],'exit',result.returncode,'passed',e.get('passed'),
                  'failure',e.get('failure'),flush=True)
            if e.get('failure') or not e.get('robot_statistics') or not e.get('single_comparison',{}).get('passed'):
                raise RuntimeError('Infrastructure/completion/profile error retained: '+case['case'])
            check=audit(directory)
            (directory/'first_step_audit.json').write_text(json.dumps(check,indent=2))
            if not check['passed']:raise RuntimeError('Selected model audit error retained: '+case['case'])
    finally:
        summarize(output,plan())


if __name__=='__main__':main()
