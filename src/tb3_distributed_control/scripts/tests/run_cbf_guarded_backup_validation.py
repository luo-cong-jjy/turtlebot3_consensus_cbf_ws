#!/usr/bin/env python3
"""Nine fixed development regressions; only the successor-backup guard is enabled.

Six exact isolated routes and three original double-actor cases, all 40 seconds.
Keep every outcome. No scene, input, CBF, observer, objective, or side policy tuning.
The guard adds a finite extra-step witness, not a recursive safety theorem.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run_cbf_single_comparison import REPO,HERE
from run_cbf_actor_isolation import plan as isolated_plan,summarize as summarize_isolated
from run_cbf_two_dynamic_validation import plan as double_plan,summarize as summarize_double
from audit_cbf_solver_inputs import audit
from audit_cbf_local_worker import audit as audit_worker
from audit_cbf_metrics import audit as audit_metrics
from audit_cbf_backup_successor import audit as audit_successor
from diagnose_cbf_multi_actor_transition import diagnose


def plan():
    return [dict(c,mode='isolated') for c in isolated_plan()]+[dict(c,mode='double') for c in double_plan()]


def summarize(output):
    summarize_isolated(output);summarize_double(output);rows=[]
    for c in plan():
        d=output/c['case'];f=d/'evaluation.json'
        if not f.exists():rows.append(dict(c,completed=False));continue
        e=json.loads(f.read_text());m=e.get('active_motion',{})
        rows.append(dict(c,completed=bool(e.get('robot_statistics')) and (d/'RESULTS_SAVED').exists(),passed=e.get('passed'),
            failure=e.get('failure'),failed_checks=m.get('failed_checks'),minimum_proxy_clearance=m.get('linear_swept_proxy_clearance_min'),
            standstill_seconds=m.get('total_standstill_seconds'),minimum_rolling_speed=m.get('minimum_rolling_speed'),
            fault_stops=m.get('fault_stop_count'),final_position_error=m.get('final_position_error')))
    (output/'guarded_summary.json').write_text(json.dumps(dict(cases=rows,scope=__doc__,
        completed=sum(bool(c['completed']) for c in rows),passed=sum(c.get('passed') is True for c in rows)),indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();output=a.output.resolve()
    for name in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==0:raise RuntimeError('Existing '+name+' left untouched')
    if (output/'pre_registration.json').exists():raise FileExistsError('Choose new output directory')
    output.mkdir(parents=True,exist_ok=True);package=REPO/'src/tb3_distributed_control'
    files=['纯仿真代码/mpc_dcbf_cached_solver.py','scripts/cbf_mpc_core.py','scripts/cbf_experiment_results.py','scripts/tests/run_cbf_dynamic_gazebo.py',
        'config/cbf_two_dynamic_actor_scenarios.yaml','config/cbf_two_actor_isolation_scenarios.yaml',
        'config/cbf_two_dynamic_actor_protocol.yaml','config/cbf_single_matched_protocol.yaml','launch/single_turtlebot3_cbf_guarded_backup.launch']
    (output/'pre_registration.json').write_text(json.dumps(dict(cases=plan(),scope=__doc__,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        files={f:hashlib.sha256((package/f).read_bytes()).hexdigest() for f in files},
        policy='Keep all algorithm outcomes without retuning/replacement; infrastructure/model/profile errors stop.'),indent=2))
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for c in plan():
            d=output/c['case'];scene='active_double_crossing_v1' if c['mode']=='double' else 'active_isolated_'+c['actor']+'_v1'
            profile=['--two-dynamic-actor-scene'] if c['mode']=='double' else ['--two-actor-isolation',c['actor']]
            cmd=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),*profile,'--successor-backup-guard','--scenario',scene,
                '--single-comparison-profile','cv_spatial','--single-comparison-runtime','worker','--backup-increment-boundaries',
                '--robots','1','--duration','40','--gazebo-seed',str(c['seed']),'--output',str(d),'--wall-timeout','300']
            print('START',c['case'],flush=True)
            with (output/(c['case']+'.log')).open('x') as f:r=subprocess.run(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
            if not (d/'evaluation.json').exists():raise RuntimeError('Missing evaluation')
            e=json.loads((d/'evaluation.json').read_text());print('FINISH',c['case'],'exit',r.returncode,'passed',e.get('passed'),'failure',e.get('failure'),flush=True)
            if e.get('failure') or not e.get('robot_statistics') or not e.get('single_comparison',{}).get('passed'):raise RuntimeError('Infrastructure/completion/profile error retained')
            assert e['own_scan_only'] and e['no_truth_input_passed']
            for name,func in [('first_step_audit.json',audit),('worker_model_audit.json',audit_worker),('successor_witness_audit.json',audit_successor)]:
                checked=func(d);(d/name).write_text(json.dumps(checked,indent=2));assert checked['passed']
            assert audit_metrics(d)['passed']
            (d/'first_fault_diagnosis.json').write_text(json.dumps(diagnose(d),indent=2,allow_nan=False))
    finally:summarize(output)


if __name__=='__main__':main()
