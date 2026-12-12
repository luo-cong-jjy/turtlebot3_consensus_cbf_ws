#!/usr/bin/env python3
"""Three frozen five-robot/two-actor development regressions; no between-run tuning."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run_cbf_single_comparison import REPO,HERE
from qualify_cbf_five_two_actor_scene import qualify
from evaluate_cbf_five_multi_actor import SCENARIO
from audit_cbf_solver_inputs import audit
from audit_cbf_local_worker import audit as audit_worker
from audit_cbf_metrics import audit as audit_metrics
from audit_cbf_backup_successor import audit as audit_successor
from audit_cbf_focus_handoff import audit as audit_handoff


def plan():return [dict(seed=s,case='five_double_'+str(s)) for s in (6103,6203,6301)]


def summarize(output):
    rows=[]
    for c in plan():
        d=output/c['case'];file=d/'evaluation.json'
        if not file.exists():rows.append(dict(c,completed=False));continue
        e=json.loads(file.read_text());m=e.get('active_motion',{});robots=m.get('robots',{})
        stats={}
        for name,r in robots.items():
            motion=next(iter(r['actors'].values()))['motion']
            stats[name]=dict(accepted=r['accepted'],failed_checks=r['failed_checks'],standstill_seconds=motion['total_standstill_seconds'],
                fault_stops=motion['fault_stop_count'],minimum_rolling_speed=motion['minimum_rolling_speed'],endpoint_error=motion['final_position_error'])
        rows.append(dict(c,completed=len(e.get('robot_statistics',{}))==5 and (d/'RESULTS_SAVED').exists(),passed=e.get('passed'),failure=e.get('failure'),
            failed_checks=m.get('failed_checks'),robots=stats,minimum_actor_proxy_clearance=m.get('minimum_actor_proxy_clearance'),
            minimum_peer_proxy_clearance=m.get('peer_linear_swept_proxy_clearance_min'),final_pair_error=m.get('final_relative_formation_error')))
    (output/'five_two_actor_summary.json').write_text(json.dumps(dict(cases=rows,completed=sum(bool(r['completed']) for r in rows),passed=sum(r.get('passed') is True for r in rows),
        scope=__doc__,limits='Three development seeds, not statistical/physical/hardware safety; proxy clearances and original motion thresholds only'),indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);a=p.parse_args();output=a.output.resolve()
    for name in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==0:raise RuntimeError('Existing '+name+' left untouched')
    if (output/'pre_registration.json').exists():raise FileExistsError('Choose new output directory')
    q=qualify();assert q['qualified'];output.mkdir(parents=True,exist_ok=True)
    (output/'offline_qualification.json').write_text(json.dumps(q,indent=2,allow_nan=False));package=REPO/'src/tb3_distributed_control'
    files=['config/cbf_five_two_actor_protocol.yaml','config/cbf_five_two_actor_scenarios.yaml','scripts/evaluate_cbf_five_multi_actor.py',
        'launch/five_turtlebot3_cbf_two_dynamic.launch','scripts/tests/cbf_five_two_actor_profile.py','纯仿真代码/mpc_dcbf_cached_solver.py']
    (output/'pre_registration.json').write_text(json.dumps(dict(cases=plan(),scope=__doc__,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        files={f:hashlib.sha256((package/f).read_bytes()).hexdigest() for f in files},policy='Keep all algorithm outcomes; stop on infrastructure/model/profile/data errors. No tuning or replacement.'),indent=2))
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for c in plan():
            d=output/c['case'];cmd=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),'--five-two-actor-profile','--robots','5',
                '--scenario',SCENARIO,'--duration','40','--gazebo-seed',str(c['seed']),'--output',str(d),'--wall-timeout','600']
            print('START',c['case'],flush=True)
            with (output/(c['case']+'.log')).open('x') as f:r=subprocess.run(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
            if not (d/'evaluation.json').exists():raise RuntimeError('No retained evaluation')
            e=json.loads((d/'evaluation.json').read_text());print('FINISH',c['case'],'exit',r.returncode,'passed',e.get('passed'),'failure',e.get('failure'),flush=True)
            if e.get('failure') or len(e.get('robot_statistics',{}))!=5 or not e.get('five_two_actor_profile',{}).get('passed'):raise RuntimeError('Infrastructure/completion/profile error retained')
            assert e['own_scan_only'] and e['no_truth_input_passed']
            for filename,func in [('first_step_audit.json',audit),('worker_model_audit.json',audit_worker)]:
                checked=func(d);(d/filename).write_text(json.dumps(checked,indent=2));assert checked['passed']
            assert audit_metrics(d)['passed']
            for filename,func in [('successor_witness_audit.json',audit_successor),('focus_handoff_audit.json',audit_handoff)]:
                checked={name:func(d,name) for name in ('tb3_'+str(i) for i in range(5))};(d/filename).write_text(json.dumps(checked,indent=2));assert all(r['passed'] for r in checked.values())
    finally:summarize(output)


if __name__=='__main__':main()
