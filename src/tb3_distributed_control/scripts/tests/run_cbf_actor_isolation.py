#!/usr/bin/env python3
"""Six frozen route-isolation development runs; never tune between outcomes.

Each existing actor is run alone at its original start/velocity/radius/name.
Removing one actor changes sensor returns and scheduling; a shared seed is not
identical noise or a causal proof. Original two-actor failures stay unchanged.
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
import yaml
from run_cbf_single_comparison import HERE,REPO
from audit_cbf_solver_inputs import audit
from audit_cbf_local_worker import audit as audit_worker
from audit_cbf_metrics import audit as audit_metrics
from diagnose_cbf_multi_actor_transition import diagnose


def plan():
    return [dict(seed=seed,actor=actor,case='O_isolated_'+actor+'_'+str(seed))
            for seed in (6103,6203,6301) for actor in ('first','second')]


def summarize(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig,axes=plt.subplots(3,2,figsize=(12,12),constrained_layout=True);reports=[]
    for i,c in enumerate(plan()):
        d=output/c['case'];f=d/'evaluation.json';ax=axes[i//2,i%2]
        if not f.exists():reports.append(dict(c,completed=False));ax.set_title(c['case']+' incomplete');continue
        e=json.loads(f.read_text());m=e.get('active_motion',{});specs=json.loads((d/'dynamic_scenario.json').read_text())['specifications']
        reports.append(dict(c,completed=(d/'RESULTS_SAVED').exists() and bool(e.get('robot_statistics')),passed=e.get('passed'),
            failure=e.get('failure'),checks=m.get('checks'),failed_checks=m.get('failed_checks'),
            minimum_proxy_clearance=m.get('linear_swept_proxy_clearance_min'),standstill_seconds=m.get('total_standstill_seconds'),
            longest_standstill_seconds=m.get('longest_standstill_seconds'),minimum_rolling_speed=m.get('minimum_rolling_speed'),
            fault_stops=m.get('fault_stop_count'),final_position_error=m.get('final_position_error')))
        if not (d/'gazebo_truth.csv').exists():continue
        with (d/'gazebo_truth.csv').open() as stream:r=list(csv.DictReader(stream))
        t=np.array([float(v['time']) for v in r]);keep=(t>=0)&(t<=40);s=specs[0];name=s['name']
        p=np.array([[float(v['tb3_0_x']),float(v['tb3_0_y'])] for v in r]);o=np.array([[float(v[name+'_x']),float(v[name+'_y'])] for v in r])
        ax.plot(p[keep,0],p[keep,1],lw=1.8,label='Robot actual');ax.plot(.4+.12*t[keep],np.zeros(keep.sum()),'--',color='.5',label='Reference')
        ax.plot(o[keep,0],o[keep,1],ls='-.',color='C1',label='Actor actual');stamp=12 if c['actor']=='first' else 24
        center=np.array([np.interp(stamp,t,o[:,k]) for k in (0,1)]);ax.add_patch(Circle(center,s['radius'],fill=False,color='C1'))
        ax.set(xlabel='x (m)',ylabel='y (m)',title=c['actor']+' / seed '+str(c['seed'])+' / '+('PASS' if e.get('passed') else 'FAIL'))
        ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7);fig.suptitle('Fixed actor routes run separately — all six development outcomes')
    fig.savefig(output/'isolation_validation.png',dpi=180);fig.savefig(output/'isolation_validation.pdf');plt.close(fig)
    report=dict(cases=reports,completed=sum(bool(c['completed']) for c in reports),passed=sum(c.get('passed') is True for c in reports),
        scope=__doc__,limits='Development diagnosis only; no new method comparison, physical safety proof or matched-noise causal attribution')
    (output/'isolation_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);a=p.parse_args();output=a.output.resolve()
    for name in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==0:raise RuntimeError('Existing '+name+' left untouched')
    if (output/'pre_registration.json').exists():raise FileExistsError('Choose new output directory')
    package=REPO/'src/tb3_distributed_control';config=package/'config';old=yaml.safe_load((config/'cbf_two_dynamic_actor_scenarios.yaml').read_text())['active_double_crossing_v1']
    isolated=yaml.safe_load((config/'cbf_two_actor_isolation_scenarios.yaml').read_text())
    for i,key in enumerate(('first','second')):assert isolated['active_isolated_'+key+'_v1']==[old[i]]
    output.mkdir(parents=True,exist_ok=True)
    files=['config/cbf_two_actor_isolation_scenarios.yaml','config/cbf_single_matched_protocol.yaml','config/cbf_two_dynamic_actor_scenarios.yaml',
           'launch/single_turtlebot3_cbf_actor_isolation.launch','scripts/tb3_controller_node_cbf.py','纯仿真代码/mpc_dcbf_cached_solver.py']
    (output/'pre_registration.json').write_text(json.dumps(dict(cases=plan(),scope=__doc__,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        files={f:hashlib.sha256((package/f).read_bytes()).hexdigest() for f in files},
        policy='Keep six outcomes; algorithm failures continue; infrastructure/model/profile/data errors stop. No retuning or replacement.'),indent=2))
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for c in plan():
            d=output/c['case'];cmd=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),'--two-actor-isolation',c['actor'],
                '--scenario','active_isolated_'+c['actor']+'_v1','--single-comparison-profile','cv_spatial','--single-comparison-runtime','worker',
                '--backup-increment-boundaries','--robots','1','--duration','40','--gazebo-seed',str(c['seed']),'--output',str(d),'--wall-timeout','300']
            print('START',c['case'],flush=True)
            with (output/(c['case']+'.log')).open('x') as stream:result=subprocess.run(cmd,cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if not (d/'evaluation.json').exists():raise RuntimeError('Evaluation missing')
            e=json.loads((d/'evaluation.json').read_text());print('FINISH',c['case'],'exit',result.returncode,'passed',e.get('passed'),'failure',e.get('failure'),flush=True)
            if e.get('failure') or not e.get('robot_statistics') or not e.get('single_comparison',{}).get('passed'):raise RuntimeError('Infrastructure/completion/profile failure retained')
            assert e['own_scan_only'] and e['no_truth_input_passed'] and (d/'RESULTS_SAVED').exists()
            actual=json.loads((d/'dynamic_scenario.json').read_text())['specifications'];assert actual==[old[0 if c['actor']=='first' else 1]]
            for filename,func in [('first_step_audit.json',audit),('worker_model_audit.json',audit_worker)]:
                checked=func(d);(d/filename).write_text(json.dumps(checked,indent=2));assert checked['passed']
            assert audit_metrics(d)['passed']
            (d/'first_fault_diagnosis.json').write_text(json.dumps(diagnose(d),indent=2,allow_nan=False))
    finally:summarize(output)


if __name__=='__main__':main()
