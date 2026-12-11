#!/usr/bin/env python3
"""Fixed B/O/A development preflight and separately sealed formal repetitions.

Only declared interface/data/model checks gate readiness; an algorithm's
failure to pass the motion task is retained, never silently excluded.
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
import casadi as ca

from cbf_three_group_protocol import (GROUPS,COMMON_META,COMMON_MODEL,development_plan,
                                     formal_plan,profile_checks,config_digest,aggregate_cases)
from run_cbf_single_comparison import HERE,REPO,summarize
from run_cbf_reference_wiring import audit_structure
from run_cbf_single_worker_qualification import audit_boundary_mode
from audit_cbf_solver_inputs import audit
from audit_cbf_local_worker import audit as audit_worker
from audit_cbf_metrics import audit as audit_metrics
from mpc_dcbf_cached_solver import make_mpc_problem

PACKAGE=HERE.parents[1]
LOCKED_FILES=[
    'scripts/tb3_controller_node_cbf.py','scripts/cbf_mpc_core.py','scripts/cbf_experiment_results.py',
    'scripts/leader_node.py','scripts/leader_node_cbf.py','scripts/cbf_dynamic_scenario.py',
    '纯仿真代码/mpc_dcbf_cached_solver.py','纯仿真代码/mpc_dcbf_reference_adapter.py',
    '纯仿真代码/mpc_dcbf_static_obstacles.py','scripts/cbf_spawn_checked.py','scripts/cbf_active_monitor.py',
    'scripts/evaluate_cbf_active_motion.py',
    'launch/single_turtlebot3_cbf_worker_comparison.launch','launch/single_turtlebot3_cbf_reference_core.launch',
    'launch/multi_turtlebot3_consensus_gazebo_cbf.launch','config/cbf_single_matched_protocol.yaml',
    'config/cbf_speed012_aligned_scenarios.yaml','worlds/consensus_dynamic_obstacles.world',
    'urdf/turtlebot3_burger.urdf.xacro','urdf/turtlebot3_burger.gazebo.xacro',
    '../turtlebot3-noetic-devel/turtlebot3_description/urdf/common_properties.xacro',
    'scripts/tests/run_cbf_dynamic_gazebo.py','scripts/tests/cbf_single_comparison.py',
    'scripts/tests/run_cbf_single_comparison.py','scripts/tests/run_cbf_reference_wiring.py',
    'scripts/tests/run_cbf_single_worker_qualification.py','scripts/tests/run_cbf_gazebo.py',
    'scripts/tests/audit_cbf_solver_inputs.py','scripts/tests/audit_cbf_local_worker.py','scripts/tests/audit_cbf_metrics.py',
    'scripts/tests/cbf_three_group_protocol.py','scripts/tests/run_cbf_three_group_comparison.py']


def source_hashes():
    return {name:hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest() for name in LOCKED_FILES}


def seal_configuration():
    return dict(version='boa_single_v1',groups=GROUPS,common_metadata=COMMON_META,common_model=COMMON_MODEL,
        software=dict(python=sys.version,numpy=np.__version__,casadi=ca.__version__),
        development_cases=development_plan(),formal_cases=formal_plan(),source_sha256=source_hashes(),
        actors=yaml.safe_load((PACKAGE/'config/cbf_speed012_aligned_scenarios.yaml').read_text()),
        motion_protocol=yaml.safe_load((PACKAGE/'config/cbf_single_matched_protocol.yaml').read_text()),
        comparison_scope='Fixed adapted-controller configurations, no complete author-system reproduction or attribution of every benefit to auxiliary variables',
        tuning_policy='No controller/cost/scene changes in this batch. Reference source coefficients and integrated defaults retained and disclosed.',
        budget_note='100ms foreground period and 65ms library cap; actual manager reserve, backend wall/NLP wall and foreground publication measured separately')


def audit_group(directory,case,sealed):
    meta=json.loads((directory/'run_metadata.json').read_text());checked=profile_checks(meta,case['group'])
    if not checked['passed']:raise RuntimeError('Group metadata mismatch: '+json.dumps(checked))
    assert meta['active_protocol']==sealed['motion_protocol']
    specs=json.loads((directory/'dynamic_scenario.json').read_text())['specifications']
    assert specs==sealed['actors'][case['scenario']]
    g=GROUPS[case['group']];snapshots=0;first_snapshot=None
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            r=json.loads(line);s=r.get('manager',{}).get('input_snapshot')
            if not s:continue
            cfg=s['config'];first_snapshot=first_snapshot or s
            assert s['bounds']==[-.22,.22]
            for key,value in COMMON_MODEL.items():assert cfg.get(key)==value,(key,cfg.get(key))
            assert cfg.get('control_core','integrated')==('reference_mpc_dcbf' if g['reference'] else 'integrated')
            assert cfg['spatial_pass']==g['spatial'] and cfg['suppress_guidance']==(not g['spatial'])
            assert cfg['max_iter']==120
            if not g['reference']:
                for key,value in dict(q_state=[35.,35.,.6],q_terminal=[80.,80.,1.],q_plan=[20.,20.],
                    q_coupling=[30.,30.],r_control=[.15,.04],r_plan=[.04,.04],r_delta=[.05,.16],r_delta_plan=[.03,.03]).items():
                    assert cfg[key]==value,(key,cfg[key])
                assert cfg['guide_velocity_weight']==(3000. if g['spatial'] else 600.)
                assert cfg['guide_heading_weight']==(8. if g['spatial'] else 2.)
            snapshots+=1
    assert first_snapshot is not None
    problem=make_mpc_problem(first_snapshot['config'],len(first_snapshot['obstacles']),True)
    assert problem.opti.nx==g['variables']
    if g['reference']:assert audit_structure(directory)['passed']
    return dict(passed=snapshots>0,group=case['group'],snapshots=snapshots,
                factory_variables=problem.opti.nx,auxiliary_plan_available=g['auxiliary'],
                common_constraints_and_actor_specs_matched=True)


def backend_statistics(directory):
    seen=set();manager=[];nlp=[];no_attempt=0
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            worker=json.loads(line).get('manager',{}).get('local_worker',{})
            sequence=worker.get('sequence');record=worker.get('record',{})
            if sequence is None or sequence in seen or not record:continue
            seen.add(sequence)
            if record.get('wall_ms') is not None:manager.append(record['wall_ms'])
            attempts=record.get('attempt_trace',[])
            no_attempt+=not bool(attempts)
            nlp.extend(a['nlp_ms'] for a in attempts if a.get('nlp_ms') is not None)
    def stats(values):
        return dict(samples=len(values),p50=float(np.percentile(values,50)) if values else None,
                    p95=float(np.percentile(values,95)) if values else None,max=float(max(values)) if values else None)
    return dict(unique_worker_records=len(seen),records_without_native_attempt=no_attempt,
                backend_manager_wall_ms=stats(manager),native_nlp_wall_ms=stats(nlp),
                note='Unique delivered worker records; missing/unattempted NLP is not fabricated as zero')


def output_summary(output,cases,phase):
    s=summarize(output,cases)
    for row in s['cases']:
        d=output/row['case']
        if (d/'tb3_0_solver_trace.jsonl').exists():row['backend_timing']=backend_statistics(d)
    s.update(phase=phase,interpretation=__doc__,limitations=[
        'Development and formal batches are separate; algorithm failures are retained',
        'B is a control-core Burger adaptation, not the full author system',
        'B/O objectives differ; O/A isolates the proposed guidance-related mechanism',
        'Same seed/configuration does not produce identical closed-loop observations',
        'Publication latency is distinct from backend computation; proxy safety is not a physical universal guarantee'])
    (output/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False))
    (output/'group_statistics.json').write_text(json.dumps(aggregate_cases(s['cases']),indent=2,allow_nan=False))
    plot(output,cases,phase)
    return s


def plot(output,cases,phase):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(18,8),constrained_layout=True)
    for i,scene in enumerate(('active_head_on','active_oblique_crossing')):
        for group,color,style in [('B','#4c72b0','-.'),('O','#55a868','-'),('A','#dd8452','--')]:
            # Formal multi-run distributions are reported separately; this panel
            # explicitly shows the first listed run, never a picked best run.
            c=next(c for c in cases if c['scenario']==scene and c['group']==group)
            file=output/c['case']/'tb3_0.csv'
            if not file.exists():continue
            with file.open() as f:rows=list(csv.DictReader(f))
            if not rows:continue
            col=lambda key:np.array([float(r[key]) for r in rows])
            t=col('evaluation_time');valid=(t>=0)&(t<=40)
            kw=dict(color=color,ls=style,lw=1.4,label=GROUPS[group]['label'])
            axes[i,0].plot(col('x')[valid],col('y')[valid],**kw)
            axes[i,1].plot(t[valid],np.hypot(col('consensus_error_x'),col('consensus_error_y'))[valid],**kw)
            axes[i,2].plot(t[valid],col('v')[valid],**kw)
            axes[i,3].plot(t[valid],col('omega')[valid],**kw)
        axes[i,0].axhline(0,color='.6',ls=':',lw=1)
        axes[i,0].set(xlabel='x (m)',ylabel='y (m)',title=scene.replace('active_','').replace('_',' '))
        axes[i,1].set(xlabel='Time (s)',ylabel='Nominal position error (m)')
        axes[i,2].set(xlabel='Time (s)',ylabel='v command (m/s)',ylim=(-.24,.24))
        axes[i,3].set(xlabel='Time (s)',ylabel='omega command (rad/s)',ylim=(-3.,3.))
        for ax in axes[i]:ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('B/O/A '+phase+' batch — first listed run per cell, not a statistical ranking')
    fig.savefig(output/'three_group_comparison.png',dpi=180);fig.savefig(output/'three_group_comparison.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['development','formal'],default='development')
    p.add_argument('--output',required=True,type=Path);p.add_argument('--manifest',type=Path)
    args=p.parse_args();output=args.output.resolve();sealed=seal_configuration()
    if args.phase=='formal':
        if args.manifest is None:raise ValueError('Formal phase requires sealed development manifest')
        manifest=json.loads(args.manifest.read_text())
        if not manifest.get('ready_for_formal') or manifest['configuration']!=sealed:
            raise RuntimeError('Formal source/configuration differs from the qualified sealed configuration')
    cases=development_plan() if args.phase=='development' else formal_plan()
    for process in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',process],stdout=subprocess.DEVNULL).returncode==0:
            raise RuntimeError('Existing '+process+'; no user processes stopped')
    if (output/'pre_registration.json').exists():raise FileExistsError('Existing batch; choose a new directory')
    output.mkdir(parents=True,exist_ok=True)
    registration=dict(phase=args.phase,cases=cases,configuration=sealed,configuration_sha256=config_digest(sealed),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        policy='No tuning within batch. Keep all algorithm outcomes. Infrastructure/profile/model/data errors stop.',
        ready_for_formal=False)
    (output/'pre_registration.json').write_text(json.dumps(registration,indent=2))
    if args.phase=='development':
        (output/'formal_candidate_manifest.json').write_text(json.dumps(dict(registration,phase='formal',cases=formal_plan()),indent=2))
    env=os.environ.copy();env.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    completed=[]
    try:
        for case in cases:
            g=GROUPS[case['group']];directory=output/case['case']
            command=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),
                '--single-comparison-profile',g['profile'],'--single-comparison-runtime','worker',
                '--backup-increment-boundaries','--robots','1','--duration','40','--scenario',case['scenario'],
                '--gazebo-seed',str(case['seed']),'--wall-timeout','300','--output',str(directory)]
            if g['reference']:command.append('--reference-control-core')
            if source_hashes()!=sealed['source_sha256']:raise RuntimeError('Locked source changed during batch')
            print('START',case['case'],flush=True)
            with (output/(case['case']+'.log')).open('x') as f:
                run=subprocess.run(command,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
            if not (directory/'evaluation.json').exists():raise RuntimeError('No evaluation retained: '+case['case'])
            result=json.loads((directory/'evaluation.json').read_text())
            print('FINISH',case['case'],'exit',run.returncode,'motion_passed',result.get('passed'),'failure',result.get('failure'),flush=True)
            if result.get('failure') or not result.get('robot_statistics') or not result.get('single_comparison',{}).get('passed'):
                raise RuntimeError('Infrastructure/completion/profile error retained')
            for name,func in [('first_step_audit.json',audit),('worker_model_audit.json',audit_worker),('boundary_mode_audit.json',lambda d:audit_boundary_mode(d,True))]:
                checked=func(directory);(directory/name).write_text(json.dumps(checked,indent=2))
                if not checked['passed']:raise RuntimeError('Audit failed: '+name)
            assert audit_metrics(directory)['passed']
            group=audit_group(directory,case,sealed);(directory/'three_group_identity_audit.json').write_text(json.dumps(group,indent=2))
            completed.append(case['case'])
    finally:
        summary=output_summary(output,cases,args.phase)
        (output/'batch_status.json').write_text(json.dumps(dict(completed=completed,planned=len(cases),all_data_checks_passed=len(completed)==len(cases)),indent=2))
    if args.phase=='development' and len(completed)==6:
        formal=dict(registration,phase='formal',cases=formal_plan(),ready_for_formal=True,development_cases_completed=completed,
                    note='Readiness means method/model/data preflight, not every algorithm passing the motion task')
        (output/'formal_manifest.json').write_text(json.dumps(formal,indent=2))
        print('FORMAL MANIFEST READY: 30 fixed repetitions; not executed in development phase',flush=True)


if __name__=='__main__':main()
