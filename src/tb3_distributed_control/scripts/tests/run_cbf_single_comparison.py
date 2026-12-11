#!/usr/bin/env python3
"""Six predeclared Gazebo pilots, sequential and independently archived.

The three variants share the auxiliary-variable MPC. They isolate prediction
and local guidance; none is a full reproduction of an external paper.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from cbf_single_comparison import METHODS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LABELS = dict(current_position='Frozen-position DCBF', cv_dcbf='CV DCBF',
              cv_spatial='CV DCBF + spatial guidance')


def plan():
    # Reversed order across scenes; all seeds are development data, not unseen.
    return [dict(scenario=scene, seed=seed, method=method,
                 case=scene + '_' + method + '_' + str(seed))
            for scene, seed, methods in [
                ('active_head_on', 733, reversed(METHODS)),
                ('active_oblique_crossing', 211, METHODS)]
            for method in methods]


def summarize(output,cases=None):
    import numpy as np
    rows=[]
    cases=plan() if cases is None else cases
    for case in cases:
        directory=output/case['case'];file=directory/'evaluation.json'
        if not file.exists():
            rows.append(dict(case, completed=False));continue
        result=json.loads(file.read_text());motion=result.get('active_motion', {})
        stats=result.get('robot_statistics', {}).get('0', {})
        item=dict(case, completed=bool(stats) and (directory/'RESULTS_SAVED').exists(),
                  passed=result.get('passed', False), failure=result.get('failure'),
                  base_passed=result.get('base_passed'),
                  profile_passed=result.get('single_comparison', {}).get('passed', False),
                  failed_checks=motion.get('failed_checks', []),
                  minimum_rolling_speed=motion.get('minimum_rolling_speed'),
                  total_standstill_seconds=motion.get('total_standstill_seconds'),
                  longest_standstill_seconds=motion.get('longest_standstill_seconds'),
                  final_position_error=motion.get('final_position_error'),
                  proxy_clearance_min=motion.get('linear_swept_proxy_clearance_min'),
                  fault_stop_count=motion.get('fault_stop_count'),
                  timing_p95_ms=stats.get('timing_p95_ms'), timing_max_ms=stats.get('timing_max_ms'))
        data=directory/'tb3_0.csv'
        if data.exists():
            with data.open() as stream: samples=list(csv.DictReader(stream))
            t=np.array([float(r['evaluation_time']) for r in samples])
            delta=np.diff(t);valid=(delta>0)&(delta<=.15)
            ex=np.array([float(r['consensus_error_x']) for r in samples])
            ey=np.array([float(r['consensus_error_y']) for r in samples])
            window=(t>=0)&(t<=40)&np.isfinite(ex)&np.isfinite(ey)
            if window.any():
                item.update(position_rmse=float(np.sqrt(np.mean(ex[window]**2+ey[window]**2))),
                            peak_lateral_error=float(np.max(np.abs(ey[window]))))
            w=np.array([float(r['omega']) for r in samples])
            item['omega_total_variation']=float(np.abs(np.diff(w))[valid].sum())
            item['excluded_measurement_intervals']=int((~valid).sum())
        rows.append(item)
    summary=dict(cases=rows, interpretation=__doc__,
                 limitations=['One development run per scene/method; no statistical superiority claim',
                              'Closed-loop sensor inputs vary with robot motion',
                              'Shared auxiliary-variable MPC, not complete external methods',
                              'Safety proxy, continuous-motion acceptance and task recovery reported separately'])
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    plot(output,cases)
    return summary


def plot(output,cases=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    cases=plan() if cases is None else cases
    fig, axes=plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
    for i, scene in enumerate(('active_head_on','active_oblique_crossing')):
        plotted=0
        methods=METHODS+tuple(dict.fromkeys(c['method'] for c in cases if c['method'] not in METHODS))
        for j, method in enumerate(methods):
            case=next((c for c in cases if c['scenario']==scene and c['method']==method),None)
            if case is None:continue
            directory=output/case['case'];file=directory/'tb3_0.csv'
            if not file.exists():continue
            with file.open() as f: rows=list(csv.DictReader(f))
            if not rows:continue
            plotted+=1
            col=lambda name:np.array([float(r[name]) for r in rows])
            t=col('evaluation_time');selected=(t>=0)&(t<=40)
            color=f'C{j}';label=LABELS.get(method,method)
            axes[i,0].plot(col('x')[selected],col('y')[selected],label=label,color=color,lw=1.6)
            axes[i,1].plot(t[selected],col('consensus_error_y')[selected],color=color,label=label,lw=1.2)
            axes[i,2].plot(t[selected],col('v')[selected],color=color,label=label,lw=1.2)
        axes[i,0].axhline(0,color='.5',ls='--',lw=1,label='Nominal path')
        axes[i,0].set(xlabel='x (m)',ylabel='y (m)',title=scene.replace('active_','').replace('_',' '))
        axes[i,0].set_aspect('equal',adjustable='datalim')
        axes[i,1].set(xlabel='Time (s)',ylabel='Nominal lateral error (m)')
        axes[i,2].set(xlabel='Time (s)',ylabel='Linear velocity command (m/s)')
        axes[i,2].axhline(.22,color='.5',ls='--',lw=.8)
        axes[i,2].axhline(-.22,color='.5',ls='--',lw=.8)
        for ax in axes[i]:ax.grid(alpha=.25)
        if not plotted:
            for ax in axes[i]:
                ax.text(.5,.5,'Not run: pilot batch stopped',ha='center',va='center',
                        transform=ax.transAxes,color='.4')
    axes[0,0].legend(fontsize=8)
    title=('Reference control-core wiring (adapted)' if any(c['method']=='reference_mpc_dcbf' for c in cases)
           else 'Matched single-robot mechanism pilots (not external-paper reproductions)')
    fig.suptitle(title)
    fig.savefig(output/'comparison.png',dpi=180)
    fig.savefig(output/'comparison.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--summarize-only',action='store_true')
    args=p.parse_args();output=args.output.resolve()
    if args.summarize_only:
        summarize(output);return
    # Do not compete with the user's current real-time experiment.
    for process in ('gzserver','gzclient'):
        if subprocess.run(['pgrep','-x',process],stdout=subprocess.DEVNULL).returncode==0:
            raise RuntimeError('Existing '+process+' detected; finish that experiment first. No processes were stopped.')
    if (output/'pre_registration.json').exists():
        raise FileExistsError('Choose a new output directory; experiments are never overwritten')
    output.mkdir(parents=True,exist_ok=True)
    registration=dict(plan=plan(),scope=__doc__,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        policy='All six attempts kept. No online tuning or threshold changes. Failed safety or profile audit stops batch.',
        fixed=dict(duration=40,leader_speed=.12,body_radius_proxy=.13,actor_radius=.12,
                   horizon=10,dt=.1,v_bounds=[-.22,.22],delta_v=.06,delta_w=.5,
                   source_scenes='cbf_speed012_aligned_scenarios.yaml',
                   protocol='cbf_single_matched_protocol.yaml'))
    (output/'pre_registration.json').write_text(json.dumps(registration,indent=2))
    environment=os.environ.copy()
    environment.update(TURTLEBOT3_MODEL='burger',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for case in plan():
            directory=output/case['case']
            command=[sys.executable,'-u',str(HERE/'run_cbf_dynamic_gazebo.py'),
                     '--single-comparison-profile',case['method'],
                     '--robots','1','--duration','40','--scenario',case['scenario'],
                     '--gazebo-seed',str(case['seed']),'--wall-timeout','300',
                     '--output',str(directory)]
            print('START',case['case'],flush=True)
            with (output/(case['case']+'.log')).open('x') as stream:
                run=subprocess.run(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,cwd=REPO)
            evaluation=directory/'evaluation.json'
            if not evaluation.exists():raise RuntimeError('No evaluation: '+case['case'])
            result=json.loads(evaluation.read_text())
            print('FINISH',case['case'],'exit',run.returncode,'passed',result.get('passed'),
                  'failure',result.get('failure'),flush=True)
            if result.get('failure') or not result.get('robot_statistics'):
                raise RuntimeError('Infrastructure/completion failure retained: '+case['case'])
            if not result.get('single_comparison',{}).get('passed'):
                raise RuntimeError('Profile mismatch retained: '+case['case'])
            from audit_cbf_solver_inputs import audit
            checked=audit(directory)
            (directory/'first_step_audit.json').write_text(json.dumps(checked,indent=2))
            if not checked['passed']:raise RuntimeError('Selected model audit failed: '+case['case'])
            # A physical-proxy collision is not reclassified as a startup issue.
            if result.get('dynamic_clearance_min',-1)<=0:
                raise RuntimeError('Proxy collision retained, stop and diagnose: '+case['case'])
    finally:
        summarize(output)


if __name__=='__main__':main()
