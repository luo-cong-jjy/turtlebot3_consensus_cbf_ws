#!/usr/bin/env python3
"""Summarise and plot diagnostic contexts; not causal delay attribution."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'nominal_band':'#d9ead3','local_before_qualified_return':'#e69f00',
 'coordinated_outward_support':'#cc79a7','coordinated_hold':'#8e44ad',
 'return_reference':'#56b4e9','near_nominal_reference':'#009e73','other_reference':'#999999','unresolved':'#444444'}
LABELS={'nominal_band':'Within nominal lateral band','local_before_qualified_return':'Before recorded qualified local return',
 'coordinated_outward_support':'Outward support envelope','coordinated_hold':'Coordinated hold',
 'return_reference':'Return reference active','near_nominal_reference':'Near nominal reference residual',
 'other_reference':'Other reference','unresolved':'Unresolved/timing gap'}


def build(results,output,source_manifest=None):
    results=Path(results);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reports={p.parent.name:json.loads(p.read_text()) for p in sorted(results.glob('*/summary.json'))};assert len(reports)==7
    total=defaultdict(float);sub=defaultdict(float);residual=[];robot_rows=[];chains=defaultdict(float)
    if source_manifest is None:
        suffix=Path('阶段成果归档/2026-12-08_回归曲率前馈验证/保护清单.json')
        source_manifest=next((parent/suffix for parent in [results.resolve(),*results.resolve().parents] if (parent/suffix).exists()),None)
        if source_manifest is None:raise FileNotFoundError('Specify --source-manifest from the protected input phase')
    manifest=json.loads(Path(source_manifest).read_text())['files']
    matched=0
    for case,r in reports.items():
        assert r['maximum_decomposition_residual']<1e-10 and r['maximum_plan_metric_difference']<1e-9
        for file,sha in r['input_sha256'].items():
            suffix=case+'/'+Path(file).name
            assert manifest['全部验证/'+suffix]['sha256']==sha,(case,file);matched+=1
        for robot,v in r['robots'].items():
            assert abs(v['accounted_window_seconds']-35)<1e-6
            for k,t in v['duration_seconds'].items():total[k]+=t
            for k,t in v['subduration_seconds'].items():sub[k]+=t
            rows=list(csv.DictReader((results/case/'intervals.csv').open()));specific=[x for x in rows if x['robot']==robot]
            outside=[float(x['actual_pose_time']) for x in specific if x.get('lateral_offset') and abs(float(x['lateral_offset']))>.035]
            robot_rows.append(dict(case=case,robot=int(robot),motion_passed=r['original_motion_passed'],first_recorded_outside=min(outside) if outside else None,last_recorded_outside=max(outside) if outside else None,**v['duration_seconds'],support_with_local_witness=v['subduration_seconds'].get('hold_local_witness',0.),gate_closed=v['subduration_seconds'].get('gate_closed',0.)))
            for x in specific:
                if x.get('actual_minus_model'):residual.append({k:float(x[k]) for k in ['actual_minus_model','model_minus_plan','plan_minus_auxiliary','seconds']})
        for c in json.loads((results/case/'support_chains.json').read_text()):
            if c['receiver_has_local_witness']:chains[(c['source_local_mode'],c['source_gate_eligible'],c['source_return_qualified'])]+=c['seconds']
    known=1225-total['nominal_band']-total['unresolved'];assert abs(sum(total.values())-1225)<1e-6
    summary=dict(cases=len(reports),robots=len(robot_rows),total_robot_seconds=1225,known_outside_robot_seconds=known,duration_robot_seconds=dict(total),subduration_robot_seconds=dict(sub),known_outside_percentages={k:100*t/known for k,t in total.items() if k not in ['nominal_band','unresolved']},input_files_matched_to_immutable_archive=matched,
        return_residual_samples=len(residual),return_residuals={k:dict(mean_abs=float(np.mean([abs(x[k]) for x in residual])),p95_abs=float(np.percentile([abs(x[k]) for x in residual],95))) for k in ['actual_minus_model','model_minus_plan','plan_minus_auxiliary']},ready_support_source_contexts=[dict(source_mode=k[0],source_gate_eligible=k[1],source_return_qualified=k[2],receiver_robot_seconds=t) for k,t in chains.items()],maximum_identity_error=max(r['maximum_decomposition_residual'] for r in reports.values()),maximum_plan_metric_difference=max(r['maximum_plan_metric_difference'] for r in reports.values()),
        scope='Seven historical runs, five enabled and two disabled including the failed control. Context durations, NOT causal necessity or obstacle infeasibility. One-tick nominal model residuals do not certify entire-horizon tracking; repeated samples not independent. Unknown duration retained. Source root paths may be restored from immutable archives.')
    (output/'aggregate.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    with (output/'per_robot_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(robot_rows[0]));w.writeheader();w.writerows(robot_rows)
    case='V2_r016_over211';rows=list(csv.DictReader((results/case/'intervals.csv').open()))
    fig,ax=plt.subplots(figsize=(12,4.3),constrained_layout=True)
    for robot in range(5):
        for r in rows:
            if int(r['robot'])==robot:ax.broken_barh([(float(r['time']),float(r['seconds']))],(robot-.35,.7),facecolors=COLORS[r['category']],edgecolors='none')
    from matplotlib.patches import Patch
    ax.set_xlim(4,39);ax.set_yticks(range(5));ax.set_yticklabels([f'Robot {i}' for i in range(5)]);ax.invert_yaxis();ax.set_xlabel('Task time (s), interval end-pose diagnostic');ax.set_title('Enabled overtaking 211: observed lateral return contexts (band +/-0.035 m)')
    ax.legend(handles=[Patch(color=COLORS[k],label=LABELS[k]) for k in COLORS],fontsize=7,ncol=2,loc='upper left',bbox_to_anchor=(1,1));fig.savefig(output/'return_context_timeline.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True);cases=list(reports);bottom=np.zeros(len(cases))
    keys=[k for k in COLORS if k!='nominal_band']
    for key in keys:
        values=np.array([sum(v['duration_seconds'].get(key,0.) for v in reports[c]['robots'].values())/5 for c in cases])
        ax.barh(np.arange(len(cases)),values,left=bottom,color=COLORS[key],label=LABELS[key]);bottom+=values
    ax.set_yticks(range(len(cases)));ax.set_yticklabels([c.replace('V2_r016_','') for c in cases]);ax.invert_yaxis();ax.set_xlabel('Context seconds per robot (unknown shown separately; 35 s window)');ax.set_title('All seven historical runs: context occupancy, not causal delay');ax.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));fig.savefig(output/'return_context_all_cases.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True,constrained_layout=True)
    for robot,color in [(1,'#0072b2'),(2,'#d55e00'),(4,'#009e73')]:
        rr=[r for r in rows if int(r['robot'])==robot and r.get('actual_minus_model')]
        t=np.array([float(r['actual_pose_time']) for r in rr]);exec_err=np.array([float(r['actual_minus_model']) for r in rr]);aux=np.array([float(r['actual_y'])-float(r['auxiliary_y']) for r in rr])
        axs[0].plot(t,aux,'o',ms=3,color=color,label=f'Robot {robot}');axs[1].plot(t,exec_err,'o',ms=3,color=color)
    for ax in axs:ax.axhline(.035,color='.5',ls='--',lw=1);ax.axhline(-.035,color='.5',ls='--',lw=1);ax.grid(alpha=.2)
    axs[0].set_ylabel('Actual - auxiliary y (m)');axs[0].legend();axs[1].set_ylabel('Actual - nominal-model y (m)');axs[1].set_xlabel('Pose evaluation time (s)');axs[0].set_title('Ongoing return intervals only: reference deviation versus one-step model residual')
    fig.savefig(output/'return_residual_layers.png',dpi=180);plt.close(fig)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--output',required=True);p.add_argument('--source-manifest');a=p.parse_args();r=build(a.results,a.output,a.source_manifest);print(json.dumps(r,indent=2))
