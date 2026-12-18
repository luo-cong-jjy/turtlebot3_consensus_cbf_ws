#!/usr/bin/env python3
"""Whole-run drift and frozen-input soft-gate counterfactual; no new simulation."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from mpc_dcbf_cached_solver import spatial_activation_measurement,validate_formation_intent
from mpc_dcbf_compact_distance import intent_distance_context,intent_request_relevance


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--threshold',type=float,default=.06);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    m=json.loads((a.directory/'run_manifest.json').read_text());e=json.loads((a.directory/'evaluation.json').read_text());f=json.loads((a.directory/'full_run_report.json').read_text());assert e['completed'] and m['duration']==180.
    z=np.load(a.directory/'comparison_arrays.npz');t=z['time'];delta=z['positions']-z['targets'];center=delta.mean(0);shape=delta-center[None]
    phases=[]
    for phase in m['full_standard_rule']['phases']:
        mask=(t>=phase['start'])&(t<phase['end'] if phase['end']<180 else t<=phase['end'])
        phases.append(dict(phase,mean_centroid_error=float(np.linalg.norm(center[mask],axis=1).mean()),maximum_centroid_error=float(np.linalg.norm(center[mask],axis=1).max()),shape_rms=float(np.sqrt(np.sum(shape[:,mask]**2,axis=-1).mean()))))
    counts=dict(adopted_peer_demands=0,rejected_even_with_release_hysteresis=0,retained=0)
    activation=dict(stride=5,checked=0,old_triggered=0,new_triggered=0,old_log_matches=0);examples=[];seen=set()
    for i in range(5):
        with (a.directory/('tb3_'+str(i)+'_solver_trace.jsonl')).open() as stream:
            for line in stream:
                event=json.loads(line);worker=event['manager'].get('local_worker',{});w=worker.get('record',{});s=w.get('input_snapshot');sequence=worker.get('sequence')
                if not s or (i,sequence) in seen:continue
                seen.add((i,sequence));state=np.array(s['state']);goals=np.array(s['goals']);cfg=s['config'];previous=np.array(s['previous']);obs=s['obstacles']
                summary=w.get('formation_intent',{});sources=summary.get('peer_sources',[]);peers=[o for o in obs if o.get('peer')]
                if summary.get('adopted_reference') and sources and np.linalg.norm(goals[1,:2]-goals[0,:2])>1e-7:
                    now=max(o.get('coordination_stamp',0.) for o in peers);context=intent_distance_context(state,goals,peers,previous,now,cfg)
                    for o in peers:
                        owner=int(o['name'].split('_')[-1]);packet=o.get('formation_intent')
                        if owner not in sources or packet is None or not validate_formation_intent(packet,now)[0]:continue
                        risk=intent_request_relevance(o,packet,goals,context,cfg,True)
                        counts['adopted_peer_demands']+=1;counts['retained' if risk['accepted'] else 'rejected_even_with_release_hysteresis']+=1
                        if not risk['accepted'] and len(examples)<12:examples.append(dict(robot=i,time=event['trajectory_time'],source=o['name'],**risk))
                old_gate=w.get('spatial_pass',{}).get('activation')
                if sequence is not None and int(sequence)%5==0 and old_gate and old_gate.get('current_min_h') is not None:
                    memory=dict(progress_previous=previous,progress_bounds=s['bounds'])
                    old=spatial_activation_measurement(state,goals,obs,cfg,memory)
                    new=spatial_activation_measurement(state,goals,obs,dict(cfg,spatial_activation_metric='euclidean',spatial_activation_threshold=a.threshold),memory)
                    activation['checked']+=1;activation['old_triggered']+=bool(old['triggered']);activation['new_triggered']+=bool(new['triggered']);activation['old_log_matches']+=old['triggered']==old_gate['triggered']
    report=dict(source=str(a.directory.resolve()),source_commit=m['source_commit'],whole_run_error=f['whole_run_error'],phases=phases,peer_demands=counts,candidate_trigger_threshold=a.threshold,trigger_counterfactual=activation,rejected_examples=examples,
        formation_geometry=dict(radius=.4,adjacent_center_distance=float(2*.4*np.sin(np.pi/5)),peer_prior=.16,ego_margin=.12,unchanged_minimum_circle_center_gap=.28,new_coordination_trigger_center_equivalent=.32),
        original_baseline_code=dict(path='scripts/tb3_controller_node.py',safe_distance=.37,force_distance=.42,default_formation_radius=.5,meaning='nearest sensed obstacle point to next reference point; not CBF h'),
        limits='Counterfactual gates on recorded old states/demands, not a new closed loop or percentage improvement. All current hard constraints remain. New trigger uses Euclidean gap OUTSIDE the original inflated ellipse.')
    (a.output/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,constrained_layout=True)
    axes[0].plot(t,np.linalg.norm(center,axis=1),lw=1.2,label='Formation-centroid nominal error')
    axes[1].plot(t,np.sqrt(np.mean(np.sum(shape**2,axis=-1),axis=0)),lw=1.2,label='Formation shape RMS error')
    for ax in axes:
        for event in (30,85,150):ax.axvline(event,ls=':',color='.5',lw=.8)
        ax.grid(alpha=.2);ax.legend();ax.set_ylabel('Error (m)')
    axes[1].set_xlabel('Logical time (s)');fig.savefig(a.output/'whole_run_centroid_and_shape.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(peer_demands=counts,triggers=activation),indent=2))


if __name__=='__main__':main()
