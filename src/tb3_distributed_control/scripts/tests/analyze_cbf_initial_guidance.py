#!/usr/bin/env python3
"""Reproduce initial focus diagnosis and compare short development runs."""
import argparse,json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from mpc_dcbf_cached_solver import spatial_activation_measurement


def first_trigger(path):
    with (path/'tb3_0_solver_trace.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line);w=r['manager'].get('local_worker',{}).get('record',{});a=w.get('spatial_pass',{})
            if a.get('mode')=='side_shift_hold':break
        else:raise ValueError('No original first side shift')
    s=r['manager']['input_snapshot'];cfg=s['config'];x=np.array(s['state']);g=np.array(s['goals'])
    memory=dict(progress_previous=np.array(s['previous']),progress_bounds=s['bounds']);risks=[]
    for obs in s['obstacles']:
        if obs['name']=='inactive' or obs.get('peer'):continue
        gate=spatial_activation_measurement(x,g,[obs],cfg,memory)
        risks.append(dict(name=obs['name'],center=obs['center'],distance_minus_major_axis=float(np.linalg.norm(x[:2]-obs['center'])-obs['a']),current_h=gate['current_min_h'],predicted_h=gate['predicted_min_h'],triggered=gate['triggered']))
    return dict(time=r['trajectory_time'],selected=a['obstacle'],risks=risks,nominal_max_speed=float(np.linalg.norm(np.diff(g[:,:2],axis=0)/cfg['dt'],axis=1).max()))


def trace_summary(path):
    out={}
    for i in range(5):
        first=None;warm=None;orphans=[];checked=0
        with (path/('tb3_'+str(i)+'_solver_trace.jsonl')).open() as stream:
            for line in stream:
                r=json.loads(line)
                if r['trajectory_time']>15:break
                w=r['manager'].get('local_worker',{}).get('record',{});a=w.get('spatial_pass',{});packet=w.get('intent_proposal')
                if a.get('mode')=='reference_startup':warm=r['trajectory_time']
                if first is None and a.get('mode') in ('side_shift_hold','return'):first=r['trajectory_time']
                if packet and a.get('mode') in ('nominal_preview_clear','activation_model_clear','activation_inactive'):
                    checked+=1
                    if packet[6]==1:orphans.append(dict(time=r['trajectory_time'],mode=a['mode'],target=packet[11]))
        out[str(i)]=dict(first_spatial_shift=first,last_startup_mode=warm,clear_mode_packets_checked=checked,outbound_packets_while_clear=orphans)
    return out


def metrics(path):
    z=np.load(path/'comparison_arrays.npz');t=z['time'];err=z['error'];out={}
    for lo,hi in ((0,3),(0,5),(5,15),(0,15)):
        mask=(t>=lo)&(t<=hi)
        if not mask.any():raise ValueError('Missing time window')
        out[str(lo)+'_'+str(hi)]=dict(mean_error=float(err[:,mask].mean()),maximum_error=float(err[:,mask].max()),samples=int(mask.sum()))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--before',type=Path,required=True);p.add_argument('--fixed',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    for path in (a.before,a.fixed):
        e=json.loads((path/'evaluation.json').read_text());assert e['completed'] and e['metrics_available']
    before=json.loads((a.before/'run_manifest.json').read_text());after=json.loads((a.fixed/'run_manifest.json').read_text());assert before['scene_profile']==after['scene_profile'] and before['seed']==after['seed']
    out=dict(before_commit=before['source_commit'],fixed_commit=after['source_commit'],first_trigger=first_trigger(a.before),metrics=dict(before=metrics(a.before),fixed=metrics(a.fixed)),traces=dict(before=trace_summary(a.before),fixed=trace_summary(a.fixed)),scope='One development prefix versus a new 15s run, not identical per-frame noise or statistical causality. No full eight-scene qualification.')
    (a.output/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,label,path in zip(axes,('Before','Fixed initial logic'),(a.before,a.fixed)):
        z=np.load(path/'comparison_arrays.npz');mask=(z['time']>=0)&(z['time']<=15)
        for i in range(5):
            q=z['positions'][i,mask];target=z['targets'][i,mask]
            ax.plot(target[:,0],target[:,1],'--',lw=.7,color=colors[i],alpha=.45)
            ax.plot(q[:,0],q[:,1],lw=1.3,color=colors[i],label='Robot '+str(i+1))
        ax.set(title=label+' (0-15 s)',xlabel='x (m)',ylabel='y (m)',xlim=(.0,3.5),ylim=(-.6,1.9));ax.set_aspect('equal');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.savefig(a.output/'initial_trajectory_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,constrained_layout=True)
    for ax,label,path in zip(axes,('Before','Fixed initial logic'),(a.before,a.fixed)):
        z=np.load(path/'comparison_arrays.npz');mask=(z['time']>=0)&(z['time']<=15)
        for i in range(5):ax.plot(z['time'][mask],z['error'][i,mask],lw=1.1,color=colors[i])
        ax.set(title=label,ylabel='Nominal position error (m)',ylim=(0,1.));ax.grid(alpha=.2)
    axes[-1].set_xlabel('Logical time (s)');fig.savefig(a.output/'initial_error_comparison.png',dpi=180);plt.close(fig)
    print(json.dumps(out['metrics'],indent=2))


if __name__=='__main__':main()
