#!/usr/bin/env python3
"""Common offline evaluation for eight-scene development; no controller input."""
import argparse,csv,json,sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path.insert(0,str(P/'scripts'))
from cbf_baseline_scene import actor_motion


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def analyze(directory):
    meta=json.loads((directory/'run_manifest.json').read_text());e=json.loads((directory/'evaluation.json').read_text())
    assert e['completed'] and e['metrics_available'] and e['failure'] is None
    z=np.load(directory/'comparison_arrays.npz');t=z['time'];positions=z['positions']
    truth=read_csv(directory/'world_truth.csv');truth=[r for r in truth if float(r['ros_time'])>=float(truth[0]['ros_time'])]
    # Use retained actor prescription timestamps to recover the exact shared epoch.
    prescribed=read_csv(directory/'eight_actor_prescription.csv')
    started=[r for r in prescribed if float(r['time'])>0]
    epoch=np.median([float(r['ros_time'])-float(r['time']) for r in started])
    truth=[r for r in truth if 0<=float(r['ros_time'])-epoch<=meta['duration']]
    phase=[]
    for k,a in enumerate(meta['scene_profile']['actors']):
        times=np.array([float(r['ros_time'])-epoch for r in truth]);wanted,_=actor_motion(a,times)
        actual=np.array([[float(r['ax'+str(k)]),float(r['ay'+str(k)])] for r in truth])
        phase.append(float(np.linalg.norm(actual-wanted,axis=1).max()))
    stats={}
    for i in range(5):
        r=e['robots'][str(i)];c=read_csv(directory/('command_'+str(i)+'.csv'))
        c=[row for row in c if 0<=float(row['ros_time'])-epoch<=meta['duration']]
        stamp=np.array([float(r['ros_time'])-epoch for r in c]);v=np.array([float(r['v']) for r in c]);w=np.array([float(r['w']) for r in c])
        begin=None;stop_total=0.;longest=0.
        for j in range(1,len(stamp)):
            if stamp[j-1]<5:continue
            span=max(0.,stamp[j]-stamp[j-1])
            if abs(v[j-1])<.02:
                if begin is None:begin=stamp[j-1]
                stop_total+=span;longest=max(longest,stamp[j]-begin)
            else:begin=None
        rows=read_csv(directory/('tb3_'+str(i)+'.csv')) if meta['method']=='ours' else read_csv(directory/('history_'+str(i)+'.csv'))
        if meta['method']=='ours':
            computation=[float(q['command_wall_ms']) for q in rows if q.get('command_wall_ms')]
            faults=dict(Counter(q.get('status','') for q in rows))
            metric_label='foreground_callback_wall_ms (background solve separate)'
        else:
            computation=[float(q['computation_time'])*1000 for q in rows]
            faults=None;metric_label='baseline internal algorithm simulated-time ms; not comparable to foreground wall time'
        stats[str(i)]=dict(mean_position_error=r['mean_position_error'],final_position_error=r['final_position_error'],max_position_error=r['max_position_error'],min_dynamic_proxy_gap=min(a['minimum_proxy_surface_gap'] for a in r['actors'].values()),min_static_proxy_gap=r['minimum_static_proxy_gap'],command_near_stop_seconds_after_5s=stop_total,longest_command_near_stop_after_5s=longest,minimum_one_second_motion=r['minimum_one_second_motion'],v_peak=float(abs(v).max()),w_peak=float(abs(w).max()),v_total_variation=float(abs(np.diff(v)).sum()),w_total_variation=float(abs(np.diff(w)).sum()),computation_p95_ms=float(np.percentile(computation,95)) if computation else None,computation_scope=metric_label,status_counts=faults)
    return dict(method=meta['method'],commit=meta['source_commit'],duration=meta['duration'],seed=meta['seed'],robots=stats,minimum_peer_proxy_gap=e['minimum_peer_proxy_gap'],maximum_final_relative_error=e['maximum_final_relative_error'],maximum_actor_phase_position_errors=phase,phase_position_check_passed=max(phase)<.03,limits='One development run per group. Sampled circular proxies, no physical collision or statistical superiority claim. Timing metrics have different scopes.')


def static_plot(ax):
    from matplotlib.patches import Circle,Rectangle
    from matplotlib.transforms import Affine2D
    root=ET.parse(P/'worlds/consensus_obstacle_1.world').getroot().find('world')
    for m in root.findall('model'):
        if m.get('name')!='obstacles':continue
        for link in m.findall('link'):
            pose=np.array([float(x) for x in link.findtext('pose').split()]);xy=pose[:2]
            for c in link.findall('collision'):
                r=c.findtext('geometry/cylinder/radius');size=c.findtext('geometry/box/size')
                if r is not None:ax.add_patch(Circle(xy,float(r),color='.4'))
                elif size is not None:
                    w,h=map(float,size.split()[:2]);patch=Rectangle(xy-[w/2,h/2],w,h,color='.4');patch.set_transform(Affine2D().rotate_around(*xy,pose[5])+ax.transData);ax.add_patch(patch)
    ax.add_patch(Rectangle((-4.085,-4.015),8.2,8.2,fill=False,color='black'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--ours',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifests=[json.loads((d/'run_manifest.json').read_text()) for d in (a.baseline,a.ours)]
    assert manifests[0]['scene_profile']==manifests[1]['scene_profile']
    assert manifests[0]['duration']==manifests[1]['duration']==180.
    assert manifests[0]['seed']==manifests[1]['seed']
    results={key:analyze(d) for key,d in (('baseline',a.baseline),('ours',a.ours))}
    (a.output/'summary.json').write_text(json.dumps(dict(results=results,development_only=True,scene_parameters_equal=True),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
    fig,axes=plt.subplots(1,2,figsize=(13,6),constrained_layout=True)
    for ax,key,d in zip(axes,('baseline','ours'),(a.baseline,a.ours)):
        z=np.load(d/'comparison_arrays.npz');static_plot(ax)
        meta=json.loads((d/'run_manifest.json').read_text())
        leader=z['targets'][0]-[.4,0];ax.plot(leader[:,0],leader[:,1],'k--',lw=1,label='Original leader')
        for i in range(5):ax.plot(z['positions'][i,:,0],z['positions'][i,:,1],color=colors[i],lw=1.1,label='Robot '+str(i+1))
        for k,b in enumerate(meta['scene_profile']['actors']):
            q=np.array([b['initial'],b['final']]);ax.plot(q[:,0],q[:,1],':',color='.3',lw=1.2);ax.text(*b['center'],'O'+str(k+1),fontsize=8)
        ax.set(title=key+' (development)',xlabel='x (m)',ylabel='y (m)',xlim=(-4.3,4.4),ylim=(-4.3,4.4));ax.set_aspect('equal');ax.grid(alpha=.15)
    axes[1].legend(fontsize=7,loc='upper left');fig.savefig(a.output/'trajectory_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,constrained_layout=True)
    for ax,key,d in zip(axes,('baseline','ours'),(a.baseline,a.ours)):
        z=np.load(d/'comparison_arrays.npz')
        for i in range(5):ax.plot(z['time'],z['error'][i],color=colors[i],lw=1.1,label='Robot '+str(i+1))
        ax.set(title=key,ylabel='Position error (m)');ax.grid(alpha=.2)
        for event in (30,85,150):ax.axvline(event,color='.5',ls=':',lw=.8)
    axes[-1].set_xlabel('Logical time (s)');axes[0].legend(fontsize=7,ncol=5);fig.savefig(a.output/'position_error_comparison.png',dpi=180);plt.close(fig)
    print(json.dumps({key:dict(min_peer=v['minimum_peer_proxy_gap'],max_final_pair_error=v['maximum_final_relative_error'],phase_ok=v['phase_position_check_passed']) for key,v in results.items()},indent=2))


if __name__=='__main__':main()
