#!/usr/bin/env python3
"""Common-truth review of V3 and both user-run teacher variants; no simulation."""
import argparse,csv,hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts/tests'),str(P/'scripts')]
from cbf_eight_full_run import command_motion,stat,profile
from analyze_cbf_eight_development import static_plot


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def intervals(t,mask):
    cuts=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [dict(start=float(t[a]),last=float(t[b-1]),sample_span=float(t[b-1]-t[a]),samples=int(b-a)) for a,b in zip(cuts[::2],cuts[1::2])]


def review(d):
    m=json.loads((d/'run_manifest.json').read_text());exit=json.loads((d/'exit_status.json').read_text());e=json.loads((d/'evaluation.json').read_text())
    assert exit['experiment_completed'] and exit['evaluation_duration']==180. and exit['raw_bag_closed']
    assert not any(exit[k] for k in ('failure','save_errors','analysis_errors','cleanup_errors'))
    assert m['duration']==180. and m['seed']==733 and not m['source_git_status']
    z=np.load(d/'comparison_arrays.npz');t=z['time'];error=z['error'];pos=z['positions'];target=z['targets']
    assert t[0]<.1 and t[-1]>179.8 and np.diff(t).max()<.2
    # Independently check the original analytic task and every stored error.
    leader=np.c_[.3+2.5*np.sin(t/15.),2.5*np.sin(t/30.)]
    offsets=.4*np.c_[np.cos(np.arange(5)*2*np.pi/5),np.sin(np.arange(5)*2*np.pi/5)]
    np.testing.assert_allclose(target,leader[None]+offsets[:,None],atol=1e-12)
    np.testing.assert_allclose(error,np.linalg.norm(pos-target,axis=-1),atol=1e-12)
    delta=pos-target;centroid=delta.mean(0);shape=delta-centroid[None]
    history=rows(d/'live/leader_history.csv');epoch=float(history[0]['ros_timestamp'])-float(history[0]['trajectory_time'])
    truth=rows(d/'world_truth.csv');stamps=np.array([float(r['ros_time'])-epoch for r in truth])
    # Reconstruct actor truth on the evaluator's SAME stored samples.
    mask=(stamps>=0)&(stamps<=180);truth=[r for r,ok in zip(truth,mask) if ok];stamps=stamps[mask]
    np.testing.assert_allclose(t,stamps,atol=1e-9)
    for i in range(5):np.testing.assert_array_equal(pos[i],np.array([[float(r['x'+str(i)]),float(r['y'+str(i)])] for r in truth]))
    actors=m['scene_profile']['actors'];robots={};raw_tables={};commands={}
    pairs=[]
    for i in range(5):
        table=rows(d/('tb3_'+str(i)+'.csv'));table=[r for r in table if 0<=float(r.get('evaluation_time',r['time']))<=180]
        raw_tables[i]=table;commands[i]=rows(d/('command_'+str(i)+'.csv'))
        gaps={}
        for k,a in enumerate(actors):
            xy=np.array([[float(r['ax'+str(k)]),float(r['ay'+str(k)])] for r in truth])
            g=np.linalg.norm(pos[i]-xy,axis=1)-.13-a['radius'];idx=int(np.argmin(g))
            gaps[a['name']]=dict(minimum=float(g[idx]),at=float(t[idx]),overlap_episodes=intervals(t,g<0),proxy_only=True)
        status=Counter(r['status'] for r in table);ft=np.array([float(r.get('evaluation_time',r['time'])) for r in table])
        fault=np.array([r['status']=='solver_failed_stop' for r in table]);episodes=sorted(intervals(ft,fault),key=lambda q:q['sample_span'],reverse=True)
        speeds=np.array([float(r['v']) for r in table]);turns=np.array([float(r['omega']) for r in table]);control=np.array([float(r['command_wall_ms']) for r in table])
        robots[str(i)]=dict(mean_error=float(error[i].mean()),time_weighted_error=float(np.trapz(error[i],t)/(t[-1]-t[0])),maximum_error=float(error[i].max()),final_error=float(error[i,-1]),last_three_seconds_mean=float(error[i,t>=177].mean()),
            statuses=dict(status),fault_episodes=episodes[:8],command_motion=command_motion(commands[i],epoch,0.,180.),
            command_wall_ms=stat(control),foreground_over_100ms=int((control>100).sum()),
            v_increment_max=float(abs(np.diff(speeds)).max()),omega_increment_max=float(abs(np.diff(turns)).max()),
            dynamics=gaps,minimum_static_proxy_gap=e['robots'][str(i)]['minimum_static_proxy_gap'],minimum_wall_proxy_gap=e['robots'][str(i)]['minimum_wall_proxy_gap'],
            final_position=pos[i,-1].tolist(),final_target=target[i,-1].tolist())
    for i in range(5):
        for j in range(i+1,5):
            g=np.linalg.norm(pos[i]-pos[j],axis=1)-.26;k=int(np.argmin(g))
            pairs.append(dict(robots=[i,j],minimum=float(g[k]),at=float(t[k]),overlap_episodes=intervals(t,g<0)))
    phases=[]
    for phase in profile()['phases']:
        lo,hi=phase['start'],phase['end'];mask=(t>=lo)&(t<hi if hi<180 else t<=hi)
        item=dict(phase,mean_error=float(error[:,mask].mean()),maximum_error=float(error[:,mask].max()),centroid_mean=float(np.linalg.norm(centroid[mask],axis=1).mean()),shape_rms=float(np.sqrt(np.mean(np.sum(shape[:,mask]**2,axis=-1)))),robots={})
        for i in range(5):
            table=[r for r in raw_tables[i] if lo<=float(r.get('evaluation_time',r['time']))<(hi if hi<180 else hi+1e-9)]
            item['robots'][str(i)]=dict(mean_error=float(error[i,mask].mean()),statuses=dict(Counter(r['status'] for r in table)),command_motion=command_motion(commands[i],epoch,lo,hi))
        phases.append(item)
    geometry={}
    data=rows(d/'geometry_estimates.csv')
    for lo,hi in [(0,20),(20,75),(75,140),(140,180)]:
        subset=[r for r in data if r['kind']=='static' and lo<=float(r['ros_time'])-epoch<=hi]
        geometry[str(lo)+'_'+str(hi)]=dict(rows=len(subset),raw_major=stat([float(r['raw_a']) for r in subset]),effective_major=stat([float(r['effective_a']) for r in subset]),point_count=stat([float(r['point_count']) for r in subset]))
    report=dict(directory=str(d.resolve()),source_commit=m['source_commit'],method=m['method'],identity=m['controller_identity'],coverage=dict(first=float(t[0]),last=float(t[-1]),samples=len(t)),
        whole_run=dict(sample_mean=float(error.mean()),time_weighted_mean=float(np.mean(np.trapz(error,t,axis=1)/(t[-1]-t[0]))),maximum=float(error.max()),final_mean=float(error[:,-1].mean()),maximum_final_relative_error=e['maximum_final_relative_error']),
        minimum_peer_proxy_gap=e['minimum_peer_proxy_gap'],minimum_external_proxy_gap=min(v['minimum'] for r in robots.values() for v in r['dynamics'].values()),minimum_wall_proxy_gap=min(r['minimum_wall_proxy_gap'] for r in robots.values()),robots=robots,peer_pairs=pairs,phases=phases,geometry_population_statistics=geometry,
        limits='Full 0-180s coverage; circular proxies are not contact measurements. Geometry rows are a changing population of shapes/IDs/viewpoints, not matched object-size estimates. One run per mode, no statistical/sole-cause claim.')
    return report,z,m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v3',type=Path,required=True);p.add_argument('--accumulated',type=Path,required=True);p.add_argument('--per-scan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    results={};arrays={};manifests={}
    for name,d in [('v3',a.v3),('teacher_accumulated',a.accumulated),('teacher_per_scan',a.per_scan)]:
        results[name],arrays[name],manifests[name]=review(d)
        print(name,json.dumps(results[name]['whole_run']),flush=True)
    assert manifests['v3']['scene_profile']==manifests['teacher_accumulated']['scene_profile']==manifests['teacher_per_scan']['scene_profile']
    assert manifests['teacher_accumulated']['files']==manifests['teacher_per_scan']['files']
    pa=json.loads((a.accumulated/'actual_params.json').read_text());pb=json.loads((a.per_scan/'actual_params.json').read_text())
    for values in (pa,pb):assert values['results']=={values['run_id']:{'directory':values['output_dir']}}
    param_diff={k:[pa.get(k),pb.get(k)] for k in set(pa)|set(pb) if pa.get(k)!=pb.get(k) and k not in ['output_dir','run_id','results']}
    assert not param_diff,param_diff
    report=dict(results=results,teacher_global_semantic_parameter_differences=param_diff,teacher_private_accumulation_diff=True,same_scene_and_seed=True,
        note='Teacher variants share exact source and all other semantic control settings. Closed-loop observations differ; this single pair is development evidence, not a statistical causal effect. V3 differs in multiple settings.')
    (a.output/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
    titles={'v3':'V3 predictive complete method','teacher_accumulated':'Teacher: accumulated static map','teacher_per_scan':'Teacher: per-scan, no external prediction'}
    fig,axes=plt.subplots(1,3,figsize=(17,5.4),constrained_layout=True)
    for ax,name in zip(axes,results):
        z=arrays[name];static_plot(ax);ax.plot(z['targets'][0,:,0]-.4,z['targets'][0,:,1],'k--',lw=1,label='Nominal leader')
        for i in range(5):ax.plot(z['positions'][i,:,0],z['positions'][i,:,1],color=colors[i],lw=1.1,label='tb3_'+str(i))
        for j,actor in enumerate(manifests[name]['scene_profile']['actors']):
            route=np.array([actor['initial'],actor['final']]);ax.plot(route[:,0],route[:,1],':',color='.35',lw=1.)
            ax.text(*actor['center'],'O'+str(j+1),fontsize=8,color='.25')
        ax.set(title=titles[name],xlabel='x (m)',ylabel='y (m)',xlim=(-4.3,4.3),ylim=(-4.3,4.4));ax.set_aspect('equal');ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7);fig.savefig(a.output/'whole_trajectory_three_methods.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True,constrained_layout=True)
    for ax,name in zip(axes,results):
        z=arrays[name]
        for i in range(5):ax.plot(z['time'],z['error'][i],color=colors[i],lw=1.,label='tb3_'+str(i))
        for event in (30,85,150):ax.axvline(event,c='.5',ls=':',lw=.8)
        ax.set(title=titles[name],ylabel='Nominal error (m)',ylim=(0,4.5));ax.grid(alpha=.2)
    axes[0].legend(ncol=5,fontsize=8);axes[-1].set_xlabel('Logical time (s)');fig.savefig(a.output/'whole_error_three_methods.png',dpi=180);plt.close(fig)
    manifest={}
    for name,d in [('v3',a.v3),('teacher_accumulated',a.accumulated),('teacher_per_scan',a.per_scan)]:
        manifest[name]={f:hashlib.sha256((d/f).read_bytes()).hexdigest() for f in ['run_manifest.json','exit_status.json','comparison_arrays.npz','evaluation.json']}
    (a.output/'input_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
