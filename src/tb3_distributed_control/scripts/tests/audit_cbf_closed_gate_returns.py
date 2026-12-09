#!/usr/bin/env python3
"""Offline original return bank, not executed counterfactual closed-loop motion.

The hard prefix is original N=10; external long means/held axes are the
original soft preview. No long peer commitment or physical safety proof.
"""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path.insert(0,str(P/'纯仿真代码'))
from mpc_dcbf_cached_solver import (progress_targets,progress_obstacles,obstacle_batch,
    spatial_return_durations,_spatial_rollout_compiled,_spatial_rollout_numpy,CachedMPCProblem)


def values(states,batch,margin):
    delta=states[None,:,:,:2]-batch.centers[:,None]
    c,s=batch.cosine[:,None],batch.sine[:,None]
    local=np.stack((c*delta[...,0]+s*delta[...,1],-s*delta[...,0]+c*delta[...,1]),axis=-1)
    return batch.axes[:,None,:,1]*(np.sqrt(np.sum((local/batch.axes[:,None])**2,axis=-1)+1e-12)-1)-margin


def bank(snapshot,focus_name,native=True,retained=None):
    cfg=dict(snapshot['config']);cfg.pop('_preview_deadline',None)
    assert cfg.get('constraint_mode','dcbf')=='dcbf' and not cfg.get('intent_return_retime',False)
    assert not cfg.get('formation_prefix_side',False) and not cfg.get('spatial_rear_preference',False)
    state=np.asarray(snapshot['state']);previous=np.asarray(snapshot['previous']);g=np.asarray(snapshot['goals']);obs=snapshot['obstacles'];bounds=snapshot['bounds'];dt=cfg['dt'];n=cfg['horizon']
    durations=np.asarray(spatial_return_durations(cfg));count=len(durations);steps=max(n,round(cfg.get('spatial_preview_seconds',8.)/dt));times=np.arange(steps+1)*dt
    targets=progress_targets(g,times,dt);feed=(g[-1,:2]-g[-2,:2])/dt;speed=float(np.linalg.norm(feed))
    if speed<.02:raise ValueError('No moving nominal reference')
    forward=feed/speed;normal=np.array([-forward[1],forward[0]])
    active=[o for o in obs if o['name']!='inactive' and not o.get('peer',False)];focus=next(i for i,o in enumerate(active) if o['name']==focus_name)
    extended=progress_obstacles(active,times,cfg);soft=obstacle_batch(extended,steps+1,cfg['gamma']);center=soft.centers[focus];expanded=soft.axes[focus]*(1+cfg['margin']/soft.axes[focus,:,1,None]);c,s=soft.cosine[focus],soft.sine[focus]
    along=np.sqrt((expanded[:,0]*(c*forward[0]+s*forward[1]))**2+(expanded[:,1]*(-s*forward[0]+c*forward[1]))**2)
    y0=float((state[:2]-g[0,:2])@normal);dy0=float(previous[0]*np.array([np.cos(state[2]),np.sin(state[2])])@normal)
    # Relative time origin is arbitrary. For a retained curve the negative
    # start stores the age of the original descriptor at this source input.
    start = np.zeros(count)
    initial_y = np.full(count, y0)
    initial_dy = np.full(count, dy0)
    target = np.zeros(count)
    kinds = ['fresh'] * count
    if retained is not None:
        start = np.append(start, -retained['age'])
        initial_y = np.append(initial_y, retained['y0'])
        initial_dy = np.append(initial_dy, retained['dy0'])
        target = np.append(target, retained['target'])
        durations = np.append(durations, retained['duration'])
        kinds.append('retained')
        count += 1
    args=(state,previous,targets,center,along,forward,normal,speed,0.,start,durations,
          initial_y,initial_dy,target,np.ones(count,dtype=bool),bounds,cfg,steps)
    x,u=(_spatial_rollout_compiled(*args) if native else _spatial_rollout_numpy(*args))
    hs=values(x,soft,cfg['margin']);hard=obstacle_batch(obs,n+1,cfg['gamma']);hh=values(x[:,:n+1],hard,cfg['margin']);res=hh[:,:,1:]-(1-hard.gamma[:,None,None])*hh[:,:,:-1]
    travel=np.column_stack((np.zeros(count),np.cumsum(abs(u[:,:,0]),axis=1)*dt));window=min(steps,max(1,round(1./dt)))
    minimum_speed=((travel[:,window:]-travel[:,:-window])/(window*dt)).min(axis=1)
    checker=CachedMPCProblem.__new__(CachedMPCProblem);checker.config=cfg;checker.dt=dt;checker.constraint_mode='dcbf'
    masks={key:np.array([o['name']!='inactive' and bool(o.get('peer',False))==peer for o in obs]) for key,peer in [('peer',True),('external',False)]}
    output=[]
    for j,duration in enumerate(durations):
        soft_min=float(hs[:,j].min());hard_min=float(res[:,j].min());initial=float(hh[:,j,0].min())
        screens=dict(external_preview=soft_min>=.01,hard_dcbf=hard_min>=-2e-6,continuous_motion=bool(minimum_speed[j]>=.09))
        local=all(screens.values());controls=u[j,:n].copy();states=x[j,:n+1].copy();plan=controls[:,:1]*np.column_stack((np.cos(states[1:,2]),np.sin(states[1:,2])))
        candidate=dict(states=states,controls=controls,plan_controls=plan)
        valid=bool(checker.validate(candidate,state,obs,bounds,previous));safe_nodes=bool(np.min(hh[:,j])>=-2e-6)
        ksoft=np.unravel_index(np.argmin(hs[:,j]),hs[:,j].shape);khard=np.unravel_index(np.argmin(res[:,j]),res[:,j].shape)
        item=dict(duration=float(duration),local_screen_qualified=bool(local),original_validator_qualified=valid,model_qualified=bool(local and valid),all_hard_nodes_nonnegative=safe_nodes,initial_h=initial,
            qualified_with_nonnegative_nodes=bool(local and valid and safe_nodes),screens={k:bool(v) for k,v in screens.items()},external_preview_min_h=soft_min,hard_dcbf_min_residual=hard_min,minimum_rolling_speed=float(minimum_speed[j]),
            worst_soft_obstacle=active[ksoft[0]]['name'],worst_soft_time=float(times[ksoft[1]]),worst_hard_obstacle=obs[khard[0]]['name'],worst_hard_time=float((khard[1]+1)*dt))
        for key,mask in masks.items():item[key+'_dcbf_min_residual']=float(res[mask,j].min()) if mask.any() else None
        if retained is not None:
            item['kind'] = kinds[j]
            item['minimum_hard_node'] = float(hh[:, j].min())
        output.append(item)
    return dict(candidates=output,local_screen_count=sum(c['local_screen_qualified'] for c in output),model_qualified_count=sum(c['model_qualified'] for c in output),nonnegative_witness_count=sum(c['qualified_with_nonnegative_nodes'] for c in output),y0=y0,dy0=dy0,hard_steps=n,soft_steps=steps,states=x,controls=u)


def selection(record):
    sp=record.get('spatial_pass',{});p=record.get('intent_proposal');s=record.get('formation_intent',{});gate=sp.get('return_gate',{})
    if record.get('spatial_timeout_carry') or record.get('preview_budget_hit'):return 'budget_or_carry'
    if not p or abs(p[2]-s.get('stamp',-1))>1e-8:return 'missing_or_stale_proposal'
    if sp.get('mode')=='side_shift_hold' and p[6]==1 and gate.get('eligible') is False and sp.get('return_candidates')==0:return 'closed'
    if gate.get('eligible') is True and sp.get('return_candidates')==3 and sp.get('mode') in ('side_shift_hold','return'):return 'open_control'
    return 'other'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def context_durations(points):
    ordered=sorted(points,key=lambda p:(p['time'],p['source_sequence']));duration=Counter()
    for a,b in zip(ordered,ordered[1:]):
        left=max(4.,a['time']);right=min(39.,b['time'])
        if right<=left:continue
        weight=right-left
        if b['time']-a['time']>.15+1e-8:label='unresolved_source_gap'
        elif a['time']<4.:label='unresolved_window_edge'
        elif a['kind']=='closed' and 'model_qualified_count' in a:
            label='closed_with_witness' if a['model_qualified_count'] else 'closed_without_witness'
        else:label=a['kind']
        duration[label]+=weight
    return duration


def analyze(case,output):
    case=Path(case);out=Path(output);out.mkdir(parents=True,exist_ok=False);records=[];counts=Counter();files=[case/'run_metadata.json',case/'evaluation.json'];comparisons=[];native_difference=0.;native_checked=set();robot_reports={}
    evaluation=json.loads((case/'evaluation.json').read_text());assert evaluation['completed'] and evaluation.get('failure') is None
    for robot in range(5):
        f=case/f'tb3_{robot}.csv';files.append(f);csvrows=list(csv.DictReader(f.open()));origin=float(np.median([float(r['ros_time'])-float(r['time']) for r in csvrows]))
        f=case/f'tb3_{robot}_solver_trace.jsonl';files.append(f);seen=set();points=[]
        for event in map(json.loads,f.open()):
            w=event['manager'].get('local_worker',{});r=w.get('record',{});seq=w.get('sequence')
            if not r or seq in seen:continue
            seen.add(seq);s=r.get('formation_intent',{});stamp=s.get('stamp')
            if stamp is None:counts['no_source_clock']+=1;continue
            t=float(stamp-origin);kind=selection(r);point=dict(time=t,kind=kind,source_sequence=seq,foreground_received_as=w.get('decision'))
            points.append(point)
            if not 4<=t<=39 or kind not in ('closed','open_control'):continue
            snap=r['input_snapshot'];focus=r['spatial_pass'].get('obstacle')
            if not focus or not any(o['name']==focus for o in snap['obstacles']):point['kind']='missing_focus';counts['missing_focus']+=1;continue
            evaluated=bank(snap,focus);closed=kind=='closed';outside=abs(evaluated['y0'])>.035
            if closed and not outside:point['kind']='inside_source_reference_band';continue
            if robot not in native_checked:
                native_checked.add(robot)
                other=bank(snap,focus,native=False);difference=max(float(np.max(abs(other['states']-evaluated['states']))),float(np.max(abs(other['controls']-evaluated['controls']))));native_difference=max(native_difference,difference);assert difference<1e-10
            expected=r['spatial_pass'].get('return_full_qualified')
            if kind=='open_control':
                comparisons.append(dict(robot=robot,time=t,recorded=expected,replayed=evaluated['local_screen_count']))
                assert expected==evaluated['local_screen_count'],(case.name,robot,t,expected,evaluated['local_screen_count'])
            point.update(model_qualified_count=evaluated['model_qualified_count'],nonnegative_witness_count=evaluated['nonnegative_witness_count'])
            payload={k:v for k,v in evaluated.items() if k not in ('states','controls')};records.append(dict(robot=robot,time=t,source_sequence=seq,kind=kind,foreground_received_as=w.get('decision'),**payload));counts[kind]+=1
        duration=context_durations(points)
        assert abs(sum(duration.values())-35)<1e-6,(case.name,robot,duration)
        robot_reports[str(robot)]=dict(recorded_context_seconds=dict(duration))
    (out/'candidates.json').write_text(json.dumps(records,indent=2,allow_nan=False))
    summary=dict(case=case.name,original_motion_passed=evaluation['passed'],native_numpy_comparison_inputs=len(native_checked),counts=dict(counts),positive_controls=len(comparisons),positive_control_count_matches=all(c['recorded']==c['replayed'] for c in comparisons),numpy_native_max_difference=native_difference,robots=robot_reports,
        closed_samples=sum(r['kind']=='closed' for r in records),closed_with_model_witness=sum(r['kind']=='closed' and r['model_qualified_count']>0 for r in records),closed_with_nonnegative_witness=sum(r['kind']=='closed' and r['nonnegative_witness_count']>0 for r in records),input_sha256={str(p.resolve()):sha(p) for p in files},scope=__doc__+' Source compensated inputs, fresh records only; no online compute deadline. Three durations are a finite candidate bank, not exhaustive feasible paths. No final coordination/FF/NLP reoptimisation, no foreground-current revalidation at a new physical state, no planned peer motion beyond original hard prefix. Source-context durations are not causal saved time.')
    (out/'open_controls.json').write_text(json.dumps(comparisons,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--output',required=True);a=p.parse_args();s=analyze(a.case,a.output);print(json.dumps({k:v for k,v in s.items() if k not in ('input_sha256','robots')},indent=2))
