#!/usr/bin/env python3
"""Audit recorded current-reference and discrete trajectory repair candidates.

Replays numerical model checks and finite-grid correction, not optimality,
physical safety or unrecorded shutdown races. Failed attempts stay counted.
"""
from pathlib import Path
import argparse,csv,json,sys,collections,time,math
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from mpc_dcbf_cached_solver import CachedMPCProblem,MPCSolverManager,checked_trajectory_projection,validate_formation_intent,intent_recipient_counts


def audit(directory):
    root=Path(directory);errors=[];counts=collections.Counter();reasons=collections.Counter();maximum=0.;walls=[]
    def compare(a,b,label,robot,cycle):
        nonlocal maximum
        a,b=np.asarray(a,float),np.asarray(b,float)
        delta=float(np.max(abs(a-b))) if a.shape==b.shape else float('inf');maximum=max(maximum,delta)
        if delta>1e-9:errors.append(dict(robot=robot,cycle=cycle,error=label,difference=delta))
    for file in root.glob('tb3_*_solver_trace.jsonl'):
        robot=file.name.split('_solver')[0]
        seen_prefix=set()
        with (root/(robot+'.csv')).open() as stream:rows={int(r['cycle_id']):r for r in csv.DictReader(stream)}
        with file.open() as stream:
            for event in map(json.loads,stream):
                cycle=event['cycle_id'];record=event['manager'];saved=record.get('input_snapshot')
                if saved is None:continue
                cfg=saved['config'];state=np.asarray(saved['state']);previous=np.asarray(saved['previous'])
                problem=CachedMPCProblem.__new__(CachedMPCProblem);problem.config=cfg;problem.dt=cfg['dt'];problem.constraint_mode='dcbf'
                local_record=record.get('local_worker',{});worker=local_record.get('record',{})
                prefix=worker.get('spatial_pass',{}).get('formation_prefix_side')
                sequence=local_record.get('sequence')
                if prefix is not None and sequence not in seen_prefix:
                    seen_prefix.add(sequence);counts['formation_prefix_references']+=1
                    ws=worker['input_snapshot'];wg=np.asarray(ws['goals']);wc=ws['config']
                    feed=(wg[-1,:2]-wg[-2,:2])/wc['dt'];forward=feed/np.linalg.norm(feed);normal=np.array([-forward[1],forward[0]])
                    recipients,sources=intent_recipient_counts(wg,ws['obstacles'],forward,normal)
                    if prefix['recipient_counts']!={str(k):v for k,v in recipients.items()} or prefix['sources']!=sources:
                        errors.append(dict(robot=robot,cycle=cycle,error='Nominal intent recipient counts mismatch'))
                    if prefix['selected_prefix_min_residual']< -2e-6 or (not prefix['selected_full_soft'] and prefix['selected_prefix_min_h']< -2e-6):
                        errors.append(dict(robot=robot,cycle=cycle,error='Selected original hard prefix declared infeasible'))
                    if not prefix['selected_full_soft']:
                        counts['formation_short_window_only_references']+=1
                        if worker['spatial_pass']['preview_scope']!='original_hard_prefix_only':
                            errors.append(dict(robot=robot,cycle=cycle,error='Unverified tail has full-preview label'))
                        if prefix['added_current_candidates']>0 and worker['spatial_pass']['mode']=='return':
                            errors.append(dict(robot=robot,cycle=cycle,error='New prefix-only early return was authorised'))
                screened=record.get('intent_aware_screen')
                if screened is not None:
                    mode=screened['mode'];reasons['intent_aware_screen:'+mode]+=1
                    counts['intent_aware_screen_attempts']+=int(screened['attempted'])
                    if mode in ('unvalidated_direction_only','fully_validated_current_reference') and record.get('current_candidate') is not None:
                        counts['intent_aware_screen_checked']+=1
                        steps=record['current_candidate']['validated_steps'];one=steps==1
                        candidate={k:np.asarray(record['current_candidate'][k]) for k in ('states','controls','plan_controls')}
                        if steps not in (1,cfg['horizon']) or not problem.validate(candidate,state,saved['obstacles'],saved['bounds'],previous,one_step=one):
                            errors.append(dict(robot=robot,cycle=cycle,error='Intent screen fails declared original scope'))
                        if event['status'] in ('ok','feasible_iterate','validated_one_step'):
                            compare(event['command'],candidate['controls'][0],'Screened command mismatch',robot,cycle)
                        detail=screened['construction'];local=record['local_worker'];now=float(rows[cycle]['ros_time'])
                        if detail['source_sequence']!=local['sequence'] or detail['source_request']!=local['record'].get('intent_proposal') or not validate_formation_intent(detail['source_request'],now)[0]:
                            errors.append(dict(robot=robot,cycle=cycle,error='Screen direction source mismatch'))
                        ref=detail['reference'];u=np.asarray(ref['reference_controls']);x=np.asarray(ref['reference_states'])
                        vectors=u[:,:1]*np.column_stack((np.cos(x[1:,2]),np.sin(x[1:,2])))
                        guide=(vectors,1.,x[1:,2]);compare(saved['guidance']['vectors'],vectors,'Screen guidance mismatch',robot,cycle)
                        if mode=='unvalidated_direction_only':
                            counts['intent_screen_first_step_only']+=1
                            if steps!=1 or detail.get('adopted',False):errors.append(dict(robot=robot,cycle=cycle,error='Rejected full window promoted to full certificate'))
                            goals=np.asarray(saved['goals']);delta=goals[1,:2]-state[:2];angle=math.atan2(delta[1],delta[0])-state[2];angle=math.atan2(math.sin(angle),math.cos(angle))
                            guess=np.tile([np.clip(cfg['fallback_kv']*np.linalg.norm(delta)*math.cos(angle),*saved['bounds']),np.clip(cfg['fallback_kw']*angle,-cfg['omega_max'],cfg['omega_max'])],(cfg['horizon'],1))
                            plan=np.clip(np.diff(goals[:,:2],axis=0)/cfg['dt'],-cfg['plan_v_max'],cfg['plan_v_max'])
                            manager=MPCSolverManager.__new__(MPCSolverManager);manager.config=cfg
                            replay,_,_=manager._screen_backup(problem,state,goals,saved['obstacles'],saved['bounds'],previous,plan,guess,guide,time.perf_counter()+2.)
                            if replay is None:errors.append(dict(robot=robot,cycle=cycle,error='Screen replay found no command'))
                            else:compare(replay['controls'][0],candidate['controls'][0],'Screen winner differs',robot,cycle)
                        else:
                            counts['intent_screen_full_reference']+=1
                            if steps!=cfg['horizon']:errors.append(dict(robot=robot,cycle=cycle,error='Full current reference scope mismatch'))
                for key in ('current_intent_repair','current_worker_projection'):
                    r=record.get(key)
                    if r is None:continue
                    counts[key+'_attempts']+=int(r.get('attempted',False));reasons[key+':'+r['reason']]+=1
                    if 'wall_ms' in r:walls.append(r['wall_ms'])
                    if not r.get('adopted',False):continue
                    counts[key+'_adopted']+=1
                    if record['seed'] not in ('current_intent_repair','projected_worker_current'):
                        errors.append(dict(robot=robot,cycle=cycle,error='Repair metadata does not match accepted source'))
                    candidate={k:np.asarray(record['current_candidate'][k]) for k in ('states','controls','plan_controls')}
                    if record['current_candidate']['validated_steps']!=cfg['horizon'] or not problem.validate(
                            candidate,state,saved['obstacles'],saved['bounds'],previous):
                        errors.append(dict(robot=robot,cycle=cycle,error='Repair failed original full current validation'))
                    if event['status'] in ('ok','feasible_iterate'):
                        compare(event['command'],candidate['controls'][0],'Command differs from full candidate',robot,cycle)
                    now=float(rows[cycle]['ros_time']);local=record['local_worker']
                    if r['source_sequence']!=local['sequence'] or not 0<=local['age']<=.3:
                        errors.append(dict(robot=robot,cycle=cycle,error='Repair has no fresh same-sequence source'))
                    if key=='current_intent_repair':
                        if r['source_request']!=local['record'].get('intent_proposal') or not validate_formation_intent(r['source_request'],now)[0]:
                            errors.append(dict(robot=robot,cycle=cycle,error='Local request association failed'))
                        summary=r['reference']
                        for field in ('states','controls'):
                            compare(candidate[field],summary['reference_'+field],'Reference reconstruction mismatch',robot,cycle)
                    else:
                        replay,diagnostic=checked_trajectory_projection(problem,state,saved['obstacles'],saved['bounds'],previous,
                            np.asarray(r['seed_controls']),np.asarray(r['seed_plan_controls']),cfg,time.perf_counter()+2.)
                        if replay is None:
                            errors.append(dict(robot=robot,cycle=cycle,error='Projection replay failed',reason=diagnostic['reason']));continue
                        if r['changed_stages']!=diagnostic['changed_stages']:
                            errors.append(dict(robot=robot,cycle=cycle,error='Projection stage choices differ'))
                        for field in ('states','controls','plan_controls'):
                            compare(candidate[field],replay[field],'Projected full trajectory differs',robot,cycle)
    return dict(passed=not errors,counts=dict(counts),reasons=dict(reasons),maximum_replay_difference=maximum,
        maximum_attempt_ms=max(walls) if walls else None,error_count=len(errors),first_error=errors[0] if errors else None,scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(audit(a.directory),indent=2))
