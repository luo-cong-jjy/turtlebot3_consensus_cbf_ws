#!/usr/bin/env python3
"""Causal, interval-weighted lateral return diagnostics on saved experiments.

No curve/plant changes. Qualification absence is NOT proof of obstacle
infeasibility. Model-to-pose residual includes timing/model/odometry effects.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
PACKAGE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PACKAGE/'纯仿真代码'))
from mpc_dcbf_cached_solver import sample_formation_intent,validate_formation_intent

BAND=.035
CATEGORIES=['nominal_band','local_before_qualified_return','coordinated_hold','coordinated_outward_support',
            'return_reference','near_nominal_reference','other_reference','unresolved']


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def classify(outside,usable,cohort_mode,local_mode,qualified,near_nominal,peer_outward=False,profile_returning=False):
    if not outside:return 'nominal_band'
    if not usable:return 'unresolved'
    if cohort_mode=='hold':return 'coordinated_hold'
    if cohort_mode=='return' or profile_returning:return 'return_reference'
    if peer_outward:return 'coordinated_outward_support'
    if near_nominal:return 'near_nominal_reference'
    if local_mode=='return':return 'return_reference'
    if local_mode=='side_shift_hold' and not qualified:return 'local_before_qualified_return'
    return 'other_reference'


def sample_positions(positions,origin,dt,stamp):
    p=np.asarray(positions,float);t=origin+dt*np.arange(len(p))
    if not t[0]-1e-8<=stamp<=t[-1]+1e-8:raise ValueError('Prediction does not cover pose stamp')
    return np.array([np.interp(stamp,t,p[:,i]) for i in range(2)])


def dominant_outbound(record,summary,phase):
    packets={int(record['input_snapshot']['config']['robot_id']):record.get('intent_proposal')}
    for obs in record['input_snapshot']['obstacles']:
        if obs.get('peer') and obs.get('formation_intent') is not None:
            packets[int(obs['name'].split('_')[-1])]=obs['formation_intent']
    candidates=[];side=summary.get('side',1.)
    for owner in phase.get('outbound_sources',[]):
        p=packets.get(owner)
        if p is not None and p[6]==1 and validate_formation_intent(p,summary['stamp'])[0]:
            candidates.append((float(max(side*p[9],side*p[11])),int(owner),p))
    if not candidates:return None,None
    _,owner,packet=max(candidates,key=lambda c:(c[0],-c[1]))
    return owner,packet


def analyze(case,output,band=BAND):
    if not np.isfinite(band) or band<=0:raise ValueError('Positive finite diagnostic band required')
    case=Path(case);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    meta=json.loads((case/'run_metadata.json').read_text());assert meta['trajectory_type']=='line'
    evaluated=json.loads((case/'evaluation.json').read_text());assert evaluated.get('failure') is None and evaluated['completed']
    producer={};sent={};files=[case/'run_metadata.json',case/'evaluation.json']
    # Compact producer index, not future information supplied to a controller.
    for robot in range(5):
        f=case/f'tb3_{robot}_solver_trace.jsonl';files.append(f)
        for ev in map(json.loads,f.open()):
            w=ev['manager'].get('local_worker',{});r=w.get('record',{});seq=w.get('sequence')
            if r:producer[(robot,seq)]=dict(spatial=r.get('spatial_pass',{}),intent=r.get('formation_intent',{}),proposal=r.get('intent_proposal'))
        f=case/f'tb3_{robot}_intent_messages.jsonl';files.append(f)
        for msg in map(json.loads,f.open()):
            if msg['direction']=='sent':sent[(robot,tuple(msg['packet']))]=msg['source_sequence']
    reports={};maximum_identity=maximum_metric=0.;all_rows=[];chains=[]
    for robot in range(5):
        f=case/f'tb3_{robot}.csv';files.append(f);csvrows=list(csv.DictReader(f.open()));rows={int(r['cycle_id']):r for r in csvrows}
        events=list(map(json.loads,(case/f'tb3_{robot}_solver_trace.jsonl').open()));duration=defaultdict(float);sub=defaultdict(float);reasons=defaultdict(float);blockers=defaultdict(float);samples=[];residual_rows=[];censored=0.
        for k,e in enumerate(events[:-1]):
            nxt=events[k+1];a=rows[e['cycle_id']];b=rows[nxt['cycle_id']]
            start=float(a['time']);end=float(b['time']);left=max(start,4.);right=min(end,39.)
            if right<=left:continue
            full=right-left;weight=full
            row=dict(robot=robot,time=left,interval_end=right,seconds=weight,actual_pose_time=float(b['evaluation_time']))
            if end-start>.15+1e-8:
                duration['unresolved']+=weight;reasons['unobserved_control_gap']+=weight
                row.update(category='unresolved',reason='unobserved_control_gap');samples.append(row);continue
            # Use next row's already causal pose/plan sample inside this action interval.
            ros_start=float(a['ros_time']);ros_end=float(b['ros_time']);stamp=float(b['evaluation_ros_time'])
            if not ros_start-1e-8<=stamp<=ros_end+1e-8 or not 4<=float(b['evaluation_time'])<=39:
                duration['unresolved']+=weight;reasons['pose_not_in_action_interval']+=weight;row.update(category='unresolved',reason='pose_not_in_action_interval');samples.append(row);continue
            actual=float(b['y']);nominal=float(b['reference_y']);offset=actual-nominal
            assert abs((actual-nominal)-float(b['consensus_error_y']))<1e-10
            outside=abs(offset)>band
            detail=e['manager'];w=detail.get('local_worker',{});r=w.get('record',{});s=r.get('formation_intent',{});sp=r.get('spatial_pass',{});phase=s.get('phase_cohort',{});candidate=detail.get('current_candidate');reason=None
            usable=True
            if e['status'] not in ('ok','feasible_iterate'):reason='not_full_issued_command'
            elif w.get('decision')!='accepted':reason='worker_not_accepted'
            elif not candidate or candidate.get('validated_steps')!=meta['mpc_horizon']:reason='not_full_current_candidate'
            elif r.get('spatial_timeout_carry'):reason='carried_auxiliary_context'
            elif not s.get('adopted_reference'):reason='no_adopted_coordination_reference'
            elif abs(float(s['stamp'])-ros_start)>.05:reason='auxiliary_stamp_not_aligned'
            if not reason and (not e.get('accepted_auxiliary_plan') or stamp<e['accepted_auxiliary_plan']['issued_at']-1e-8):reason='pose_precedes_command_or_no_plan'
            if not reason:assert np.max(abs(np.asarray(candidate['controls'])[0]-e['command']))<1e-9
            if reason:usable=False
            ref=None;ref_kind=None
            if usable:
                snap=r['input_snapshot'];g=np.asarray(snap['goals']);dt=snap['config']['dt'];feed=(g[-1,:2]-g[-2,:2])/dt;speed=float(np.linalg.norm(feed));normal=np.array([-feed[1],feed[0]])/speed
                curve=phase.get('curve')
                if curve:
                    if stamp<curve['start']-1e-8:usable=False;reason='pose_precedes_new_curve'
                    else:
                        packet=[1,0,s['stamp'],0,0,0,2 if curve['returning'] else 1,curve['start'],curve['duration'],curve['y0'],curve['dy0'],curve['target']]
                        yy,_=sample_formation_intent(packet,np.array([stamp]));lateral=float(yy[0]);ref_kind='cohort_quintic'
                else:
                    grid=s['stamp']+dt*np.arange(len(s['requested_displacement']))
                    if stamp<grid[0]-1e-8 or stamp>grid[-1]+1e-8:usable=False;reason='pose_outside_sampled_profile'
                    else:lateral=float(np.interp(stamp,grid,s['requested_displacement']));ref_kind='sampled_profile_linear'
                if usable:
                    ref=float((g[0,:2]+feed*(stamp-s['stamp'])+normal*lateral)[1])
            qualified=int(sp.get('return_full_qualified',0))>0
            near=ref is not None and abs(ref-nominal)<=band
            packets={int(r.get('input_snapshot',{}).get('config',{}).get('robot_id',robot)):r.get('intent_proposal')}
            for obs in r.get('input_snapshot',{}).get('obstacles',[]):
                if obs.get('peer') and obs.get('formation_intent') is not None:packets[int(obs['name'].split('_')[-1])]=obs['formation_intent']
            source_packets=[packets.get(i) for i in s.get('sources',[])]
            all_returning=bool(source_packets and all(p is not None and p[6]==2 for p in source_packets)) or s.get('mode')=='release'
            peer_outward=bool(not phase and any(packets.get(i) is not None and packets[i][6]==1 for i in s.get('peer_sources',[])))
            category=classify(outside,usable,phase.get('mode'),sp.get('mode'),qualified,near,peer_outward,all_returning)
            duration[category]+=weight
            row.update(category=category,reason=reason or '',actual_y=actual,nominal_y=nominal,lateral_offset=offset,local_mode=sp.get('mode',''),local_qualified=qualified,local_gate_eligible=sp.get('return_gate',{}).get('eligible'),cohort_mode=phase.get('mode',''),auxiliary_y=ref,auxiliary_method=ref_kind or '')
            if outside and not usable:reasons[reason or 'unresolved']+=weight
            if category=='local_before_qualified_return':sub['gate_closed' if not sp.get('return_gate',{}).get('eligible') else 'no_qualified_candidate_recorded']+=weight
            if category in ('coordinated_hold','coordinated_outward_support'):
                sub['hold_local_witness' if qualified else 'hold_without_local_witness']+=weight
                demand_phase=phase if phase else dict(outbound_sources=[i for i in s.get('sources',[]) if packets.get(i) is not None and packets[i][6]==1])
                owner,packet=dominant_outbound(r,s,demand_phase)
                row['dominant_outbound_source']=owner
                if owner is not None:
                    blockers[str(owner)]+=weight;seq=w.get('sequence') if owner==robot else sent.get((owner,tuple(packet)));src=producer.get((owner,seq))
                    assert src is not None and tuple(src['proposal'])==tuple(packet),(case.name,robot,owner,seq)
                    ps=src['spatial'];chains.append(dict(robot=robot,time=left,seconds=weight,source=owner,source_sequence=seq,source_link='local_proposal' if owner==robot else 'published_peer_packet',source_local_mode=ps.get('mode'),source_return_qualified=int(ps.get('return_full_qualified',0)),source_gate_eligible=ps.get('return_gate',{}).get('eligible'),receiver_has_local_witness=qualified))
                else:sub['hold_outbound_not_linked_or_grace']+=weight
            if category in ('return_reference','near_nominal_reference'):
                curve=phase.get('curve');finished=bool(curve and curve['returning'] and stamp>=curve['start']+curve['duration']-1e-8)
                lag=abs(actual-nominal)-abs(ref-nominal)
                label='tracking_reference_band' if abs(actual-ref)<=band else 'behind_auxiliary' if lag>band else 'other_auxiliary_deviation'
                if finished:label='after_reference_end'
                sub[label]+=weight;row['return_subtype']=label;row['auxiliary_error']=actual-ref
                plan=e.get('accepted_auxiliary_plan');origin=float(a['evaluation_ros_time'])
                if (plan and int(b['plan_reference_valid']) and int(b['plan_source_cycle'])==e['cycle_id']
                        and stamp>=plan['issued_at']-1e-8):
                    q=sample_positions(plan['positions'],plan['origin'],plan['dt'],stamp)
                    assert np.max(abs(np.asarray(candidate['states'])[0,:2]-[float(a['x']),float(a['y'])]))<1e-8
                    x=sample_positions(np.asarray(candidate['states'])[:,:2],origin,meta['control_dt'],stamp)
                    metric=float(b['plan_reference_y']);maximum_metric=max(maximum_metric,abs(q[1]-metric));assert abs(q[1]-metric)<1e-9
                    v1=float(q[1]-ref);v2=float(x[1]-q[1]);v3=float(actual-x[1]);total=actual-ref
                    identity=abs(total-v1-v2-v3);maximum_identity=max(maximum_identity,identity);assert identity<1e-10
                    row.update(plan_minus_auxiliary=v1,model_minus_plan=v2,actual_minus_model=v3,identity_error=identity,pose_to_command_age=ros_start-origin)
                    residual_rows.append(row.copy())
                    if abs(total)>band:
                        sub['large_aux_error_small_model_residual' if abs(v3)<=band else 'large_model_pose_residual']+=weight
                else:sub['return_without_same_cycle_plan_metric']+=weight
            samples.append(row)
        for name in CATEGORIES:duration.setdefault(name,0.)
        assert abs(sum(duration.values())-35)<1e-6,(robot,duration)
        for row in residual_rows:
            for key in ['plan_minus_auxiliary','model_minus_plan','actual_minus_model']:assert np.isfinite(row[key])
        summary_res={key:dict(samples=len(residual_rows),mean_abs=float(np.mean([abs(x[key]) for x in residual_rows])),p95_abs=float(np.percentile([abs(x[key]) for x in residual_rows],95))) if residual_rows else None for key in ['plan_minus_auxiliary','model_minus_plan','actual_minus_model']}
        reports[str(robot)]=dict(duration_seconds=dict(duration),subduration_seconds=dict(sub),unresolved_reasons_seconds=dict(reasons),dominant_outbound_source_seconds=dict(blockers),residuals=summary_res,accounted_window_seconds=sum(duration.values()),intervals=len(samples))
        all_rows+=samples
    keys=sorted(set().union(*(r.keys() for r in all_rows)))
    with (output/'intervals.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(all_rows)
    (output/'support_chains.json').write_text(json.dumps(chains,indent=2,allow_nan=False))
    result=dict(case=case.name,original_motion_passed=evaluated['passed'],window=[4.,39.],lateral_band=band,robots=reports,maximum_decomposition_residual=maximum_identity,maximum_plan_metric_difference=maximum_metric,input_sha256={str(p.resolve()):digest(p) for p in files},scope=__doc__+' Right-end pose sampling inside an issued-action interval; gaps/unknown contexts retained. Auxiliary coordinate frame extrapolated linearly within one tick. Nominal unicycle prediction is anchored at odometry sample time, so actual-minus-model is not pure actuator error. No proof that support was necessary or alternatives impossible.')
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--output',required=True);p.add_argument('--band',type=float,default=BAND);a=p.parse_args();r=analyze(a.case,a.output,a.band)
    print(json.dumps({k:v for k,v in r.items() if k not in ['input_sha256','robots']},indent=2))
