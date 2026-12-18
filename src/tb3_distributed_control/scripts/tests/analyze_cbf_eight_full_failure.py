#!/usr/bin/env python3
"""Offline full-eight failure review; no ROS master or simulator is started.

The complete 180-second result is required. Original data are read-only;
output directories must be new. Trace time is control time, which can differ
from the odometry-aligned evaluation time in the saved full-run report.
"""
import argparse
import sys,json,csv,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'scripts/tests'),str(P/'纯仿真代码')]
from mpc_dcbf_cached_solver import obstacle_batch,first_step_values,first_step_mask,barrier_values
from diagnose_cbf_first_step import certify
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
D=args.directory.resolve();O=args.output.resolve();O.mkdir(parents=True,exist_ok=False)
manifest=json.loads((D/'run_manifest.json').read_text());exit=json.loads((D/'exit_status.json').read_text());full=json.loads((D/'full_run_report.json').read_text())
assert exit['experiment_completed'] and full['valid_complete_full_run'] and exit['raw_bag_closed'] and manifest['duration']==180.
truth=np.genfromtxt(D/'world_truth.csv',delimiter=',',names=True)
robots={};failrows=[];workerrows=[];examples={};selected={};counter=Counter()
def truth_at(stamp):
 return {name:float(np.interp(stamp,truth['ros_time'],truth[name])) for name in truth.dtype.names if name!='ros_time'}
def nearest_truth(point,stamp,ego):
 t=truth_at(stamp);candidates=[]
 for j in range(5):
  if j!=ego:candidates.append(('peer_'+str(j),math.hypot(point[0]-t['x'+str(j)],point[1]-t['y'+str(j)])))
 for j in range(3):candidates.append(('actor_'+str(j),math.hypot(point[0]-t['ax'+str(j)],point[1]-t['ay'+str(j)])))
 for name,center in [('static_circle',[1.7,0]),('static_cylinder',[-3,2]),('static_box',[1,-1.5]),('static_small',[.5,2.6])]:candidates.append((name,float(np.linalg.norm(np.array(point)-center))))
 return min(candidates,key=lambda x:x[1])
def inspect(r,i):
 s=r['manager']['input_snapshot'];c=s['config'];x=np.array(s['state']);prior=np.array(s['previous']);obs=s['obstacles'];bounds=s['bounds']
 low=np.maximum([bounds[0],-c['omega_max']],prior-[c['delta_v'],c['delta_w']]);high=np.minimum([bounds[1],c['omega_max']],prior+[c['delta_v'],c['delta_w']])
 vv,ww=np.meshgrid(np.linspace(low[0],high[0],101),np.linspace(low[1],high[1],101));u=np.c_[vv.ravel(),ww.ravel()]
 batch=obstacle_batch(obs,2,c['gamma']);h0,h1,_,_=first_step_values(x,u,batch,c['margin'],c['dt']);res=h1-(1-batch.gamma[:,None])*h0[:,None]
 valid,_,_=first_step_mask(x,u,obs,bounds,prior,c);best=int(np.argmax(res.min(0)));j=int(np.argmin(res[:,best]));o=obs[j]
 now=max(a.get('coordination_stamp',0.) for a in obs);actortruth=truth_at(now)
 physical_actor_gaps={str(k):float(np.linalg.norm(x[:2]-[actortruth['ax'+str(k)],actortruth['ay'+str(k)]]))-[.18,.22,.24][k]-.13 for k in range(3)}
 out=dict(robot=i,time=r['trajectory_time'],cycle=r['cycle_id'],status=r['status'],state=x.tolist(),previous=prior.tolist(),input_sha256=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest(),grid_size=len(u),valid_first_step_points=int(valid.sum()),best_minimum_dcbf_residual=float(res[:,best].min()),best_command=u[best].tolist(),limiting_obstacle=o,limiting_h0=float(h0[j]),all_current_h={a['name']:float(v) for a,v in zip(obs,h0)},limiting_center_nearest_truth=nearest_truth(o['center'],now,i),ego_actor_circle_proxy_gaps=physical_actor_gaps,certificate=certify(x,obs,bounds,c),worker_decision=r['manager'].get('local_worker',{}).get('decision'),fallback_screen_valid=r['manager'].get('fallback_screen_valid'))
 return out
for i in range(5):
 counts=Counter();modes=Counter();intents=Counter();decisions=Counter();seen=set();first=False;history=[];records=[];phasecounts={p['id']:Counter() for p in full['phase_windows']}
 with (D/('tb3_'+str(i)+'_solver_trace.jsonl')).open() as f:
  for line in f:
   r=json.loads(line);t=r['trajectory_time']
   if not 0<=t<=180:continue
   m=r['manager'];s=m['input_snapshot'];cfg=s['config'];counts[r['status']]+=1
   h=barrier_values(np.array([s['state']]),s['obstacles'],cfg['margin'])[:,0];idx=int(np.argmin(h));near=s['obstacles'][idx]
   rec=dict(robot=i,time=t,status=r['status'],minimum_h=float(h[idx]),minimum_h_obstacle=near['name'],minimum_h_peer=bool(near.get('peer')),worker_decision=m.get('local_worker',{}).get('decision'),v=r['command'][0],w=r['command'][1])
   records.append(rec)
   if r['status']=='solver_failed_stop':
    failrows.append(rec)
    if not first:
     key='first_fault_'+str(i);examples[key]=inspect(r,i);selected[key]=r
     for k,before in enumerate(history[-2:]):selected[key+'_pre_'+str(k)]=before
     first=True
   for target in [2.9,21.,23.8,24.5,26.,30.,40.,60.,80.,90.,100.,120.,140.,175.,179.5]:
    key='r'+str(i)+'_t'+str(target)
    if t>=target and key not in selected:selected[key]=r
   history=(history+[r])[-2:]
   worker=m.get('local_worker',{});decisions[worker.get('decision')]+=1;w=worker.get('record',{});seq=worker.get('sequence')
   if not w or not w.get('input_snapshot') or seq in seen:continue
   seen.add(seq);ss=w['input_snapshot'];sp=w.get('spatial_pass',{});it=w.get('formation_intent',{});modes[sp.get('mode')]+=1;intents[it.get('mode')]+=1
   phase=next(p['id'] for p in full['phase_windows'] if p['start']<=t<=p['end'])
   pc=phasecounts[phase];pc['worker_records']+=1;pc['active_reference']+=bool(sp.get('mode') not in [None,'activation_inactive','reference_startup','no_observed_target','returned_to_timed_path'])
   peers=it.get('peer_sources',[]);pc['peer_support_adopted']+=bool(peers and it.get('adopted_reference'));pc['self_only_support_adopted']+=bool(not peers and it.get('adopted_reference'))
   checks=it.get('distance_gate',{}).get('checks',[]);pc['peer_checks']+=len(checks);pc['peer_checks_accepted']+=sum(q['accepted'] for q in checks)
   proposal=w.get('intent_proposal');obstacle=next((o for o in ss['obstacles'] if o['name']==sp.get('obstacle')),None)
   now=max((o.get('coordination_stamp',0.) for o in ss['obstacles']),default=0.)
   row=dict(robot=i,time=t,source_sequence=seq,spatial_mode=sp.get('mode'),focus=sp.get('obstacle'),target=sp.get('target_offset'),focus_center=obstacle.get('center') if obstacle else None,focus_axes=[obstacle['a'],obstacle['b']] if obstacle else None,focus_dynamic=obstacle.get('dynamic') if obstacle else None,nearest_truth=nearest_truth(obstacle['center'],now,i) if obstacle else None,request=proposal,intent_mode=it.get('mode'),intent_adopted=bool(it.get('adopted_reference')),peer_sources=peers,requested_max=float(np.max(np.abs(it['requested_displacement']))) if it.get('requested_displacement') else None,gate_checks=checks,preview_hit=w.get('preview_budget_hit'),worker_wall_ms=w.get('wall_ms'),preview_ms=w.get('preview_ms'))
   workerrows.append(row)
   if sp.get('target_offset') is not None:pc['large_target_over_050']+=abs(sp['target_offset'])>.5
 robots[str(i)]=dict(statuses=counts,spatial_modes=modes,intent_modes=intents,worker_decisions=decisions,phases=phasecounts,failed_frames_initial_h_negative=sum(q['minimum_h']<0 for q in records if q['status']=='solver_failed_stop'),failed_frames_initial_h_negative_peer=sum(q['minimum_h']<0 and q['minimum_h_peer'] for q in records if q['status']=='solver_failed_stop'))
 print('processed',i,robots[str(i)]['statuses'],flush=True)
for key,r in selected.items():
 if '_pre_' not in key and key not in examples:examples[key]=inspect(r,int(key[1]))
with (O/'selected_exact_traces.jsonl').open('w') as f:
 for key,r in selected.items():f.write(json.dumps(dict(key=key,trace=r))+'\n')
with (O/'worker_decisions.jsonl').open('w') as f:
 for r in workerrows:f.write(json.dumps(r)+'\n')
with (O/'failed_frames.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(failrows[0]));writer.writeheader();writer.writerows(failrows)
z=np.load(D/'comparison_arrays.npz');tt=z['time'];delta=z['positions']-z['targets'];cent=delta.mean(0);shape=delta-cent[None]
phases=[]
for phase in full['phase_windows']:
 mask=(tt>=phase['start'])&(tt<phase['end'] if phase['end']<180 else tt<=180)
 phases.append(dict(phase,centroid_mean=float(np.linalg.norm(cent[mask],axis=-1).mean()),shape_rms=float(np.sqrt(np.sum(shape[:,mask]**2,axis=-1).mean())),mean_error=next(q['mean_error'] for q in full['phases'] if q['id']==phase['id'])))
report=dict(source=str(D),source_commit=manifest['source_commit'],recording=exit,whole_run_error=full['whole_run_error'],safety_proxy=full['safety_proxy'],phases=phases,robots=robots,examples=examples,limits='Finite grid is not continuous infeasibility. Certificate is for frozen model only, not physical collision/global infeasibility. Nearest truth is an evaluation association, not a controller input or confirmed identity. All phases retained; no new simulation.')
(O/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
print('saved',O)

from mpc_dcbf_cached_solver import qualified_formation_intent
mechanisms={};all_replay=[]
for i in range(5):
 rows=[json.loads(line) for line in (D/('tb3_'+str(i)+'_intent_messages.jsonl')).open()]
 sent={int(r['source_sequence']):r for r in rows if r['direction']=='sent'};messages={};seen=set();counts=Counter();examples=[]
 with (D/('tb3_'+str(i)+'_solver_trace.jsonl')).open() as f:
  for line in f:
   r=json.loads(line);m=r['manager'];local=m['local_worker'];seq=local.get('sequence');w=local.get('record',{});s=w.get('input_snapshot')
   if not s:continue
   packet=w.get('intent_proposal');sp=w.get('spatial_pass',{});it=w.get('formation_intent',{});gate=sp.get('activation',{})
   if seq in sent and seq not in messages:
    steps=m.get('current_candidate',{}).get('validated_steps',0);ok,reason=qualified_formation_intent(local,i,steps)
    messages[seq]=dict(robot=i,sequence=seq,send_stamp=sent[seq]['send_stamp'],source_packet_equal=sent[seq]['packet']==packet,active=bool(packet and packet[6]),spatial_mode=sp.get('mode'),intent_adopted=bool(it.get('adopted_reference')),frontend_decision=local.get('decision'),qualified_counterfactual=ok,reason=reason)
   if seq in seen:continue
   seen.add(seq);counts['worker_inputs']+=1
   if packet and packet[6]!=0:
    counts['active_request']+=1
    if sp.get('mode')=='no_valid_spatial_reference':counts['active_request_no_valid_spatial_reference']+=1
    if not it.get('adopted_reference'):counts['active_request_without_adopted_intent_reference']+=1
   target=sp.get('target_offset')
   if gate.get('latched'):
    counts['gate_latched_no_current_trigger']+=1
    if target is not None and abs(target)>.5:counts['latched_large_target']+=1
   if sp.get('mode')=='side_shift_hold' and target is not None:
    own=next((q for q in gate.get('obstacles',[]) if q['name']==sp.get('obstacle')),None)
    if own and own.get('predicted_trigger_distance',-1)>.11:
     counts['outward_focus_clear_in_two_second_preview']+=1
     if abs(target)>.5:counts['outward_clear_large_target']+=1
     if len(examples)<6:examples.append(dict(time=r['trajectory_time'],target=target,focus=sp.get('obstacle'),focus_predicted_gap=own['predicted_trigger_distance'],phase_age=sp.get('phase_age'),phase_duration=sp.get('duration')))
   goals=np.array(s['goals']);speed=float(np.linalg.norm(goals[1,:2]-goals[0,:2])/s['config']['dt'])
   if speed<.09:counts['nominal_speed_below_fixed_motion_floor']+=1
   if it.get('mode')=='rejected_low_motion':counts['support_rejected_low_motion']+=1
   if it.get('mode')=='rejected_low_motion' and speed<.09:counts['support_rejected_low_motion_with_slow_nominal']+=1
 mechanisms[str(i)]=dict(counts=counts,examples=examples,sent_packets=len(sent),source_linked=len(messages),sent_active=sum(r['active'] for r in messages.values()),sent_active_no_valid_spatial_reference=sum(r['active'] and r['spatial_mode']=='no_valid_spatial_reference' for r in messages.values()),sent_active_without_adopted_reference=sum(r['active'] and not r['intent_adopted'] for r in messages.values()),qualification_first_seen_counterfactual_reasons=Counter(r['reason'] for r in messages.values()),qualification_scope='First trace exposing the sent source, not exact publication-time qualification; no closed-loop claim',source_mismatches=sum(not r['source_packet_equal'] for r in messages.values()))
 all_replay.extend(messages.values())
 print('MECHANISM',i,mechanisms[str(i)],flush=True)
(O/'mechanisms.json').write_text(json.dumps(mechanisms,indent=2)+'\n')
with (O/'sent_source_links.jsonl').open('w') as f:
 for r in all_replay:f.write(json.dumps(r)+'\n')
