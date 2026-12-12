#!/usr/bin/env python3
"""Independent five-robot/two-actor acceptance; truth never enters control.

All ten robot/actor pairs and ten robot pairs require positive proxy clearance.
Forward passing is required for predeclared nominally threatened robot/actor
pairs. A robot unthreatened by an actor need not overtake it or invent a detour.
Original motion, final position and relative-formation thresholds are reused.
"""
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from evaluate_cbf_active_motion import evaluate_motion
from evaluate_cbf_five_motion import evaluate_five

VERSION='five_robot_two_actor_v1_2026_12_12'
SCENARIO='active_five_double_crossing_v1'


def validate_scene(protocol,specs,scenario):
    config=Path(__file__).resolve().parents[1]/'config'
    if (scenario!=SCENARIO or protocol!=yaml.safe_load((config/'cbf_five_two_actor_protocol.yaml').read_text())
            or specs!=yaml.safe_load((config/'cbf_five_two_actor_scenarios.yaml').read_text())[SCENARIO]):
        raise ValueError('Frozen five-robot/two-actor protocol/scene required')
    offsets=np.asarray(protocol['robot_offsets']);result={}
    for spec in specs:
        delta=np.asarray(protocol['reference_start'])+offsets-spec['start']
        velocity=np.asarray(protocol['reference_velocity'])-spec['velocity'];square=float(velocity@velocity)
        t=np.clip(-delta@velocity/max(square,1e-15),0,protocol['duration'])
        distance=np.linalg.norm(delta+t[:,None]*velocity,axis=1)
        roles=(distance<protocol['body_radius']+spec['radius']).tolist()
        if roles!=protocol['actor_spatial_required'][spec['name']]:raise ValueError('Pretrial nominal CPA roles changed')
        result[spec['name']]=dict(closest_times=t.tolist(),closest_center_distances=distance.tolist(),spatial_required=roles)
    if np.any([v['spatial_required'] for v in result.values()],axis=0).tolist()!=protocol['spatial_required'][scenario]:
        raise ValueError('Robot role union changed')
    return result


def evaluate_five_multi(times,positions,actors,protocol,fault_counts=(0,0,0,0,0)):
    t=np.asarray(times,float);p=np.asarray(positions,float)
    if (len(t)<3 or p.shape!=(5,len(t),2) or len(actors)!=2 or len(fault_counts)!=5
            or not np.isfinite(t).all() or not np.isfinite(p).all() or not np.all(np.diff(t)>0)):
        return dict(passed=False,failed_checks=['invalid_five_multi_truth'])
    if any(np.shape(a['positions'])!=(len(t),2) or not np.isfinite(a['positions']).all() or not np.isfinite(a['radius']) or a['radius']<=0 for a in actors.values()):
        return dict(passed=False,failed_checks=['invalid_actor_truth'])
    if set(actors)!=set(protocol['actor_spatial_required']):raise ValueError('Actor role identities disagree')
    reports={};common=('truth_covers_motion_window','task_endpoint_fresh','no_sustained_standstill',
        'total_standstill_within_measurement_tolerance','no_crawling_time_avoidance','tracking_recovered','no_fault_stop')
    for i in range(5):
        local=dict(protocol,reference_start=(np.asarray(protocol['reference_start'])+protocol['robot_offsets'][i]).tolist())
        actor_reports={};spatial=[]
        for name,actor in actors.items():
            motion=evaluate_motion(t,p[i],actor['positions'],actor['radius'],local,fault_counts[i]);checks=motion['checks']
            required=bool(protocol['actor_spatial_required'][name][i]);spatial.append(required and checks['spatial_detour_observed'])
            geometry=checks['sampled_proxy_clearance_positive'] and checks['linear_swept_proxy_clearance_positive']
            actor_reports[name]=dict(motion=motion,nominally_threatened=required,
                accepted=bool(geometry and (not required or checks['passed_actor'])),
                forward_passing_required=required)
        checks={k:bool(all(a['motion']['checks'][k] for a in actor_reports.values())) for k in common}
        checks.update(all_actor_geometry_and_required_passes=all(a['accepted'] for a in actor_reports.values()),
            spatial_detour_required_satisfied=not any(protocol['actor_spatial_required'][n][i] for n in actors) or any(spatial))
        reports['tb3_'+str(i)]=dict(accepted=bool(all(checks.values())),checks=checks,
            failed_checks=[k for k,v in checks.items() if not v],actors=actor_reports)
    # Reuse the original ten-pair formulas, endpoint freshness and pair-error
    # threshold. Its single-actor robot-motion acceptance is not used here.
    first=next(iter(actors.values()));pair_protocol=dict(protocol,spatial_required={SCENARIO:[False]*5})
    peer=evaluate_five(t,p,np.asarray(first['positions']),first['radius'],pair_protocol,SCENARIO,fault_counts)
    checks=dict(all_robot_motion_accepted=all(r['accepted'] for r in reports.values()),
        **{k:peer['checks'][k] for k in ('sampled_peer_proxy_clearance_positive','linear_swept_peer_proxy_clearance_positive','relative_formation_recovered')})
    return dict(passed=bool(all(checks.values())),checks=checks,failed_checks=[k for k,v in checks.items() if not v],
        robots=reports,pairs=peer['pairs'],actor_count=2,robot_count=5,robot_actor_pairs=10,
        peer_proxy_clearance_min=peer['peer_proxy_clearance_min'],peer_linear_swept_proxy_clearance_min=peer['peer_linear_swept_proxy_clearance_min'],
        final_relative_formation_error=peer['final_relative_formation_error'],endpoint_sample_time=peer['endpoint_sample_time'],
        minimum_actor_proxy_clearance=min(a['motion']['linear_swept_proxy_clearance_min'] for r in reports.values() for a in r['actors'].values()),
        protocol=protocol,scope=__doc__)


def evaluate_run(directory,base_passed=None):
    path=Path(directory);meta=json.loads((path/'run_metadata.json').read_text());protocol=meta['active_protocol']
    expected_names=['tb3_'+str(i) for i in range(5)]
    offsets=np.array([[.4*np.cos(2*np.pi*i/5),.4*np.sin(2*np.pi*i/5)] for i in range(5)])
    if (meta['robot_names']!=expected_names or not meta.get('five_robot_experiment') or meta['trajectory_type']!='line'
            or meta['formation_radius']!=.4 or protocol.get('version')!=VERSION or not np.allclose(protocol['robot_offsets'],offsets,atol=1e-9)):
        raise ValueError('Explicit frozen radius=.4 five-robot/two-actor protocol required')
    specs=json.loads((path/'dynamic_scenario.json').read_text())['specifications'];qualification=validate_scene(protocol,specs,meta['dynamic_scenario'])
    source=path/'gazebo_truth.csv'
    if not source.exists():source=path/'active_truth.csv'
    if not source.exists():return dict(passed=False,failed_checks=['missing_independent_truth'])
    with source.open() as f:rows=list(csv.DictReader(f))
    columns=['time']+[n+'_'+axis for n in expected_names+[s['name'] for s in specs] for axis in ('x','y')]
    if not rows or any(c not in rows[0] for c in columns):return dict(passed=False,failed_checks=['missing_robot_or_actor_truth_columns'])
    t=[float(r['time']) for r in rows];positions=[[[float(r[n+'_x']),float(r[n+'_y'])] for r in rows] for n in expected_names]
    actors={s['name']:dict(radius=s['radius'],positions=[[float(r[s['name']+'_x']),float(r[s['name']+'_y'])] for r in rows]) for s in specs}
    faults=[];lo,hi=protocol['motion_window']
    for n in expected_names:
        file=path/(n+'.csv')
        if not file.exists():faults.append(None);continue
        with file.open() as f:faults.append(sum(lo<=float(r.get('evaluation_time',r['time']))<=hi and r['status'] not in ('ok','feasible_iterate','validated_one_step') for r in csv.DictReader(f)))
    result=evaluate_five_multi(t,positions,actors,protocol,faults)
    result.update(independent_truth_file=source.name,base_passed=base_passed,nominal_scene_qualification=qualification,
        controller_records_finalized=(path/'RESULTS_SAVED').exists())
    if not result['controller_records_finalized']:result['passed']=False;result['failed_checks'].append('controller_records_unfinalized')
    if base_passed is not None:result['passed']=bool(result['passed'] and base_passed)
    return result
