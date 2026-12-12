#!/usr/bin/env python3
"""Evaluation-only multi-actor acceptance, sharing original single-motion rules.

Clearance and passing must cover EVERY actor. Common non-stopping/recovery
criteria stay unchanged. At least one spatial detour is required; a robot need
not add a redundant lane change for an actor already clear of its current path.
"""
import csv
import json
from pathlib import Path
from evaluate_cbf_active_motion import evaluate_motion


def evaluate_multi_motion(times,ego,actors,protocol,fault_stop_count=0):
    if not actors:raise ValueError('No actors supplied; empty safety checks cannot pass')
    reports={name:evaluate_motion(times,ego,item['positions'],item['radius'],protocol,fault_stop_count)
             for name,item in actors.items()}
    invalid=[name for name,r in reports.items() if 'checks' not in r]
    if invalid:return dict(passed=False,per_actor=reports,failed_checks=['invalid_actor_data:'+name for name in invalid])
    first=next(iter(reports.values()))
    common=('truth_covers_motion_window','task_endpoint_fresh','no_sustained_standstill',
            'total_standstill_within_measurement_tolerance','no_crawling_time_avoidance',
            'tracking_recovered','no_fault_stop')
    checks={key:bool(all(r['checks'][key] for r in reports.values())) for key in common}
    checks.update(sampled_proxy_clearance_positive=all(r['checks']['sampled_proxy_clearance_positive'] for r in reports.values()),
                  linear_swept_proxy_clearance_positive=all(r['checks']['linear_swept_proxy_clearance_positive'] for r in reports.values()),
                  passed_all_actors=all(r['checks']['passed_actor'] for r in reports.values()),
                  spatial_detour_observed=any(r['checks']['spatial_detour_observed'] for r in reports.values()))
    per_actor={name:dict(r,single_actor_rule_diagnostic_passed=r['passed'],
        passed=bool(r['checks']['sampled_proxy_clearance_positive'] and r['checks']['linear_swept_proxy_clearance_positive'] and r['checks']['passed_actor']),
        spatial_detour_required=False,acceptance_scope='This actor geometry/passing; stopping and recovery are shared overall requirements')
        for name,r in reports.items()}
    return dict(passed=bool(all(checks.values())),checks=checks,failed_checks=[k for k,v in checks.items() if not v],
        per_actor=per_actor,actor_count=len(reports),motion_window=first['motion_window'],
        sampled_proxy_clearance_min=min(r['sampled_proxy_clearance_min'] for r in reports.values()),
        linear_swept_proxy_clearance_min=min(r['linear_swept_proxy_clearance_min'] for r in reports.values()),
        total_standstill_seconds=first['total_standstill_seconds'],longest_standstill_seconds=first['longest_standstill_seconds'],
        minimum_rolling_speed=first['minimum_rolling_speed'],fault_stop_count=first['fault_stop_count'],
        endpoint_sample_time=first['endpoint_sample_time'],final_position_error=first['final_position_error'],
        spatial_requirement='any actor passage',passing_requirement='every actor',scope=__doc__)


def evaluate_run(directory,protocol=None,base_passed=None):
    path=Path(directory);meta=json.loads((path/'run_metadata.json').read_text())
    protocol=protocol or meta['active_protocol']
    if protocol.get('actor_pass_requirement')!='all' or protocol.get('spatial_detour_requirement')!='any':
        raise ValueError('Unsupported multi-actor acceptance aggregation')
    specs=json.loads((path/'dynamic_scenario.json').read_text())['specifications']
    names=[s['name'] for s in specs]
    if not protocol.get('multi_actor') or len(specs)!=2 or len(set(names))!=2 or meta['robot_names']!=['tb3_0'] or meta['trajectory_type']!='line':
        raise ValueError('Qualified two-actor protocol, unique actors, single robot and line reference required')
    source=path/'gazebo_truth.csv'
    if not source.exists():source=path/'active_truth.csv'
    if not source.exists():return dict(passed=False,failed_checks=['missing_independent_truth'])
    with source.open() as f:rows=list(csv.DictReader(f))
    required=['time','tb3_0_x','tb3_0_y']+[name+'_'+axis for name in names for axis in ('x','y')]
    if not rows or any(key not in rows[0] for key in required):
        return dict(passed=False,failed_checks=['missing_actor_truth_columns'])
    times=[float(r['time']) for r in rows];ego=[[float(r['tb3_0_x']),float(r['tb3_0_y'])] for r in rows]
    actors={s['name']:dict(radius=s['radius'],positions=[[float(r[s['name']+'_x']),float(r[s['name']+'_y'])] for r in rows]) for s in specs}
    faults=None
    if (path/'tb3_0.csv').exists():
        with (path/'tb3_0.csv').open() as f:
            lo,hi=protocol['motion_window']
            faults=sum(lo<=float(r.get('evaluation_time',r['time']))<=hi and r['status'] not in ('ok','feasible_iterate','validated_one_step') for r in csv.DictReader(f))
    result=evaluate_multi_motion(times,ego,actors,protocol,faults)
    result.update(protocol=protocol,source=str(path.resolve()),independent_truth_file=source.name,
                  controller_records_finalized=(path/'RESULTS_SAVED').exists(),base_passed=base_passed)
    if not result['controller_records_finalized']:
        result['passed']=False;result['failed_checks'].append('controller_records_unfinalized')
    if base_passed is not None:result['passed']=bool(result['passed'] and base_passed)
    return result
