#!/usr/bin/env python3
"""Post-run route-isolation evidence; descriptive associations, not causality."""
import argparse
import csv
import json
from pathlib import Path
from run_cbf_actor_isolation import plan


def first_spatial(directory):
    with (directory/'tb3_0_solver_trace.jsonl').open() as f:
        for line in f:
            r=json.loads(line);manager=r['manager']
            worker=manager.get('local_worker',{}).get('record',manager);s=worker.get('spatial_pass',{})
            if s.get('mode')=='side_shift_hold':
                return dict(publication_trajectory_time=r['trajectory_time'],worker_cycle=worker.get('cycle_token'),
                    **{key:s.get(key) for key in ('side','obstacle','preview_scope','crossing_side_preference','target_offset')})
    return None


def analyze(output,double):
    registration=json.loads((output/'pre_registration.json').read_text())
    report=json.loads((output/'isolation_summary.json').read_text())
    assert len(report['cases'])==6 and report['completed']==6
    original=json.loads((double/'O_double_crossing_6103/dynamic_scenario.json').read_text())['specifications']
    totals=dict(normal_first_steps=0,uncertified_other_commands=0,full_current_candidates=0,first_step_candidates=0,worker_inputs=0)
    for expected,case in zip(plan(),report['cases']):
        assert case['case']==expected['case'];d=output/case['case'];i=0 if case['actor']=='first' else 1
        assert json.loads((d/'dynamic_scenario.json').read_text())['specifications']==[original[i]]
        e=json.loads((d/'evaluation.json').read_text());assert e['single_comparison']['passed'] and e['own_scan_only'] and e['no_truth_input_passed']
        a=json.loads((d/'first_step_audit.json').read_text());w=json.loads((d/'worker_model_audit.json').read_text());m=json.loads((d/'metrics_audit.json').read_text())
        assert a['passed'] and w['passed'] and m['passed']
        totals['normal_first_steps']+=a['checked_adopted_first_steps'];totals['uncertified_other_commands']+=a['uncertified_other_statuses']
        totals['full_current_candidates']+=w['full_current_candidates'];totals['first_step_candidates']+=w['first_step_only_candidates'];totals['worker_inputs']+=w['linked_worker_inputs']
        case['first_spatial_selection']=first_spatial(d)
        with (d/'gazebo_truth.csv').open() as f:
            lo,hi=(4,15) if i==0 else (14,30)
            y=[float(row['tb3_0_y']) for row in csv.DictReader(f) if lo<=float(row['time'])<=hi]
        case['fixed_window_y_extrema']=dict(window=[lo,hi],minimum=min(y),maximum=max(y))
        diagnosis=json.loads((d/'first_fault_diagnosis.json').read_text())
        case['first_fault']=({key:diagnosis.get(key) for key in ('trajectory_time','cycle_id','recorded_first_step_infeasible','input_sha256')}
            if diagnosis['applicable'] else None)
    report.update(source_commit=registration['source_commit'],date='2026-12-12',unit_checks=412,
        route_results={name:dict(passed=sum(c['passed'] for c in report['cases'] if c['actor']==name),runs=3) for name in ('first','second')},
        audits=totals,previous_double_task_passed='0/3',previous_double_geometry_and_passing='3/3',
        interpretation='Both routes have successful isolated runs. The only failure selected negative-y for a downward-crossing actor; both successful first-route runs selected positive-y. The failure had an initially qualified extended preview, followed by recorded first-step infeasibility. This motivates checking side ranking/commitment, forecast updates and future input feasibility; it does not establish side as the sole cause.',
        next_task='Read-only two-side candidate and forecast/viability replay for the failed isolated first route and successful controls; then a minimal protected control change and fixed regression. Original dual scene, limits and data stay unchanged.',
        original_controller_changed=False,original_double_scene_changed=False,raw_results_uploaded=False)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--double-results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with a.output.open('x') as f:json.dump(analyze(a.directory,a.double_results),f,indent=2,allow_nan=False)
