#!/usr/bin/env python3
"""Aggregate the fixed five-robot/two-actor development batch, retaining failures."""
import argparse
import hashlib
import json
from pathlib import Path
from run_cbf_five_two_actor_validation import plan


def analyze(directory):
    registration=json.loads((directory/'pre_registration.json').read_text());summary=json.loads((directory/'five_two_actor_summary.json').read_text())
    assert len(summary['cases'])==3 and summary['completed']==3
    totals=dict(normal_first_steps=0,uncertified_other_commands=0,full_current_candidates=0,first_step_candidates=0,worker_inputs=0,successor_witnesses=0,focus_handoffs=0)
    for c in summary['cases']:
        d=directory/c['case'];e=json.loads((d/'evaluation.json').read_text());m=e['active_motion']
        assert not e['failure'] and e['five_two_actor_profile']['passed'] and e['own_scan_only'] and e['no_truth_input_passed']
        assert len(m['pairs'])==10 and m['robot_actor_pairs']==10
        a=json.loads((d/'first_step_audit.json').read_text());w=json.loads((d/'worker_model_audit.json').read_text());assert a['passed'] and w['passed']
        assert json.loads((d/'metrics_audit.json').read_text())['passed']
        totals['normal_first_steps']+=a['checked_adopted_first_steps'];totals['uncertified_other_commands']+=a['uncertified_other_statuses']
        totals['full_current_candidates']+=w['full_current_candidates'];totals['first_step_candidates']+=w['first_step_only_candidates'];totals['worker_inputs']+=w['linked_worker_inputs']
        g=json.loads((d/'successor_witness_audit.json').read_text());h=json.loads((d/'focus_handoff_audit.json').read_text());assert len(g)==len(h)==5
        assert all(r['passed'] for r in list(g.values())+list(h.values()))
        totals['successor_witnesses']+=sum(r['checked_backup_witnesses'] for r in g.values());totals['focus_handoffs']+=sum(r['event_count'] for r in h.values())
        c['all_external_geometry_and_required_passes']=all(r['checks']['all_actor_geometry_and_required_passes'] for r in m['robots'].values())
        c['all_peer_proxy_clearance_positive']=m['checks']['sampled_peer_proxy_clearance_positive'] and m['checks']['linear_swept_peer_proxy_clearance_positive']
        c['fault_stops']=sum(r['fault_stops'] for r in c['robots'].values())
        c['publication_p95_ms']={n:s['timing_p95_ms'] for n,s in e['robot_statistics'].items()}
        c['handoff_counts']={n:r['event_count'] for n,r in h.items()}
    summary.update(source_commit=registration['source_commit'],date='2026-12-12',unit_checks=432,audits=totals,
        valid_runs=3,startup_failures_retained=1,external_geometry_and_required_passes=sum(c['all_external_geometry_and_required_passes'] for c in summary['cases']),
        peer_proxy_clearance_positive=sum(c['all_peer_proxy_clearance_positive'] for c in summary['cases']),fault_stops=sum(c['fault_stops'] for c in summary['cases']),
        evidence='四脚本对比证据/五机双障验证_2026-12-12_v2',startup_failure_evidence='四脚本对比证据/五机双障准备_2026-12-12/five_double_6103',
        controller_and_mpc_code_unchanged_from='4ea38ee',qualified_for_display=False,raw_results_uploaded=False,
        interpretation='Three complete runs passed all declared robot/actor geometry/passing and peer proxy-clearance checks with zero fault-stop commands. All failed final relative formation recovery; upper robots retained large nominal tracking errors and some low-speed episodes. Not a claim of physical safety or of a pure computation bottleneck.',
        next_task='Read-only diagnose upper-robot support/active-reference/return chain on these same inputs, then minimal protected recovery repair; no third actor or curve expansion yet.')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x') as f:json.dump(analyze(a.directory),f,indent=2,allow_nan=False)
