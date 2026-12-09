#!/usr/bin/env python3
"""Recheck each recorded admission using the original candidate bank and source inputs."""
import argparse
from collections import Counter
import json

import numpy as np
from pathlib import Path

from audit_cbf_closed_gate_returns import bank, values
from mpc_dcbf_cached_solver import progress_obstacles, obstacle_batch, return_forecast_stability


def audit(directory):
    root = Path(directory)
    metadata = json.loads((root / 'run_metadata.json').read_text())
    enabled = metadata['spatial_return_admission']
    counts = Counter()
    events = []
    for trace in sorted(root.glob('tb3_*_solver_trace.jsonl')):
        records = {}
        with trace.open() as stream:
            for line in stream:
                event = json.loads(line)
                worker = event['manager'].get('local_worker', {})
                record = worker.get('record')
                if record is None:
                    continue
                seq = worker['sequence']
                entry = records.setdefault(seq, dict(record=record, time=event['trajectory_time'], accepted=False))
                entry['accepted'] |= worker['decision'] == 'accepted'

        published = {}
        intent_file = trace.with_name(trace.name.replace('_solver_trace', '_intent_messages'))
        with intent_file.open() as stream:
            for line in stream:
                message = json.loads(line)
                if message['direction'] == 'sent':
                    published[message['source_sequence']] = message['packet']

        for seq, entry in records.items():
            record = entry['record']
            spatial = record.get('spatial_pass', {})
            admission = spatial.get('return_admission')
            if admission is None:
                continue
            assert enabled and not record.get('preview_budget_hit') and not record.get('spatial_timeout_carry')
            counts['probes'] += 1
            current = admission['current']
            previous = admission['previous']
            snap = record['input_snapshot']
            dt = snap['config']['dt']
            focus = next(o for o in snap['obstacles'] if o['name'] == current['key'][0])
            assert seq == current['sequence'] and focus['guidance_motion']['stamp'] == current['stamp']
            replay = bank(snap, current['key'][0])
            expected = [c['duration'] for c in replay['candidates'] if c['qualified_with_nonnegative_nodes']]
            assert expected == current['qualified'], (root.name, trace.name, seq, expected, current)
            counts['probes_with_qualified_candidate'] += bool(expected)
            admitted = []
            if previous:
                gap = current['stamp'] - previous['stamp']
                if seq == previous['sequence'] + 1 and 0 < gap <= 1.5 * dt + 1e-8 and current['key'] == previous['key']:
                    admitted = sorted(set(expected).intersection(previous['qualified']))
                prev_entry = records.get(previous['sequence'])
                if prev_entry:
                    prev_admission = prev_entry['record'].get('spatial_pass', {}).get('return_admission')
                    assert prev_admission and prev_admission['current'] == previous
                    counts['linked_previous_source'] += 1
                else:
                    counts['previous_source_not_received'] += 1
            if snap['config'].get('spatial_return_stability', False):
                assert admission['model_persistent'] == admitted
                if admitted:
                    assert previous and records.get(previous['sequence'])
                    old_snap = records[previous['sequence']]['record']['input_snapshot']
                    active = [o for o in snap['obstacles'] if o['name']!='inactive' and not o.get('peer')]
                    old_active = [o for o in old_snap['obstacles'] if o['name']!='inactive' and not o.get('peer')]
                    times = np.arange(replay['soft_steps']+1)*dt
                    soft = obstacle_batch(progress_obstacles(active, times, snap['config']), len(times))
                    h = values(replay['states'], soft, snap['config']['margin'])
                    measured = return_forecast_stability(replay['states'], h, active,
                        dict(stamp=previous['stamp'], obstacles=old_active), current['stamp'], snap['config'])
                    logged = admission['forecast_stability']
                    assert logged['assessed'] == measured['assessed']
                    if measured['assessed']:
                        np.testing.assert_allclose(logged['reserved_min_h'], measured['reserved_min_h'], atol=1e-9, rtol=0)
                        admitted = [length for k,length in enumerate([c['duration'] for c in replay['candidates']])
                                    if length in admitted and measured['reserved_min_h'][k]>=.01]
                        counts['reserve_assessments'] += 1
                    else:
                        admitted = []
                    if admission['model_persistent'] and not admitted:counts['reserve_deferred_sets'] += 1
                else:
                    assert admission['forecast_stability'] is None
            assert admitted == admission['admitted']
            counts['probes_with_persistent_candidate'] += bool(admitted)
            selected = admission.get('selected_duration')
            if selected is None:
                continue
            assert selected in admitted and spatial['mode'] == 'return' and not spatial['return_gate']['eligible']
            proposal = record['intent_proposal']
            assert proposal[6] == 2 and proposal[8] == selected
            sent = published.get(seq)
            if sent is not None:
                assert sent == proposal
            counts['selected_local_return'] += 1
            counts['selected_worker_accepted'] += int(entry['accepted'])
            counts['selected_request_sent'] += int(sent is not None)
            events.append(dict(robot=trace.name.split('_')[1], time=entry['time'],
                               sequence=seq, duration=selected, accepted_worker=entry['accepted'],
                               sent_return_request=sent is not None))
    return dict(passed=not enabled or counts['probes'] > 0, enabled=enabled,
                counts=dict(counts), events=events, scope=__doc__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case')
    args = parser.parse_args()
    result = audit(args.case)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(not result['passed'])
