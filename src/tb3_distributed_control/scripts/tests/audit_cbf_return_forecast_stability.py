#!/usr/bin/env python3
"""Offline admission sensitivity to the last aligned forecast update.

The factor-one reserve is an explicit development choice, not a calibrated
uncertainty bound. All computations use already available previous inputs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from audit_cbf_closed_gate_returns import bank, sha, values
from audit_cbf_return_interruption import forecast_stamp
from mpc_dcbf_cached_solver import progress_obstacles, obstacle_batch, return_forecast_stability


def stability_margin(current_values, previous_values):
    if current_values.shape != previous_values.shape:
        raise ValueError('Aligned forecasts must have equal shape')
    # Hold the current candidate path fixed while changing the obstacle model.
    return np.min(current_values - np.abs(current_values - previous_values), axis=(0, 2))


def probe(record, previous_record):
    snap = record['input_snapshot']
    old = previous_record['input_snapshot']
    focus = record['spatial_pass']['return_admission']['current']['key'][0]
    result = bank(snap, focus)
    current_obs = [o for o in snap['obstacles'] if o['name'] != 'inactive' and not o.get('peer')]
    old_by_name = {o['name']: o for o in old['obstacles'] if o['name'] != 'inactive' and not o.get('peer')}
    if set(old_by_name) != {o['name'] for o in current_obs}:
        return dict(assessed=False, reason='external_track_set_changed')
    dt = snap['config']['dt']
    elapsed = forecast_stamp(snap) - forecast_stamp(old)
    if not 0 < elapsed <= 1.5*dt+1e-8:
        return dict(assessed=False, reason='forecast_timestamps_not_consecutive')
    times = np.arange(result['soft_steps']+1)*dt
    new_extended = progress_obstacles(current_obs, times, snap['config'])
    new_batch = obstacle_batch(new_extended, len(times), snap['config']['gamma'])
    new_values = values(result['states'], new_batch, snap['config']['margin'])
    measured = return_forecast_stability(result['states'], new_values, current_obs,
        dict(stamp=forecast_stamp(old), obstacles=list(old_by_name.values())),
        forecast_stamp(snap), snap['config'])
    assert measured['assessed']
    common = times + elapsed <= times[-1] + 1e-8
    old_extended = progress_obstacles([old_by_name[o['name']] for o in current_obs], times[common]+elapsed, old['config'])
    old_batch = obstacle_batch(old_extended, int(common.sum()), old['config']['gamma'])
    old_values = values(result['states'][:, common], old_batch, old['config']['margin'])
    reserved = np.minimum(new_values.min(axis=(0,2)), stability_margin(new_values[:,:,common], old_values))
    assert np.max(abs(reserved-np.asarray(measured['reserved_min_h']))) < 1e-10
    candidates = []
    for j,candidate in enumerate(result['candidates']):
        assert abs(new_values[:,j].min()-candidate['external_preview_min_h']) < 1e-10
        candidates.append(dict(duration=candidate['duration'], original_qualified=candidate['qualified_with_nonnegative_nodes'],
                               current_min_h=candidate['external_preview_min_h'], reserved_min_h=float(reserved[j]),
                               stable_qualified=bool(candidate['qualified_with_nonnegative_nodes'] and reserved[j]>=.01)))
    return dict(assessed=True, candidates=candidates)


def audit(root, manifest):
    protected = json.loads(Path(manifest).read_text())['files']
    counts = Counter()
    events = []
    inputs = {}
    for case in sorted(Path(root).glob('V1_*')):
        if not (case/'admission_stage_admission.json').exists():
            continue
        source = case/'admission_stage_admission.json'
        selected = {(int(e['robot']),e['sequence']):e for e in json.loads(source.read_text())['events']}
        files = [source]
        for robot in range(5):
            f = case/f'tb3_{robot}_solver_trace.jsonl'
            files.append(f)
            records = {}
            with f.open() as stream:
                for line in stream:
                    ev = json.loads(line)
                    w = ev['manager'].get('local_worker',{})
                    if w.get('record'):
                        records.setdefault(w['sequence'], w['record'])
            for seq,record in records.items():
                admission = record.get('spatial_pass',{}).get('return_admission')
                if not admission:
                    continue
                counts['original_probes'] += 1
                previous = admission['previous']
                if not previous:
                    counts['first_probe_without_predecessor'] += 1
                    continue
                previous_record = records.get(previous['sequence'])
                if previous_record is None:
                    counts['missing_predecessor_record'] += 1
                    continue
                if not admission['current']['qualified']:
                    counts['no_current_model_qualified_duration'] += 1
                    continue
                result = probe(record, previous_record)
                counts['assessed_updates'] += result['assessed']
                if not result['assessed']:
                    counts[result['reason']] += 1
                    continue
                remaining = [c['duration'] for c in result['candidates'] if c['stable_qualified'] and c['duration'] in admission['admitted']]
                counts['persistent_sets_before_reserve'] += bool(admission['admitted'])
                counts['persistent_sets_after_reserve'] += bool(remaining)
                if (robot,seq) in selected:
                    counts['selected_events_assessed'] += 1
                    chosen = next(c for c in result['candidates'] if c['duration']==selected[(robot,seq)]['duration'])
                    counts['selected_duration_kept'] += chosen['stable_qualified']
                    events.append(dict(case=case.name,robot=robot,sequence=seq,time=selected[(robot,seq)]['time'],
                                       actual_selected=chosen,stable_admitted=remaining,candidates=result['candidates']))
        for path in files:
            digest = sha(path)
            assert protected[f'全部验证/{case.name}/{path.name}']['sha256']==digest
            inputs[str(path.resolve())] = digest
    return dict(counts=dict(counts),events=events,input_sha256=inputs,scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('manifest',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();result=audit(a.root,a.manifest)
    with a.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False)
