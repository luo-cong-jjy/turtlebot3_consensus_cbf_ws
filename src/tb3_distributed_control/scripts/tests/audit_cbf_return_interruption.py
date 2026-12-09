#!/usr/bin/env python3
"""Reconstruct retained and fresh return candidates on the original source inputs."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from audit_cbf_closed_gate_returns import bank, sha
from mpc_dcbf_cached_solver import progress_obstacles


def forecast_stamp(snapshot):
    return max(
        (o.get('guidance_motion') or {}).get('stamp', 0.)
        for o in snapshot['obstacles'] if not o.get('peer', False) and o['name'] != 'inactive'
    )


def descriptor(proposal, age):
    return dict(age=age, duration=proposal[8], y0=proposal[9], dy0=proposal[10], target=proposal[11])


def selected_age(previous, current):
    old_stamp = forecast_stamp(previous['input_snapshot'])
    new_stamp = forecast_stamp(current['input_snapshot'])
    elapsed = new_stamp - old_stamp if new_stamp > old_stamp > 0 else current['input_snapshot']['config']['dt']
    proposal = previous['intent_proposal']
    return proposal[2] - proposal[7] + elapsed


def explain_clearance_change(previous, current, evaluated, focus):
    """Compare one absolute preview node, changing pose, centre and shape in turn."""
    old_proposal = previous['intent_proposal']
    old_snap = previous['input_snapshot']
    new_snap = current['input_snapshot']
    dt = new_snap['config']['dt']
    new_step = round(evaluated['candidates'][-1]['worst_soft_time'] / dt)
    shift = selected_age(previous, current) - (old_proposal[2] - old_proposal[7])
    old_step = new_step + round(shift / dt)
    assert abs((old_step-new_step)*dt-shift) < 1e-8
    old_bank = bank(old_snap, focus, retained=descriptor(old_proposal, old_proposal[2]-old_proposal[7]))
    name = evaluated['candidates'][-1]['worst_soft_obstacle']
    stages = []
    models = []
    for snap, result, step in [(old_snap, old_bank, old_step), (new_snap, evaluated, new_step)]:
        obstacle = next(o for o in snap['obstacles'] if o['name'] == name)
        times = np.arange(result['soft_steps']+1)*dt
        ext = progress_obstacles([obstacle], times, snap['config'])[0]
        motion = obstacle['guidance_motion']
        assert motion['weights'] == [1.] and motion['models'][0]['mode'] == 'cv'
        models.append(motion['models'][0])
        stages.append((result['states'][-1, step, :2], ext['prediction_centers'][step],
                       np.r_[ext['prediction_axes'][step], ext['prediction_angles'][step]]))
    margin = new_snap['config']['margin']

    def clearance(pose, center, shape):
        a, b, angle = shape
        dx, dy = pose-center
        c, s = np.cos(angle), np.sin(angle)
        local = np.array([c*dx+s*dy, -s*dx+c*dy])
        return float(b*(np.sqrt(np.sum((local/[a,b])**2)+1e-12)-1)-margin)

    keys = ('robot_path', 'obstacle_center', 'ellipse_axes_and_angle')
    contribution = dict.fromkeys(keys, 0.)
    for order in permutations(range(len(keys))):
        stage = list(stages[0])
        last = clearance(*stage)
        for k in order:
            stage[k] = stages[1][k]
            new_h = clearance(*stage)
            contribution[keys[k]] += (new_h-last)/6
            last = new_h
    before, after = (clearance(*stage) for stage in stages)
    assert abs(after - evaluated['candidates'][-1]['external_preview_min_h']) < 1e-9
    assert abs(after-before-sum(contribution.values())) < 1e-12
    previous_model, current_model = models
    position = np.asarray(current_model['position']) - np.asarray(previous_model['position'])
    previous_velocity = np.asarray(previous_model['velocity'])
    velocity = np.asarray(current_model['velocity']) - previous_velocity
    innovation = position - shift * previous_velocity
    velocity_extension = new_step * dt * velocity
    change = stages[1][1] - stages[0][1]
    assert np.max(np.abs(change - innovation - velocity_extension)) < 1e-9
    return dict(obstacle=name, previous_relative_time=old_step*dt, current_relative_time=new_step*dt,
                previous_h_at_current_worst_node=before, current_h=after, contribution=contribution,
                center_shift_norm=float(np.linalg.norm(change)),
                current_center_innovation_norm=float(np.linalg.norm(innovation)),
                velocity_difference_norm=float(np.linalg.norm(velocity)),
                velocity_extension_norm=float(np.linalg.norm(velocity_extension)))


def audit_case(case, source_manifest):
    counts = Counter()
    starts = []
    reversals = []
    files = {}
    admission_path = case / 'admission_stage_admission.json'
    groups = defaultdict(list)
    for event in json.loads(admission_path.read_text())['events']:
        groups[int(event['robot'])].append(event['sequence'])
    inputs = [admission_path]
    for robot, episodes in groups.items():
        trace = case / f'tb3_{robot}_solver_trace.jsonl'
        intent = case / f'tb3_{robot}_intent_messages.jsonl'
        inputs.extend([trace, intent])
        records = {}
        with trace.open() as stream:
            for line in stream:
                e = json.loads(line)
                w = e['manager'].get('local_worker', {})
                rec = w.get('record')
                if rec:
                    records.setdefault(w['sequence'], dict(record=rec, time=e['trajectory_time']))
        sent = defaultdict(list)
        with intent.open() as stream:
            for line in stream:
                msg = json.loads(line)
                if msg['direction'] == 'sent':
                    sent[msg['source_sequence']].append(msg['packet'][6])
        for seq in episodes:
            item = records[seq]
            record = item['record']
            spatial = record['spatial_pass']
            focus = spatial['obstacle']
            choice = spatial['return_admission']['selected_duration']
            fresh = bank(record['input_snapshot'], focus)['candidates']
            selected = next(c for c in fresh if c['duration'] == choice)
            assert selected['qualified_with_nonnegative_nodes']
            assert abs(selected['external_preview_min_h']-spatial['extended_preview_min_h']) < 1e-9
            starts.append(dict(case=case.name, robot=robot, sequence=seq, time=item['time'],
                               selected=selected, sent_phase=sent[seq]))
            counts['starts_reconstructed'] += 1
            for j in range(seq + 1, seq + 6):
                if j not in records:
                    counts['missing_followup_source'] += 1
                    break
                current = records[j]['record']
                previous = records[j-1]['record']
                sp = current.get('spatial_pass', {})
                prev_sp = previous.get('spatial_pass', {})
                proposal = previous.get('intent_proposal')
                if (not proposal or proposal[6] != 2 or sp.get('obstacle') != focus
                        or prev_sp.get('obstacle') != focus
                        or current.get('preview_budget_hit') or current.get('spatial_timeout_carry')
                        or sp.get('mode') not in ('return', 'side_shift_hold')):
                    counts['other_followup_end'] += 1
                    break
                result = bank(current['input_snapshot'], focus, retained=descriptor(proposal, selected_age(previous, current)))
                options = result['candidates']
                old = options[-1]
                assert old['kind'] == 'retained'
                fresh_count = sum(c['local_screen_qualified'] for c in options[:-1])
                assert sp['return_full_qualified'] == fresh_count
                if sp['mode'] == 'return' and sp['kept']:
                    assert abs(old['external_preview_min_h']-sp['extended_preview_min_h']) < 1e-9
                    counts['retained_curve_logs_matched'] += 1
                if sp['mode'] == 'side_shift_hold':
                    counts['early_reversals'] += 1
                    sample = dict(case=case.name, robot=robot, start_sequence=seq,
                                  sequence=j, time=records[j]['time'], focus=focus,
                                  old=old, fresh=options[:-1], observed_outward_margin=sp['extended_preview_min_h'],
                                  previous_accepted_return_margin=prev_sp['extended_preview_min_h'],
                                  initial_selected_margin=selected['external_preview_min_h'],
                                  return_branch_available=sp['return_gate']['eligible'],
                                  clearance_change=explain_clearance_change(previous, current, result, focus),
                                  outbound_sent_at_switch=1 in sent[j],
                                  outbound_sent_before_next_return=False)
                    for after in range(j, min(j+6, max(records)+1)):
                        following = records.get(after, {}).get('record', {}).get('intent_proposal')
                        if not following or following[6] != 1:
                            break
                        if 1 in sent[after]:
                            sample['outbound_sent_before_next_return'] = True
                    reversals.append(sample)
                    break
    for path in inputs:
        actual = sha(path)
        assert source_manifest[f'全部验证/{case.name}/{path.name}']['sha256'] == actual
        files[str(path.resolve())] = actual
    return counts, starts, reversals, files


def audit(root, manifest):
    source = json.loads(Path(manifest).read_text())['files']
    counts = Counter()
    starts = []
    reversals = []
    files = {}
    for case in sorted(Path(root).glob('V1_*')):
        if not (case / 'admission_stage_admission.json').exists():
            continue
        c, s, r, f = audit_case(case, source)
        counts.update(c)
        starts.extend(s)
        reversals.extend(r)
        files.update(f)
    assert counts['starts_reconstructed'] == 19 and counts['early_reversals'] == 2
    return dict(counts=dict(counts), starts=starts, reversals=reversals, input_sha256=files,
                scope='Original input replay over the first five source cycles. No altered closed-loop execution.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.manifest)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
