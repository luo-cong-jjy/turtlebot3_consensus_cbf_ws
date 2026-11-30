#!/usr/bin/env python3
"""Audit recorded normal command increments; fault zeros stay uncertified.

Wheel quantities are command targets at nominal dt=.1, L=.16, not measured
wheel acceleration or a continuous-time/physical safety certificate.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def audit(directory):
    path = Path(directory)
    metadata = json.loads((path / 'run_metadata.json').read_text())
    errors = []; checked = 0; other = 0; missing = 0; enabled = set()
    maxima = np.zeros(3); previous_difference = 0.; linked = 0
    for trace in sorted(path.glob('tb3_*_solver_trace.jsonl')):
        last = None
        for line in trace.open():
            row = json.loads(line)
            snapshot = row.get('manager', {}).get('input_snapshot')
            if snapshot is None:
                missing += 1
                last = row
                continue
            cfg = snapshot['config']; active = bool(cfg['delta_limit'])
            enabled.add(active)
            control = np.asarray(row['command'], dtype=float)
            previous = np.asarray(snapshot['previous'], dtype=float)
            if last is not None and row['cycle_id'] == last['cycle_id'] + 1:
                difference = float(np.max(np.abs(previous - np.asarray(last['command']))))
                previous_difference = max(previous_difference, difference); linked += 1
                if difference > 1e-10:
                    errors.append(dict(robot=trace.stem, cycle=row['cycle_id'], error='previous command linkage', difference=difference))
            delta = np.abs(control - previous)
            wheel = float(max(abs((control-previous)[0] - .08*(control-previous)[1]),
                              abs((control-previous)[0] + .08*(control-previous)[1])))
            if row['status'] in ('ok', 'feasible_iterate', 'validated_one_step'):
                checked += 1; maxima = np.maximum(maxima, [delta[0], delta[1], wheel])
                if active and (delta[0] > cfg['delta_v'] + 2e-6 or delta[1] > cfg['delta_w'] + 2e-6):
                    errors.append(dict(robot=trace.stem, cycle=row['cycle_id'], error='normal body increment bound', increment=delta.tolist()))
                if active and wheel > cfg['delta_v'] + .08*cfg['delta_w'] + 2.16e-6:
                    errors.append(dict(robot=trace.stem, cycle=row['cycle_id'], error='nominal wheel target increment', increment=wheel))
            else:
                other += 1
            last = row
    recorded = metadata.get('delta_limit')
    if enabled != {recorded}:
        errors.append(dict(error='metadata/snapshot delta configuration mismatch', metadata=recorded, snapshots=sorted(enabled)))
    return dict(passed=not errors and checked > 0 and missing == 0, delta_limit=recorded,
                normal_commands_checked=checked, uncertified_other_statuses=other,
                missing_snapshots=missing, linked_previous_commands=linked,
                maximum_previous_command_difference=previous_difference,
                maximum_normal_delta_v=float(maxima[0]), maximum_normal_delta_w=float(maxima[1]),
                maximum_nominal_wheel_target_increment=float(maxima[2]),
                errors=errors, interpretation=__doc__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('directory'); parser.add_argument('--output', required=True)
    args = parser.parse_args(); output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    result = audit(args.directory)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result['passed'] else 1)
