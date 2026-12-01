"""Cross-check actual leader histories against the declared speed task.

Recorded history row i contains the calculation from its predecessor at
predecessor logical time + dt. Never equate its pose to its current publish
stamp. This checks recorded samples and configured geometry, not safety.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from evaluate_cbf_five_motion import validate_scene


def audit(directory):
    root=Path(directory);meta=json.loads((root/'run_metadata.json').read_text())
    evaluation=json.loads((root/'evaluation.json').read_text());mode=evaluation['leader_speed_profile']
    speed=.15 if mode=='control' else .12
    assert mode in ('control','low_original','low_aligned')
    protocol=meta['active_protocol'];assert meta['leader_line_velocity']==speed
    assert protocol['reference_velocity']==[speed,0.]
    spec=json.loads((root/'dynamic_scenario.json').read_text())['specifications'][0]
    geometry=validate_scene(protocol,spec,meta['dynamic_scenario'])
    rows=list(csv.DictReader((root/'leader.csv').open()));checked=skipped=0;maximum=0.
    initial=np.asarray(meta['leader_initial_position'])
    for previous,current in zip(rows,rows[1:]):
        gap=float(current['trajectory_time'])-float(previous['trajectory_time'])
        if not .05<=gap<=.15:
            skipped+=1;continue
        logical=float(previous['trajectory_time'])+.1
        expected=[initial[0]+speed*logical,initial[1],0.,speed,0.,speed,0.]
        actual=[float(current[k]) for k in ('x0','y0','theta0','v0','w0','u0x','u0y')]
        difference=float(np.max(np.abs(np.asarray(actual)-expected)));maximum=max(maximum,difference)
        assert difference<1e-10,(current['trajectory_time'],actual,expected)
        checked+=1
    assert checked>350
    return dict(passed=True,mode=mode,leader_speed=speed,leader_samples_checked=checked,
                skipped_nonconsecutive_history=skipped,maximum_actual_history_difference=maximum,
                pretrial_geometry=geometry,scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(audit(args.directory),indent=2,allow_nan=False))
