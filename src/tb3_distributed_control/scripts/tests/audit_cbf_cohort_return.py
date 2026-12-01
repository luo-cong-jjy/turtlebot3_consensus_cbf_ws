"""Audit stored soft cohort curves; original validators certify sampled inputs."""
import argparse,json,math
from pathlib import Path
import numpy as np
from mpc_dcbf_cached_solver import sample_formation_intent


def audit(directory):
    root=Path(directory);enabled=bool(json.loads((root/'run_metadata.json').read_text()).get('intent_cohort_return',False))
    errors=[];checked=qualified=0;modes={};maximum=0.
    for file in root.glob('tb3_*_solver_trace.jsonl'):
        seen=set()
        for event in map(json.loads,file.open()):
            local=event['manager'].get('local_worker',{});r=local.get('record',{});seq=local.get('sequence')
            if not r or seq in seen:continue
            seen.add(seq);s=r.get('formation_intent',{});phase=s.get('phase_cohort')
            if not phase:continue
            if not enabled:errors.append(dict(error='Disabled cohort produced curve',robot=file.stem,sequence=seq));continue
            modes[phase['mode']]=modes.get(phase['mode'],0)+1
            if 'curve' not in phase:continue
            if r.get('spatial_timeout_carry'):continue
            c=phase['curve'];cfg=r['input_snapshot']['config'];n=cfg['horizon']
            p=[1.,0.,s['stamp'],0.,0.,0.,2. if c['returning'] else 1.,c['start'],c['duration'],c['y0'],c['dy0'],c['target']]
            y,dy=sample_formation_intent(p,s['stamp']+np.arange(n+1)*cfg['dt'])
            difference=max(float(np.max(abs(y-np.asarray(s['requested_displacement'])))),float(np.max(abs(dy-np.asarray(s['requested_rate'])))))
            maximum=max(maximum,difference)
            if difference>1e-9:errors.append(dict(error='Curve not linked to reference',robot=file.stem,sequence=seq,difference=difference))
            expected=math.sqrt(c['absolute_speed_bound']**2-c['nominal_speed']**2)
            _,rate=sample_formation_intent(p,np.linspace(c['start'],c['start']+c['duration'],2001))
            if abs(expected-c['rate_cap'])>1e-10 or abs(rate).max()>c['rate_cap']+1e-9 or c['peak_rate']+1e-9<abs(rate).max():
                errors.append(dict(error='Declared nominal lateral budget fails',robot=file.stem,sequence=seq))
            checked+=1;qualified+=int(s.get('adopted_reference',False))
    return dict(passed=not errors and (checked>0 if enabled else True),enabled=enabled,checked_curves=checked,
                qualified_references=qualified,modes=modes,maximum_reference_difference=maximum,error_count=len(errors),
                first_error=errors[0] if errors else None,scope=__doc__+' Nominal lateral rate bound is not a full robot reachability or physical safety guarantee.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(audit(args.directory),indent=2,allow_nan=False))
