"""Replay soft cross-sections on exact worker inputs; not a safety certificate."""
import json
from pathlib import Path
import numpy as np
from mpc_dcbf_cached_solver import progress_targets,progress_obstacles,obstacle_batch,ellipse_section_offsets


def audit(directory):
    root=Path(directory);meta=json.loads((root/'run_metadata.json').read_text());enabled=bool(meta.get('spatial_section_candidates',False));checked=0;maximum=0.;errors=[]
    for file in root.glob('tb3_*_solver_trace.jsonl'):
        seen=set()
        for e in map(json.loads,file.open()):
            local=e['manager'].get('local_worker',{});r=local.get('record',{});seq=local.get('sequence');s=r.get('spatial_pass',{});recorded=s.get('section_geometry')
            if not r or seq in seen:continue
            seen.add(seq)
            if recorded is None:continue
            if not enabled:errors.append(dict(robot=file.stem,sequence=seq,error='Unexpected section mode'));continue
            if r.get('spatial_timeout_carry'):continue
            v=r['input_snapshot'];cfg=v['config'];g=np.asarray(v['goals']);dt=cfg['dt'];steps=max(cfg['horizon'],round(cfg.get('spatial_preview_seconds',8.)/dt));times=np.arange(steps+1)*dt;targets=progress_targets(g,times,dt)
            active=[o for o in v['obstacles'] if o['name']!='inactive' and not o.get('peer')];packed=obstacle_batch(progress_obstacles(active,times,cfg),steps+1,cfg['gamma']);k=next(i for i,o in enumerate(active) if o['name']==s['obstacle'])
            a=packed.axes[k]*(1+cfg['margin']/packed.axes[k,:,1,None]);f=g[-1,:2]-g[-2,:2];f/=np.linalg.norm(f);normal=np.array([-f[1],f[0]])
            computed=ellipse_section_offsets(targets,packed.centers[k],a,packed.cosine[k],packed.sine[k],normal)
            diff=max(abs(computed[key]-recorded[key]) for key in computed);maximum=max(maximum,diff)
            if diff>1e-8:errors.append(dict(robot=file.stem,sequence=seq,error='Section source mismatch',difference=diff))
            if s['mode']=='side_shift_hold' and not s.get('kept'):
                base=computed['positive' if s['side']>0 else 'negative'];levels=cfg['spatial_lateral_extras'];allowed=[base+x for x in levels[:-1]]+[max(base,s['lateral_support_max'])+levels[-1]]
                if min(abs(abs(s['target_offset'])-x) for x in allowed)>1e-8:errors.append(dict(robot=file.stem,sequence=seq,error='Target not one of section/fallback candidates'))
            checked+=1
    return dict(passed=not errors,enabled=enabled,applicable=checked>0,checked_sections=checked,maximum_source_difference=maximum,error_count=len(errors),first_error=errors[0] if errors else None,scope=__doc__)
