"""Check handoff source identities and original trigger conditions, offline."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'纯仿真代码'))
from mpc_dcbf_cached_solver import barrier_values


def audit(directory,robot='tb3_0'):
    events=[];errors=[];seen=set()
    with (directory/(robot+'_solver_trace.jsonl')).open() as f:
        for line in f:
            e=json.loads(line);w=e['manager'].get('local_worker',{}).get('record',{});r=w.get('spatial_pass',{}).get('focus_handoff')
            if r is None or w['cycle_token'] in seen:continue
            seen.add(w['cycle_token']);s=w['input_snapshot'];obs=s['obstacles'];names=[o['name'] for o in obs]
            if r['from_obstacle'] not in names or r['to_obstacle'] not in names:errors.append('Missing handoff identity');continue
            h=barrier_values(np.array(s['state'])[None,:],obs,s['config']['margin'])[:,0]
            if abs(h[names.index(r['from_obstacle'])]-r['from_h'])>1e-9 or abs(h[names.index(r['to_obstacle'])]-r['to_h'])>1e-9:errors.append('Handoff h mismatch')
            if not s['config'].get('spatial_focus_handoff') or not r['activation']['triggered'] or not r['from_h']>s['config']['spatial_activation_threshold'] or not r['to_h']+.05<r['from_h']:errors.append('Handoff predicate mismatch')
            events.append(dict(cycle=w['cycle_token'],publication_time=e['trajectory_time'],handoff=r))
    return dict(passed=not errors,events=events,event_count=len(events),errors=errors,scope=__doc__,limits='Reference selection audit; all-obstacle numerical safety audited separately; not physical or recursive safety')
