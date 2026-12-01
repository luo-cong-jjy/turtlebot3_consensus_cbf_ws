"""Check recorded current-command branch inputs, not future execution promises."""
import argparse,json,math
from pathlib import Path
import numpy as np


def audit(directory):
    root=Path(directory);meta=json.loads((root/'run_metadata.json').read_text())
    enabled=bool(meta.get('intent_current_direction',False));errors=[];checked=adopted=rejected=split=slow=excluded=0
    for file in root.glob('tb3_*_solver_trace.jsonl'):
        seen=set()
        for event in map(json.loads,file.open()):
            local=event['manager'].get('local_worker',{});r=local.get('record',{});seq=local.get('sequence')
            if not r or seq in seen:continue
            seen.add(seq);s=r.get('formation_intent',{});snap=r.get('input_snapshot',{})
            if bool(snap.get('config',{}).get('intent_current_direction',False))!=enabled:
                errors.append(dict(robot=file.stem,sequence=seq,error='configuration mismatch'))
            if not enabled:continue
            current=max((o.get('coordination_stamp',0.) for o in snap.get('obstacles',[]) if o.get('peer')),default=0.)
            if r.get('spatial_timeout_carry') or abs(current-s.get('stamp',0.))>1e-8:
                excluded+=1;continue # cached diagnostics are not a new current rollout
            if 'direction_source' not in s:continue # inactive or preview abstained before rollout
            checked+=1;cfg=snap['config'];previous=np.asarray(snap['previous']);initial=s['direction_initial_reverse']
            if abs(previous[0])>1e-6:
                if s['direction_source']!='issued_command' or initial!=(previous[0]<0):
                    errors.append(dict(robot=file.stem,sequence=seq,error='current branch not based on issued command'))
            elif s['direction_source']!='qualified_first_branch':
                errors.append(dict(robot=file.stem,sequence=seq,error='zero-command hint source'))
            states=np.asarray(s['reference_states']);controls=np.asarray(s['reference_controls']);goals=np.asarray(snap['goals'])
            feed=(goals[-1,:2]-goals[-2,:2])/cfg['dt'];speed=np.linalg.norm(feed);forward=feed/speed;normal=np.array([-forward[1],forward[0]])
            reverse=initial;branches=[]
            for j in range(cfg['horizon']):
                along=float((goals[j+1,:2]-states[j,:2])@forward);across=float((states[j,:2]-goals[j+1,:2])@normal)
                velocity=np.clip(speed+.6*along,.10,snap['bounds'][1])*forward+(s['requested_rate'][j+1]+1.2*(s['requested_displacement'][j+1]-across))*normal
                facing=math.cos(math.atan2(velocity[1],velocity[0])-states[j,2])
                reverse=bool(snap['bounds'][0]<0 and (facing<-.25 or reverse and facing<.25));branches.append(reverse)
            if s['direction_first_reverse']!=branches[0] or s['direction_terminal_reverse']!=branches[-1]:
                errors.append(dict(robot=file.stem,sequence=seq,error='first/terminal chart replay mismatch'))
            if bool(s['direction_hint_updated'])!=bool(s.get('adopted_reference',False)):
                errors.append(dict(robot=file.stem,sequence=seq,error='rejected reference updates hint'))
            adopted+=int(s.get('adopted_reference',False));rejected+=int(not s.get('adopted_reference',False))
            split+=int(branches[0]!=branches[-1]);slow+=int(bool(s.get('adopted_reference')) and abs(controls[0,0])<.075)
    return dict(passed=not errors and (checked>0 if enabled else True),enabled=enabled,checked_references=checked,
                qualified_references=adopted,rejected_references=rejected,first_terminal_different=split,excluded_carried_or_stale_diagnostics=excluded,
                qualified_first_speed_below_point075=slow,error_count=len(errors),first_error=errors[0] if errors else None,
                scope=__doc__)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    result=audit(args.directory);out.write_text(json.dumps(result,indent=2,allow_nan=False))
    raise SystemExit(0 if result['passed'] else 1)
