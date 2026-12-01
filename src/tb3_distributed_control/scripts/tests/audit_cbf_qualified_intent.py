"""Link publication qualification to current stored control and sent packets."""
from pathlib import Path
import argparse,json
from collections import Counter
from mpc_dcbf_cached_solver import qualified_formation_intent


def audit(directory):
    root=Path(directory);meta=json.loads((root/'run_metadata.json').read_text())
    enabled=bool(meta.get('intent_qualified_publish',False));counts=Counter();errors=[];sent_count=0
    for i in range(5):
        name='tb3_'+str(i);f=root/(name+'_intent_qualification.jsonl')
        if not enabled:
            if f.exists():errors.append(dict(robot=i,error='Disabled gate wrote qualification events'))
            continue
        events={e['cycle_id']:e for e in map(json.loads,(root/(name+'_solver_trace.jsonl')).open())}
        sent={(e['source_sequence'],e['send_stamp'],tuple(e['packet'])) for e in map(json.loads,(root/(name+'_intent_messages.jsonl')).open()) if e['direction']=='sent'}
        allowed=set();sent_count+=len(sent)
        for event in map(json.loads,f.open()):
            trace=events[event['cycle_id']];m=trace['manager'];source=m['local_worker'];steps=m.get('current_candidate',{}).get('validated_steps',0)
            if source['sequence']!=event['source_sequence'] or source['record']['intent_proposal']!=event['packet']:
                errors.append(dict(robot=i,error='Qualification source mismatch',cycle=event['cycle_id']))
            if steps!=event['current_steps']:errors.append(dict(robot=i,error='Current horizon scope mismatch',cycle=event['cycle_id']))
            expected,reason=qualified_formation_intent(source,i,steps)
            if expected!=event['qualified'] or reason!=event['reason']:
                errors.append(dict(robot=i,error='Qualification decision mismatch',cycle=event['cycle_id']))
            counts[reason]+=1
            if event['qualified']:allowed.add((event['source_sequence'],event['stamp'],tuple(event['packet'])))
        if sent!=allowed:errors.append(dict(robot=i,error='Qualified/sent packet mismatch',sent=len(sent),qualified=len(allowed)))
    return dict(passed=not errors and (sum(counts.values())>0 if enabled else True),enabled=enabled,
                counts=dict(counts),sent_packets_linked=sent_count,error_count=len(errors),first_error=errors[0] if errors else None,
                scope=__doc__+' A qualification is a soft-request admission rule, not a future physical execution promise.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(audit(args.directory),indent=2,allow_nan=False))
