"""Replay first spatial decisions from saved worker inputs; offline only."""
from pathlib import Path
import sys,json,copy,argparse
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args()
repo=Path(__file__).resolve().parents[4];sys.path.insert(0,str(repo/'src/tb3_distributed_control/纯仿真代码'))
import mpc_dcbf_cached_solver as mod
root=args.directory.resolve()
results=[]
for name in ('O_isolated_first_6103','O_isolated_first_6203','O_isolated_first_6301','O_isolated_second_6103','O_isolated_second_6203','O_isolated_second_6301'):
 with (root/name/'tb3_0_solver_trace.jsonl').open() as f:
  for line in f:
   event=json.loads(line);worker=event['manager'].get('local_worker',{}).get('record',{})
   if worker.get('spatial_pass',{}).get('mode')=='side_shift_hold':break
 snapshot=worker['input_snapshot'];cfg=copy.deepcopy(snapshot['config']);cfg.update(spatial_compiled_rollout=False)
 memory=dict(progress_previous=np.array(snapshot['previous']),progress_bounds=snapshot['bounds'])
 captured={}
 def trace(frame,event,arg):
  if frame.f_code is mod._spatial_pass_guidance_active.__code__ and event=='return':
   captured.update(frame.f_locals)
  return trace
 sys.settrace(trace)
 try:mod._spatial_pass_guidance_active(np.array(snapshot['state']),np.array(snapshot['goals']),snapshot['obstacles'],cfg,memory)
 finally:sys.settrace(None)
 c=captured;chosen=c['chosen'];rows=[]
 for i,d in enumerate(c['descriptors']):
  if d['side']==0:continue
  rows.append(dict(index=i,side=d['side'],duration=d['duration'],target=d['target'],score=float(c['score'][i]),
    valid=bool(c['valid'][i]),minimum_soft_h=float(c['soft_h'][:,i].min()),minimum_hard_h=float(c['hard_h'][:,i].min()),minimum_residual=float(c['residual'][:,i].min())))
 out=dict(case=name,source_cycle=worker['cycle_token'],original_side=worker['spatial_pass']['side'],replayed_side=memory['spatial_summary']['side'],
  original_target=worker['spatial_pass']['target_offset'],replayed_target=memory['spatial_summary']['target_offset'],candidates=rows,
  state=snapshot['state'],obstacles=snapshot['obstacles'],input_snapshot=snapshot)
 assert out['original_side']==out['replayed_side'] and abs(out['original_target']-out['replayed_target'])<1e-10
 print(name,'chosen',chosen,[(side,min((x for x in rows if x['side']==side and x['valid']),key=lambda x:x['score'])) for side in (1,-1)],flush=True)
 results.append(out)
with args.output.open('x') as f:json.dump(results,f,indent=2,allow_nan=False)
