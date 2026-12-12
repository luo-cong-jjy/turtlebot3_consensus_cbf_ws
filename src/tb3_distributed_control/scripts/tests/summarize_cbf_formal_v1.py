from pathlib import Path
import json,sys,csv,hashlib
import numpy as np
repo=Path.cwd();root=repo.parents[1];out=root/'四脚本对比证据/三组正式对比_v1'
sys.path.insert(0,str(repo/'src/tb3_distributed_control/scripts/tests'))
from cbf_three_group_protocol import formal_plan,aggregate_cases
from run_cbf_three_group_comparison import seal_configuration
manifest=json.loads((repo/'docs/stages/three_group_v1_formal_manifest.json').read_text())
assert manifest['configuration']==seal_configuration()
registration=json.loads((out/'pre_registration.json').read_text())
assert registration['configuration_sha256']==manifest['configuration_sha256']
status=json.loads((out/'batch_status.json').read_text());assert status['all_data_checks_passed'] and len(status['completed'])==30
summary=json.loads((out/'summary.json').read_text());assert len(summary['cases'])==30
first=other=full=short=linked=0;raw=[]
for c in formal_plan():
 d=out/c['case'];e=json.loads((d/'evaluation.json').read_text());a=json.loads((d/'first_step_audit.json').read_text());w=json.loads((d/'worker_model_audit.json').read_text());g=json.loads((d/'three_group_identity_audit.json').read_text())
 assert a['passed'] and a['records_without_snapshot']==0 and w['passed'] and w['current_candidates_unrecorded']==0 and g['passed']
 assert all(v for k,v in e.items() if k.endswith('_configured')) and e['own_scan_only'] and e['no_truth_input_passed']
 assert e['failure'] is None and e['completed']
 first+=a['checked_adopted_first_steps'];other+=a['uncertified_other_statuses'];full+=w['full_current_candidates'];short+=w['first_step_only_candidates'];linked+=w['linked_worker_inputs']
 m=e['active_motion'];raw.append(dict(c,task_passed=bool(m['passed']),proxy_clearance=float(m['linear_swept_proxy_clearance_min']),stopped_seconds=m['total_standstill_seconds'],minimum_rolling_speed=m['minimum_rolling_speed'],final_position_error=m['final_position_error'],fault_stops=m['fault_stop_count'],source_commit=registration['source_commit']))
stats=aggregate_cases(summary['cases']);(out/'formal_group_statistics.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
counts=[]
for scene in ('active_head_on','active_oblique_crossing'):
 for group in ('B','O','A'):
  cells=[r for r in raw if r['scenario']==scene and r['group']==group];assert len(cells)==5
  counts.append(dict(scenario=scene,group=group,completed=5,task_passed=sum(r['task_passed'] for r in cells),
   positive_proxy_clearance=sum(r['proxy_clearance']>0 for r in cells),
   zero_fault_stops=sum(r['fault_stops']==0 for r in cells),
   final_tracking_recovered=sum(r['final_position_error'] is not None and r['final_position_error']<.25 for r in cells)))
# Descriptive same-seed differences, not a hypothesis test or identical-observation experiment.
paired=[]
for scene in ('active_head_on','active_oblique_crossing'):
 for reference in ('B','A'):
  for metric in ('total_standstill_seconds','final_position_error','position_rmse','peak_lateral_error','timing_p95_ms'):
   differences=[]
   for seed in (4103,4201,4303,4409,4513):
    left=next(r for r in summary['cases'] if r['scenario']==scene and r['group']=='O' and r['seed']==seed)
    right=next(r for r in summary['cases'] if r['scenario']==scene and r['group']==reference and r['seed']==seed)
    if left.get(metric) is not None and right.get(metric) is not None:differences.append(left[metric]-right[metric])
   paired.append(dict(scenario=scene,contrast='O-minus-'+reference,metric=metric,samples=len(differences),
    median=float(np.median(differences)) if differences else None,minimum=float(min(differences)) if differences else None,maximum=float(max(differences)) if differences else None))
result=dict(source_commit=registration['source_commit'],configuration_sha256=manifest['configuration_sha256'],
 formal_completed=30,development_samples_included=0,counts=counts,
 audit=dict(normal_first_steps=first,uncertified_other_commands=other,full_current_candidates=full,first_step_only_candidates=short,linked_worker_inputs=linked,passed=True),
 paired_descriptive_differences=paired,
 limits=['Five runs per cell with fixed development-selected configurations; not universal or statistical-significance proof',
 'B is an adapted control core, not the complete reference-author system',
 'All completed task failures included; missing values are not zeros',
 'Circular sampled/swept proxy clearance is not full-mesh continuous physical safety',
 'Foreground publication time is separate from delivered backend-record compute time'])
(out/'formal_conclusion.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(dict(counts=counts,audit=result['audit']),indent=2))
# All completed outcomes remain visible in scientific export plots.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
metrics=[('proxy_clearance_min','Min proxy clearance (m)'),('total_standstill_seconds','Standstill duration (s)'),('final_position_error','Final position error (m)'),('peak_lateral_error','Peak lateral error (m)'),('timing_p95_ms','Publication P95 per run (ms)')]
fig,axes=plt.subplots(2,5,figsize=(20,8),constrained_layout=True)
for i,scene in enumerate(('active_head_on','active_oblique_crossing')):
 for j,(metric,label) in enumerate(metrics):
  ax=axes[i,j]
  for x,group,color in [(1,'B','#4c72b0'),(2,'O','#55a868'),(3,'A','#dd8452')]:
   values=[r[metric] for r in summary['cases'] if r['scenario']==scene and r['group']==group and r.get(metric) is not None]
   if len(values)>1:ax.boxplot(values,positions=[x],widths=.45,showfliers=False,manage_ticks=False)
   if values:ax.scatter(x+np.linspace(-.11,.11,len(values)),values,color=color,s=24,zorder=3)
  ax.set_xticks([1,2,3]);ax.set_xticklabels(['B','O','A']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.25)
  if j==0:ax.axhline(0,color='.5',lw=.8,ls='--')
  if i==0:ax.set_title('Head-on')
  else:ax.set_title('Oblique crossing')
fig.suptitle('Formal B/O/A comparison — all five completed runs per cell, including failures')
fig.savefig(out/'formal_distributions.png',dpi=180);fig.savefig(out/'formal_distributions.pdf');plt.close(fig)
