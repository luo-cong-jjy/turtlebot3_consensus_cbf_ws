"""Fixed B/O/A development and formal schedules; no controller tuning here."""
import hashlib
import json
import math
import statistics

GROUPS={
    'B':dict(method='reference_mpc_dcbf',profile='cv_dcbf',reference=True,variables=53,
             label='B: adapted reference MPC-D-CBF',auxiliary=False,spatial=False,
             cost='Reference 0.1 Q(j), R=[.1,.02], terminal=[5,5,.1]; documented future/terminal indexing'),
    'O':dict(method='integrated_continuous',profile='cv_spatial',reference=False,variables=95,
             label='O: integrated + continuous avoidance',auxiliary=True,spatial=True,
             cost='Integrated state/auxiliary/coupling/input objective plus active velocity/heading guidance'),
    'A':dict(method='integrated_ablation',profile='cv_dcbf',reference=False,variables=95,
             label='A: integrated without continuous guidance',auxiliary=True,spatial=False,
             cost='Same base integrated objective as O; no continuous guidance or guide-dependent smoothing'),
}
SCENES=('active_head_on','active_oblique_crossing')
FORMAL_SEEDS=(4103,4201,4303,4409,4513)
COMMON_META=dict(robot_names=['tb3_0'],trajectory_type='line',formation_radius=0,
    total_time=40.,control_dt=.1,mpc_horizon=10,leader_line_velocity=.12,
    delta_limit=True,delta_v=.06,delta_w=.5,control_budget_ms=100,nlp_budget_ms=65,
    prediction_mode='cv',geometry_observer='circle',circle_prior_retention=True,
    nominal_body_radius=.12,nominal_body_padding=.03,nominal_fixed_center=True,
    local_reference_mode='timed',local_worker=True,worker_delay_compensation=True,
    dynamic_reaction_time=.35,dynamic_extra_margin=.02,transport_geometry=True)
COMMON_MODEL=dict(horizon=10,dt=.1,margin=.12,gamma=.3,omega_max=2.84,
                  delta_limit=True,delta_v=.06,delta_w=.5,backup_increment_boundaries=True,
                  nlp_wall_time=.065,manager_wall_time=.085,fallback_reserve=.035)


def development_plan():
    return [dict(phase='development',scenario=scene,seed=seed,group=group,
                 method=GROUPS[group]['method'],case='dev_'+scene+'_'+group+'_'+str(seed))
            for scene,seed,groups in [('active_head_on',733,('B','O','A')),
                                      ('active_oblique_crossing',211,('O','A','B'))]
            for group in groups]


def formal_plan():
    cases=[];order=('B','O','A')
    for repeat,seed in enumerate(FORMAL_SEEDS,1):
        for i,scene in enumerate(SCENES):
            shift=(repeat-1+i)%3
            for group in order[shift:]+order[:shift]:
                cases.append(dict(phase='formal',repeat=repeat,scenario=scene,seed=seed,group=group,
                    method=GROUPS[group]['method'],case='formal_r'+str(repeat)+'_'+scene+'_'+group+'_'+str(seed)))
    return cases


def profile_checks(meta,group):
    expected=dict(COMMON_META)
    g=GROUPS[group]
    expected.update(control_core='reference_mpc_dcbf' if g['reference'] else 'integrated',
                    auxiliary_plan_available=g['auxiliary'],spatial_pass=g['spatial'],
                    suppress_guidance=not g['spatial'])
    differences={k:dict(expected=v,actual=meta.get(k)) for k,v in expected.items() if meta.get(k)!=v}
    return dict(passed=not differences,differences=differences)


def config_digest(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def aggregate_cases(rows):
    result=[]
    metrics=('minimum_rolling_speed','total_standstill_seconds','final_position_error',
             'proxy_clearance_min','position_rmse','peak_lateral_error','omega_total_variation',
             'timing_p95_ms','timing_max_ms')
    for scene in SCENES:
        for group in GROUPS:
            cells=[r for r in rows if r['scenario']==scene and r['group']==group]
            completed=[r for r in cells if r.get('completed')]
            item=dict(scenario=scene,group=group,planned=len(cells),completed=len(completed),
                      task_passed=sum(bool(r.get('passed')) for r in completed),metrics={})
            for metric in metrics:
                values=[r[metric] for r in completed if isinstance(r.get(metric),(int,float)) and math.isfinite(r[metric])]
                item['metrics'][metric]=dict(samples=len(values),missing_in_completed=len(completed)-len(values),
                    median=statistics.median(values) if values else None,mean=statistics.mean(values) if values else None,
                    minimum=min(values) if values else None,maximum=max(values) if values else None)
            result.append(item)
    return dict(groups=result,note='All completed algorithm outcomes included, including task failures. Missing values are not zero. Timing summaries aggregate per-run statistics, not pooled backend computation.')
