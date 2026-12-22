"""Fixed full eight-run protocol and single-version whole-run reporting."""
import csv,json,hashlib,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]


def profile(package=P):
    return json.loads((Path(package)/'config/cbf_eight_latest_full.json').read_text())


def delta_diagnostic_profile(package=P):
    rule=profile(package)
    if rule['id']!='eight_latest_full_v3_curve_lifecycle_2026_12_18':
        raise ValueError('Delta diagnostic is anchored to the preserved V3 profile')
    rule['parent_profile']=rule['id'];rule['id']='eight_v3_delta_off_diagnostic_2026_12_18'
    rule['required_parameters']['/cbf/mpc/delta_limit']=False
    rule['required_parameters']['/cbf/research_protection_mode']='eight_v3_delta_off_diagnostic'
    rule['effective_model']['delta_limit']=False;rule['diagnostic_only']=True
    rule['qualification']='Simulation diagnosis only: hard input increments disabled. Absolute input and original DCBF constraints retained. Not a mainline candidate or hardware setting.'
    return rule


def circle_consistency_profile(package=P):
    rule=profile(package)
    if rule['id']!='eight_latest_full_v3_curve_lifecycle_2026_12_18':
        raise ValueError('Circle consistency candidate is anchored to preserved V3')
    rule['parent_profile']=rule['id'];rule['id']='eight_v4_circle_consistency_candidate_2026_12_20'
    rule['required_parameters']['/cbf/dynamic/circle_hypothesis_consistency']=True
    rule['required_parameters']['/cbf/research_protection_mode']='eight_v4_circle_consistency_candidate'
    rule['candidate_only']=True
    rule['qualification']='One association-consistency repair; original timeout, uncertainty formula and hard increments preserved. Full user-run effect pending; no safety promotion.'
    return rule


def one_shot_profile(rule,package=P):
    rule=json.loads(json.dumps(rule))
    frozen=json.loads((Path(package)/'config/cbf_eight_one_shot_protocol.json').read_text())
    rule['parent_environment_profile']='eight_dynamic_v2_2026_12_14'
    rule['id']+=frozen.get('profile_suffix','_one_shot');rule['scene_profile']='one_shot'
    rule['required_parameters']['/eight_scene/profile']='one_shot'
    rule['required_parameters']['/cbf/mpc/intent_minimal_support']=True
    rule['fixed_source_sha256'].pop('config/cbf_eight_scene_v2.json',None)
    rule['fixed_source_sha256'].update(frozen['fixed_source_sha256'])
    rule['scene_fingerprint']=frozen['scene_fingerprint']
    rule['phases']=frozen.get('phase_windows',rule['phases'])
    rule['qualification']+=' New single-pass environment; do not compare as identical to old periodic runs.'
    return rule


def validate_cli(args,rule):
    expected=dict(method='ours',duration=rule['duration'],seed=rule['seed'],static_tracking_diagnostic=False,
                  successor_backup_guard=True,no_rosbag=False)
    return {k:dict(expected=v,actual=getattr(args,k)) for k,v in expected.items() if getattr(args,k)!=v}


def outbound_update_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id']
    rule['id']+='_update_preference'
    rule['required_parameters']['/cbf/mpc/spatial_outbound_update_preference']=True
    rule['qualification']+=' Autonomous preference among existing qualified candidates; forecast-change reserve is a soft heuristic, not a safety guarantee.'
    return rule


def geometry_reacquisition_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id']
    rule['id']+='_geometry_reacquisition_trigger004'
    rule['required_parameters']['/cbf/dynamic/circle_motion_reacquisition']=True
    rule['required_parameters']['/cbf/mpc/spatial_activation_threshold']=.04
    if 'spatial_activation_threshold' in rule['effective_model']:rule['effective_model']['spatial_activation_threshold']=.04
    rule['qualification']+=' Bounded motion-loss reinterpretation with conditional inferred-body coverage; 4cm soft trigger, original hard model. Full effect pending.'
    return rule


def corridor_geometry_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id'];rule['id']+='_corridor_geometry'
    rule['required_parameters'].update({'/cbf/velocity_bounds':[-.22,.22],
        '/cbf/dynamic/circle_motion_reacquisition':False,'/cbf/dynamic/circle_partial_refit':True,
        '/cbf/dynamic/local_cluster_recording':True,'/cbf/mpc/spatial_activation_threshold':.04,
        '/cbf/mpc/body_margin_encoding':'outer_ellipse','/cbf/mpc/body_radius':.12,'/cbf/mpc/margin':0.})
    rule['effective_model'].update(margin=0.,body_margin_encoding='outer_ellipse',body_radius=.12)
    rule['qualification']+=' Ego 0.12m disk encoded once into input ellipses; zero EXTRA scalar margin. Safety set/h changes, not physical margin removal. Partial-radius fit uses inferred shape, not calibrated truth.'
    return rule


def full_window_backup_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id'];rule['id']+='_full_window_backup'
    rule['required_parameters'].update({'/cbf/mpc/full_window_beam_backup':True,
        '/cbf/mpc/full_window_beam_width':24,'/cbf/mpc/full_window_backup_ms':10.,'/cbf/mpc/full_window_reserve':.01})
    rule['qualification']+=' Finite full-window backup after normal full candidates fail. Original gamma/geometry/input model unchanged; extra reserve is a candidate-only engineering check, not a disturbance bound.'
    return rule


def peer_braking_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id'];rule['id']+='_peer_braking'
    rule['required_parameters'].update({'/cbf/mpc/peer_braking_prediction':True,
        '/cbf/mpc/peer_braking_deceleration':.4,'/cbf/mpc/peer_braking_reaction':.125,
        '/cbf/mpc/peer_braking_clearance':.04,'/cbf/mpc/peer_braking_release':.03})
    rule['qualification']+=' Selective following-peer stopping occupancy forecast. Conditional nominal-path hypothesis, not an arbitrary-motion or physical safety guarantee.'
    return rule


def execution_window_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id'];rule['id']+='_execution_window'
    rule['required_parameters'].update({'/cbf/mpc/execution_aware_window':True,
        '/cbf/mpc/full_window_beam_width':16,'/cbf/mpc/full_window_backup_ms':15.,
        '/cbf/mpc/execution_response_tau':.06,'/cbf/mpc/execution_response_rate':.4,
        '/cbf/mpc/execution_response_delay':.025,'/cbf/mpc/execution_wheel_separation':.16})
    rule['qualification']+=' Near moving obstacle, prefer full-window controls satisfying original and empirical execution response. Existing validated plan may be retained if no alternative. Full effect pending.'
    return rule


def peer_conflict_window_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id'];rule['id']+='_peer_conflict_window'
    rule['required_parameters']['/cbf/mpc/peer_conflict_window']=True
    rule['qualification']+=' Extend execution-aware full-window search to approaching peers and retain stopping hypothesis through observed deceleration. Original physical speed, footprint and gamma.'
    return rule


def static_dynamic_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id'];rule['id']+='_static_dynamic'
    rule['required_parameters']['/cbf/dynamic/static_dynamic_separation']=True
    rule['qualification']+=' Reliable stationary evidence selects a fixed-mean random-walk forecast and compact raw-point circle coverage. Moving/unconfirmed retain CV. Conditional shape/motion evidence, not a certified classification.'
    return rule


def reference_circle_profile(rule):
    rule=json.loads(json.dumps(rule));rule['parent_candidate_profile']=rule['id'];rule['id']+='_reference_circle'
    rule['required_parameters']['/cbf/dynamic/reference_circle_envelope']=True
    rule['qualification']+=' For fresh qualified free-circle observations, use direct measured shape with fit uncertainty before unchanged CV uncertainty growth. Other geometry falls back to existing protections.'
    return rule


def verify_parameters(params,package=P,rule=None):
    import sys
    for folder in ('scripts','纯仿真代码'):
        path=str(P/folder)
        if path not in sys.path:sys.path.insert(0,path)
    from cbf_mpc_core import default_config
    from cbf_baseline_scene import make_case
    package=Path(package);rule=rule or profile(package);bad={}
    for key,wanted in rule['required_parameters'].items():
        actual=params.get(key)
        if isinstance(wanted,bool):same=isinstance(actual,bool) and actual==wanted
        elif isinstance(wanted,(int,float)):same=isinstance(actual,(int,float)) and not isinstance(actual,bool) and math.isclose(actual,wanted,rel_tol=1e-9,abs_tol=1e-9)
        else:same=actual==wanted
        if not same:bad[key]=dict(expected=wanted,actual=actual)
    circle_key='/cbf/dynamic/circle_hypothesis_consistency'
    if circle_key not in rule['required_parameters'] and params.get(circle_key,False) is not False:
        bad[circle_key]=dict(expected=False,actual=params.get(circle_key))
    update_key='/cbf/mpc/spatial_outbound_update_preference'
    if update_key not in rule['required_parameters'] and params.get(update_key,False) is not False:
        bad[update_key]=dict(expected=False,actual=params.get(update_key))
    reacquisition_key='/cbf/dynamic/circle_motion_reacquisition'
    if reacquisition_key not in rule['required_parameters'] and params.get(reacquisition_key,False) is not False:
        bad[reacquisition_key]=dict(expected=False,actual=params.get(reacquisition_key))
    partial_key='/cbf/dynamic/circle_partial_refit'
    if partial_key not in rule['required_parameters'] and params.get(partial_key,False) is not False:
        bad[partial_key]=dict(expected=False,actual=params.get(partial_key))
    encoding_key='/cbf/mpc/body_margin_encoding'
    if encoding_key not in rule['required_parameters'] and params.get(encoding_key,'radial')!='radial':
        bad[encoding_key]=dict(expected='radial',actual=params.get(encoding_key))
    full_window_key='/cbf/mpc/full_window_beam_backup'
    if full_window_key not in rule['required_parameters'] and params.get(full_window_key,False) is not False:
        bad[full_window_key]=dict(expected=False,actual=params.get(full_window_key))
    braking_key='/cbf/mpc/peer_braking_prediction'
    if braking_key not in rule['required_parameters'] and params.get(braking_key,False) is not False:
        bad[braking_key]=dict(expected=False,actual=params.get(braking_key))
    execution_key='/cbf/mpc/execution_aware_window'
    if execution_key not in rule['required_parameters'] and params.get(execution_key,False) is not False:
        bad[execution_key]=dict(expected=False,actual=params.get(execution_key))
    conflict_key='/cbf/mpc/peer_conflict_window'
    if conflict_key not in rule['required_parameters'] and params.get(conflict_key,False) is not False:
        bad[conflict_key]=dict(expected=False,actual=params.get(conflict_key))
    stationary_key='/cbf/dynamic/static_dynamic_separation'
    if stationary_key not in rule['required_parameters'] and params.get(stationary_key,False) is not False:
        bad[stationary_key]=dict(expected=False,actual=params.get(stationary_key))
    reference_key='/cbf/dynamic/reference_circle_envelope'
    if reference_key not in rule['required_parameters'] and params.get(reference_key,False) is not False:
        bad[reference_key]=dict(expected=False,actual=params.get(reference_key))
    for relative,digest in rule['fixed_source_sha256'].items():
        f=package/relative;actual=hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
        if actual!=digest:bad[relative]=dict(expected=digest,actual=actual)
    selected_scene=rule.get('scene_profile','legacy')
    if params.get('/eight_scene/profile','legacy')!=selected_scene:
        bad['/eight_scene/profile']=dict(expected=selected_scene,actual=params.get('/eight_scene/profile'))
    fingerprint=hashlib.sha256(json.dumps(make_case('eight',selected_scene),sort_keys=True).encode()).hexdigest()
    if fingerprint!=rule['scene_fingerprint']:bad['scene_fingerprint']=dict(expected=rule['scene_fingerprint'],actual=fingerprint)
    world=str((package/rule['world_relativepath']).resolve())
    if params.get('/cbf/world_file')!=world:bad['/cbf/world_file']=dict(expected=world,actual=params.get('/cbf/world_file'))
    cfg=default_config();cfg.update({k[len('/cbf/mpc/'):]:v for k,v in params.items() if k.startswith('/cbf/mpc/')})
    cfg.setdefault('control_core','integrated')
    for k,v in rule['effective_model'].items():
        if cfg.get(k)!=v:bad['effective_model/'+k]=dict(expected=v,actual=cfg.get(k))
    return dict(passed=not bad,profile=rule['id'],differences=bad,scope='Fixed task/feature preflight only; not closed-loop qualification')


def rows(file):
    if not file.exists():return []
    with file.open() as f:return list(csv.DictReader(f))


def finite_field(data,key):
    values=[]
    for row in data:
        try:v=float(row[key])
        except (KeyError,TypeError,ValueError):continue
        if np.isfinite(v):values.append(v)
    return values


def stat(values):
    a=np.asarray(values,float)
    return dict(samples=len(a),mean=float(a.mean()) if len(a) else None,maximum=float(a.max()) if len(a) else None,
                p95=float(np.percentile(a,95)) if len(a) else None)


def command_motion(data,epoch,lo,hi):
    total=longest=duration=run=variation=angular_variation=0.;speeds=[];angular=[]
    for j,row in enumerate(data):
        start=max(lo,float(row['ros_time'])-epoch)
        end=min(hi,float(data[j+1]['ros_time'])-epoch if j+1<len(data) else hi)
        if end<=start:continue
        span=end-start;duration+=span
        if abs(float(row['v']))<.02:total+=span;run+=span;longest=max(longest,run)
        else:run=0.
        speeds.append(abs(float(row['v'])));angular.append(abs(float(row['w'])))
        if j and lo<=float(row['ros_time'])-epoch<=hi:
            variation+=abs(float(row['v'])-float(data[j-1]['v']));angular_variation+=abs(float(row['w'])-float(data[j-1]['w']))
    return dict(observed_seconds=duration,near_stop_seconds=total,longest_near_stop_seconds=longest,v_total_variation=variation,w_total_variation=angular_variation,
                absolute_v=stat(speeds),absolute_w=stat(angular),
                near_stop_definition='abs(command v)<0.02m/s; includes startup; not physical stop/contact proof')


def write_report(directory):
    """Whole-run metrics first; shorter windows diagnose the same complete run."""
    from collections import Counter
    directory=Path(directory);m=json.loads((directory/'run_manifest.json').read_text());e=json.loads((directory/'evaluation.json').read_text());rule=m.get('full_standard_rule') or profile()
    report=dict(profile=m.get('full_standard_profile'),method=m['method'],source_commit=m['source_commit'],
        planned_duration=m['duration'],completed=e['completed'],static_diagnostic=m.get('static_tracking_diagnostic',False),
        comparisons_performed=False,phase_windows=rule['phases'],
        limitations='Development-only single-version result. Completion is not task/safety success; circle proxies are sampled, no physical collision certificate.')
    report['delta_limit_diagnostic']=bool(m.get('delta_limit_diagnostic',False))
    report['circle_consistency_candidate']=bool(m.get('circle_consistency_candidate',False))
    if report['delta_limit_diagnostic']:report['limitations']+=' Diagnostic group has no hard control-increment bounds; never promote it as mainline qualification.'
    verification=directory/'full_protocol_verification.json'
    report['preflight_passed']=json.loads(verification.read_text())['passed'] if verification.exists() else None
    report['full_standard_verified']=bool(m.get('full_standard') and report['preflight_passed'] is True)
    is_full=bool(e['completed'] and m['method']=='ours' and not m.get('static_tracking_diagnostic') and m['duration']==180. and e.get('metrics_available'))
    report['valid_complete_full_run']=is_full
    report['mainline_complete_full_run']=False
    if not is_full:
        report['reason']='Incomplete, short, non-ours or diagnostic run; cannot summarize as full latest performance'
        (directory/'full_run_report.json').write_text(json.dumps(report,indent=2)+'\n');return report
    z=np.load(directory/'comparison_arrays.npz');t=z['time'];pos=z['positions'];target=z['targets'];err=z['error']
    if len(t)<2 or t[-1]<179.5 or np.any(np.diff(t)<=0):
        report.update(valid_complete_full_run=False,reason='Recorded trajectory does not cover the complete ordered 180s run')
        (directory/'full_run_report.json').write_text(json.dumps(report,indent=2)+'\n');return report
    assert pos.shape==target.shape and pos.shape[0]==5 and pos.shape[1]==len(t)
    assert np.isfinite(pos).all() and np.allclose(err,np.linalg.norm(pos-target,axis=2),atol=1e-12)
    report['mainline_complete_full_run']=not (report['delta_limit_diagnostic'] or report['circle_consistency_candidate'])
    report['coverage']=dict(start=float(t[0]),end=float(t[-1]),samples=len(t),maximum_gap=float(np.diff(t).max()))
    report['whole_run_error']=dict(sample_mean=float(err.mean()),maximum=float(err.max()),
        time_weighted_mean=float(np.trapz(err,t,axis=1).mean()/(t[-1]-t[0])),final_mean=float(err[:,-1].mean()))
    leader=rows(directory/'live/leader_history.csv')
    if leader:epoch=float(leader[0]['ros_timestamp'])-float(leader[0]['trajectory_time'])
    else:
        a=next(r for r in rows(directory/'eight_actor_prescription.csv') if float(r['time'])>0)
        epoch=float(a['ros_time'])-float(a['time'])
    actors=m['scene_profile']['actors'];report['robots']={};report['phases']=[]
    for i in range(5):
        table=[r for r in rows(directory/('tb3_'+str(i)+'.csv')) if 0<=float(r['evaluation_time'])<=180.]
        commands=rows(directory/('command_'+str(i)+'.csv'))
        failure=next((r for r in table if r['status']=='solver_failed_stop'),None)
        report['robots'][str(i)]=dict(sample_mean_error=float(err[i].mean()),maximum_error=float(err[i].max()),final_error=float(err[i,-1]),
            absolute_x_error=stat(np.abs(pos[i,:,0]-target[i,:,0])),absolute_y_error=stat(np.abs(pos[i,:,1]-target[i,:,1])),
            logged_absolute_heading_error_rad=stat(np.abs(finite_field(table,'legacy_heading_error'))),
            logged_absolute_observer_x_error=stat(np.abs(finite_field(table,'observer_error_x'))),
            logged_absolute_observer_y_error=stat(np.abs(finite_field(table,'observer_error_y'))),
            logged_absolute_plan_execution_x_error=stat(np.abs(finite_field(table,'plan_execution_error_x'))),
            logged_absolute_plan_execution_y_error=stat(np.abs(finite_field(table,'plan_execution_error_y'))),
            final_three_seconds_mean=float(err[i,t>=177].mean()) if np.any(t>=177) else None,
            path_length=float(np.linalg.norm(np.diff(pos[i],axis=0),axis=1).sum()),
            command_motion=command_motion(commands,epoch,0.,180.),
            statuses=dict(Counter(r['status'] for r in table)),first_solver_failed_stop=float(failure['evaluation_time']) if failure else None,
            foreground_command_wall_ms=stat(finite_field(table,'command_wall_ms')),
            logged_ipopt_wall_ms=stat(finite_field(table,'ipopt_wall_ms')),proxy_clearances=e['robots'][str(i)]['actors'],
            minimum_static_proxy_gap=e['robots'][str(i)]['minimum_static_proxy_gap'],minimum_wall_proxy_gap=e['robots'][str(i)]['minimum_wall_proxy_gap'])
        report['robots'][str(i)]['minimum_one_second_world_motion']=e['robots'][str(i)].get('minimum_one_second_motion')
    for phase in rule['phases']:
        lo,hi=phase['start'],phase['end'];mask=(t>=lo)&(t<hi if hi<180 else t<=hi)
        item=dict(phase,samples=int(mask.sum()),mean_error=float(err[:,mask].mean()) if mask.any() else None,maximum_error=float(err[:,mask].max()) if mask.any() else None,robots={})
        for i in range(5):
            table=[r for r in rows(directory/('tb3_'+str(i)+'.csv')) if lo<=float(r['evaluation_time'])<(hi if hi<180 else hi+1e-9)]
            item['robots'][str(i)]=dict(mean_error=float(err[i,mask].mean()) if mask.any() else None,statuses=dict(Counter(r['status'] for r in table)),
                command_motion=command_motion(rows(directory/('command_'+str(i)+'.csv')),epoch,lo,hi))
        report['phases'].append(item)
    report['safety_proxy']=dict(minimum_peer_gap=e['minimum_peer_proxy_gap'],maximum_final_relative_error=e['maximum_final_relative_error'],
        minimum_external_gap=min(v['minimum_proxy_surface_gap'] for r in e['robots'].values() for v in r['actors'].values()))
    (directory/'full_run_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,constrained_layout=True)
    for i in range(5):axes[0].plot(t,err[i],lw=1.1,label='Robot '+str(i+1))
    pair=np.stack([np.linalg.norm(pos[i]-pos[j],axis=1)-.26 for i in range(5) for j in range(i+1,5)])
    axes[1].plot(t,pair.min(0),lw=1.1,label='Minimum peer circle-proxy gap');axes[1].axhline(0,color='red',lw=.8)
    for ax in axes:
        for a in actors:ax.axvline(a['event'],color='.5',ls=':',lw=.8)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set(ylabel='Nominal position error (m)',title='Complete eight run: nominal encounters at 30/85/150s; actual timing may shift')
    axes[1].set(xlabel='Logical time (s)',ylabel='Circle proxy gap (m)');fig.savefig(directory/'full_run_overview.png',dpi=180);plt.close(fig)
    return report
