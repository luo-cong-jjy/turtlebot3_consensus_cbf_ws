"""Explicit five-robot/two-actor profile, preserving accepted team settings."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_cbf_five_multi_actor import VERSION,SCENARIO


def configure(args):
    if (args.robots!=5 or args.duration!=40 or args.scenario!=SCENARIO or args.single_comparison_profile
            or args.two_dynamic_actor_scene or args.two_actor_isolation or args.reference_control_core):
        raise ValueError('Five/two-actor profile requires its fixed five-robot, 40s scene without single-robot profiles')
    flags=('five_motion_profile','five_bin_profile','nominal_mainline_profile','actuation_delta_profile',
        'local_mpc_worker','worker_delay_compensation','formation_intent_support','intent_aware_screen',
        'cohort_return','compact_cohort','section_clearance','peer_forecast_view','return_curvature_ff',
        'return_admission','return_stability','backup_increment_boundaries','successor_backup_guard','return_focus_handoff','gc_diagnostics')
    for key in flags:setattr(args,key,True)
    values=dict(leader_speed_profile='low_aligned',peer_radius_profile='r016',crossing_side_policy='score',
        protection_mode='nominal',intent_exchange='true',spatial_pass='true',circle_prior_retention='true',motion_geometry_observer='circle',
        spatial_lateral_extras='[0.03,0.06,0.10]',spatial_shift_durations='[2.0,3.0,4.0]',
        spatial_predictive_return='true',spatial_activation_threshold=.22,spatial_activation_preview_seconds=2.,
        spatial_compiled_rollout='true',spatial_timeout_carry='true',spatial_runtime_guard='true',spatial_prefix_retention='true',
        delta_limit='true',delta_v=.06,delta_w=.5,mpc_horizon=10,prediction_mode='cv',log_mpc_inputs='true',
        execution_backup='true',transport_geometry='true',infeasible_escape='false',progress_abstain='true',
        progress_guidance='false',suppress_guidance='false',prediction_risk='false',local_reference_mode='timed')
    for key,value in values.items():setattr(args,key,value)


def check_metadata(meta):
    expected=dict(robot_names=['tb3_'+str(i) for i in range(5)],trajectory_type='line',formation_radius=.4,
        five_robot_experiment=True,leader_line_velocity=.12,control_dt=.1,mpc_horizon=10,
        delta_limit=True,delta_v=.06,delta_w=.5,nominal_body_radius=.12,nominal_fixed_center=True,
        successor_backup_guard=True,spatial_focus_handoff=True,local_worker=True,worker_delay_compensation=True,
        execution_backup=True,transport_geometry=True,
        spatial_return_admission=True,spatial_return_stability=True)
    wrong={key:dict(expected=value,actual=meta.get(key)) for key,value in expected.items() if meta.get(key)!=value}
    if meta.get('active_protocol',{}).get('version')!=VERSION:wrong['protocol.version']=dict(expected=VERSION,actual=meta.get('active_protocol',{}).get('version'))
    return dict(passed=not wrong,mismatches=wrong)
