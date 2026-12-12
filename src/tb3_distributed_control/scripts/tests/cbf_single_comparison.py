"""Matched single-robot mechanism comparison; not a paper reproduction."""

METHODS = ('current_position', 'cv_dcbf', 'cv_spatial')
PROTOCOL_VERSION = 'single_matched_v1_2026_12_09'


def effective_spatial_prefix_retention(spatial_pass,requested,robots):
    """Match the controller/exporter: retention is inactive without guidance."""
    return bool(spatial_pass and (requested or robots==2))


def configure(args):
    """Resolve a frozen profile before the existing harness checks/records it."""
    method = args.single_comparison_profile
    if method not in METHODS:
        raise ValueError('Unknown single comparison method')
    horizon=getattr(args,'single_comparison_horizon',10)
    if horizon not in (10,25) or horizon!=10 and method=='current_position':
        raise ValueError('Horizon qualification supports CV DCBF/spatial at N10 or N25')
    runtime=getattr(args,'single_comparison_runtime','sync')
    if runtime not in ('sync','worker') or runtime=='worker' and method=='current_position':
        raise ValueError('Compensated worker comparison requires CV DCBF/spatial')
    multi=getattr(args,'two_dynamic_actor_scene',False)
    isolation=getattr(args,'two_actor_isolation',None)
    if isolation and (multi or isolation not in ('first','second') or method!='cv_spatial' or runtime!='worker' or horizon!=10):
        raise ValueError('Actor isolation requires the unchanged complete CV N10 worker method and one actor')
    scenes=(('active_isolated_'+isolation+'_v1',) if isolation else
            ('active_double_crossing_v1',) if multi else ('active_head_on','active_oblique_crossing'))
    if multi and (method!='cv_spatial' or runtime!='worker' or horizon!=10):
        raise ValueError('Initial two-actor qualification is restricted to the unchanged complete CV N10 worker method')
    if args.robots != 1 or args.duration != 40 or args.scenario not in scenes:
        raise ValueError('Comparison requires one robot, 40 s, head-on or oblique crossing')
    if any((args.nominal_mainline_profile, args.actuation_delta_profile,
            args.local_mpc_worker, args.five_motion_profile, args.two_motion_profile,
            args.leader_speed_profile, args.return_stability, args.return_admission,
            args.return_curvature_ff, args.section_clearance)):
        raise ValueError('Single comparison cannot be combined with team profiles')
    values = dict(
        prediction_mode='frozen' if method == 'current_position' else 'cv',
        spatial_pass='true' if method == 'cv_spatial' else 'false',
        suppress_guidance='false' if method == 'cv_spatial' else 'true',
        spatial_lateral_extras='[0.03,0.06,0.10]',
        spatial_shift_durations='[2.0,3.0,4.0]',
        spatial_predictive_return='true', spatial_activation_threshold=.22,
        spatial_activation_preview_seconds=2., spatial_compiled_rollout='true',
        spatial_timeout_carry='true', spatial_runtime_guard='true',
        spatial_prefix_retention='true', local_reference_mode='timed',
        motion_geometry_observer='circle', circle_prior_retention='true',
        execution_backup='true', transport_geometry='true', log_mpc_inputs='true',
        constraint_mode='dcbf', prediction_risk='false', rear_pass='false',
        progress_guidance='false', predictive_bypass='false',
        active_guidance_only='false', adaptive_recovery='false',
        infeasible_escape='false', moving_frame_projection='false',
        mpc_horizon=horizon, delta_v=.06, delta_w=.5, delta_limit='true')
    values.update(local_mpc_worker=runtime=='worker',worker_delay_compensation=runtime=='worker')
    for key, value in values.items():
        setattr(args, key, value)


def check_metadata(meta, args):
    worker=getattr(args,'single_comparison_runtime','sync')=='worker'
    expected = dict(
        robot_names=['tb3_0'], trajectory_type='line', formation_radius=0.,
        control_dt=.1, leader_line_velocity=.12, delta_limit=True,
        delta_v=.06, delta_w=.5, nominal_body_radius=.12,
        nominal_fixed_center=True, control_budget_ms=100, nlp_budget_ms=65,
        mpc_horizon=getattr(args,'single_comparison_horizon',10),
        local_worker=worker,worker_delay_compensation=worker,
        spatial_section_candidates=True,
        prediction_mode=args.prediction_mode,
        spatial_pass=args.spatial_pass == 'true',
        suppress_guidance=args.suppress_guidance == 'true',
        geometry_observer='circle', circle_prior_retention=True)
    if getattr(args,'reference_control_core',False):
        expected.update(control_core='reference_mpc_dcbf',auxiliary_plan_available=False)
    if getattr(args,'successor_backup_guard',False):expected['successor_backup_guard']=True
    if getattr(args,'return_focus_handoff',False):expected['spatial_focus_handoff']=True
    mismatches = {key: dict(expected=value, actual=meta.get(key))
                  for key, value in expected.items() if meta.get(key) != value}
    protocol = meta.get('active_protocol', {})
    version='single_two_actor_v1_2026_12_12' if getattr(args,'two_dynamic_actor_scene',False) else PROTOCOL_VERSION
    for key, value in dict(version=version, reference_start=[.4, 0.],
                           reference_velocity=[.12, 0.], body_radius=.13).items():
        if protocol.get(key) != value:
            mismatches['protocol.' + key] = dict(expected=value, actual=protocol.get(key))
    return dict(passed=not mismatches, mismatches=mismatches,
                method=args.single_comparison_profile,
                scope='Matched mechanisms using the existing auxiliary-variable MPC; no full external-method reproduction')
