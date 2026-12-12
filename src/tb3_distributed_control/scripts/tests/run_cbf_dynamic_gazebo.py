#!/usr/bin/env python3
"""Isolated real Gazebo test; ground truth is evaluated, never fed to control."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import time
import xmlrpc.client
import xml.etree.ElementTree as ET
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_cbf_active_motion import evaluate_run as evaluate_active_run
from evaluate_cbf_team_motion import evaluate_team_run
from evaluate_cbf_five_motion import evaluate_five_run
from evaluate_cbf_multi_actor_motion import evaluate_run as evaluate_multi_run
from evaluate_cbf_five_multi_actor import evaluate_run as evaluate_five_multi_run,VERSION as FIVE_MULTI_VERSION
from cbf_five_two_actor_profile import configure as configure_five_multi,check_metadata as check_five_multi_metadata
from run_cbf_gazebo import free_port,stop
from cbf_single_comparison import METHODS, configure as configure_single_comparison, check_metadata as check_single_comparison
from cbf_single_comparison import effective_spatial_prefix_retention


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--single-comparison-profile',choices=METHODS)
    parser.add_argument('--single-comparison-horizon',type=int,choices=[10,25],default=10)
    parser.add_argument('--single-comparison-runtime',choices=['sync','worker'],default='sync')
    parser.add_argument('--backup-increment-boundaries',action='store_true')
    parser.add_argument('--reference-control-core',action='store_true')
    parser.add_argument('--two-dynamic-actor-scene',action='store_true')
    parser.add_argument('--two-actor-isolation',choices=['first','second'])
    parser.add_argument('--successor-backup-guard',action='store_true')
    parser.add_argument('--return-focus-handoff',action='store_true')
    parser.add_argument('--five-two-actor-profile',action='store_true')
    parser.add_argument('--check-prediction-markers',action='store_true')
    parser.add_argument('--log-cluster-points',action='store_true',help='Local single-robot diagnostics only')
    parser.add_argument('--log-local-clusters',action='store_true',help='Per-controller files only; no raw-point ROS messages')
    parser.add_argument('--two-motion-profile',action='store_true')
    parser.add_argument('--five-motion-profile',action='store_true')
    parser.add_argument('--five-bin-profile',action='store_true')
    parser.add_argument('--bin-initialization-profile',action='store_true')
    parser.add_argument('--bin-tight-initialization-profile',action='store_true')
    parser.add_argument('--bin-noise-confidence-profile',action='store_true')
    parser.add_argument('--cycle-budget-profile',action='store_true')
    parser.add_argument('--gc-diagnostics',action='store_true')
    parser.add_argument('--compact-history-profile',action='store_true')
    parser.add_argument('--nominal-mainline-profile',action='store_true')
    parser.add_argument('--local-mpc-worker',action='store_true')
    parser.add_argument('--worker-delay-compensation',action='store_true')
    parser.add_argument('--peer-recovery-corridor',action='store_true')
    parser.add_argument('--peer-recovery-signed-chart',action='store_true')
    parser.add_argument('--formation-intent-support',action='store_true')
    parser.add_argument('--current-intent-repair',action='store_true')
    parser.add_argument('--current-worker-projection',action='store_true')
    parser.add_argument('--crossing-side-policy',choices=['rear','score'],default='rear')
    parser.add_argument('--intent-aware-screen',action='store_true')
    parser.add_argument('--formation-prefix-side',action='store_true')
    parser.add_argument('--return-stability',action='store_true')
    parser.add_argument('--return-admission',action='store_true')
    parser.add_argument('--return-curvature-ff',action='store_true')
    parser.add_argument('--single-return-owner',action='store_true')
    parser.add_argument('--return-retime-scope',choices=['both','local','cohort'],default='both')
    parser.add_argument('--return-retime',action='store_true')
    parser.add_argument('--cohort-contraction',action='store_true')
    parser.add_argument('--peer-forecast-view',action='store_true')
    parser.add_argument('--peer-radius-profile',choices=['r020','r018','r016'])
    parser.add_argument('--section-clearance',action='store_true')
    parser.add_argument('--compact-cohort',action='store_true')
    parser.add_argument('--cohort-return',action='store_true')
    parser.add_argument('--qualified-intent-publish',action='store_true')
    parser.add_argument('--leader-speed-profile',choices=['control','low_original','low_aligned'])
    parser.add_argument('--intent-current-direction',action='store_true')
    parser.add_argument('--actuation-delta-profile',action='store_true')
    parser.add_argument('--delta-limit',choices=['true','false'])
    parser.add_argument('--delta-v',type=float,default=.06)
    parser.add_argument('--delta-w',type=float,default=.5)
    parser.add_argument('--intent-exchange',choices=['true','false'],default='true')
    parser.add_argument('--protection-mode',choices=['nominal','scan_confidence'],default='nominal')
    parser.add_argument('--cycle-scheduler-profile',action='store_true')
    parser.add_argument('--cycle-cost-certificate',action='store_true')
    parser.add_argument('--budget-objective-gap',type=float,default=0.)
    parser.add_argument('--known-noise-sigma',type=float,default=0.)
    parser.add_argument('--known-noise-alpha',type=float,default=.01)
    parser.add_argument('--known-range-error',type=float,default=0.)
    parser.add_argument('--known-transform-error',type=float,default=0.)
    parser.add_argument('--known-radius-refine',choices=['true','false'],default='false')
    parser.add_argument('--known-radius',type=float,default=0.)
    parser.add_argument('--known-radius-tolerance',type=float,default=.005)
    parser.add_argument('--known-point-error',type=float,default=.01)
    parser.add_argument('--motion-geometry-observer',choices=['mvee','circle'],default='mvee')
    parser.add_argument('--circle-prior-retention',choices=['true','false'],default='false')
    parser.add_argument('--open-rviz',action='store_true')
    parser.add_argument('--capture-rviz',action='store_true',help='Capture only this test RViz window via its PID')
    parser.add_argument('--scenario',default='crossing',choices=['crossing','head_on','overtaking','maneuver','mixed','accelerating_crossing','decelerating_crossing','stop_go_crossing','active_head_on','active_overtaking','active_oblique_crossing','active_double_crossing_v1','active_isolated_first_v1','active_isolated_second_v1','active_five_double_crossing_v1'])
    parser.add_argument('--robots',type=int,default=1,choices=[1,2,5])
    parser.add_argument('--gazebo-seed',type=int,default=None)
    parser.add_argument('--duration',type=float,default=32.)
    parser.add_argument('--spatial-pass',choices=['true','false'],default='false')
    parser.add_argument('--spatial-lateral-extras',default='[0.12,0.22,0.32]')
    parser.add_argument('--spatial-shift-durations',default='[4.5,6.0,7.5]')
    parser.add_argument('--spatial-predictive-return',choices=['true','false'],default='false')
    parser.add_argument('--spatial-activation-threshold',type=float,default=-1.)
    parser.add_argument('--spatial-activation-preview-seconds',type=float,default=1.)
    parser.add_argument('--spatial-compiled-rollout',choices=['true','false'],default='false')
    parser.add_argument('--spatial-timeout-carry',choices=['true','false'],default='false')
    parser.add_argument('--spatial-runtime-guard',choices=['true','false'],default='false')
    parser.add_argument('--spatial-prefix-retention',choices=['true','false'],default='false')
    parser.add_argument('--local-reference-mode',choices=['timed','nearest_line'],default='timed')
    parser.add_argument('--prediction-mode',choices=['cv','frozen','ca','singer','adaptive'],default='cv')
    parser.add_argument('--progress-hypotheses',choices=['true','false'],default='true')
    parser.add_argument('--adaptive-recovery',choices=['true','false'],default='false')
    parser.add_argument('--transport-geometry',choices=['true','false'],default='false')
    parser.add_argument('--predictive-bypass',choices=['true','false'],default='false')
    parser.add_argument('--active-guidance-only',choices=['true','false'],default='false')
    parser.add_argument('--prediction-risk',choices=['true','false'],default='false')
    parser.add_argument('--suppress-guidance',choices=['true','false'],default='false')
    parser.add_argument('--risk-weight',type=float,default=3.)
    parser.add_argument('--risk-clearance',type=float,default=.35)
    parser.add_argument('--risk-discount',type=float,default=.5)
    parser.add_argument('--risk-tail-seconds',type=float,default=0.)
    parser.add_argument('--constraint-mode',choices=['dcbf','ellipse'],default='dcbf')
    parser.add_argument('--risk-penalty',choices=['clearance_quartic','wang_inverse'],default='clearance_quartic')
    parser.add_argument('--wang-alpha',type=float,default=1.)
    parser.add_argument('--wang-mu',type=float,default=.1)
    parser.add_argument('--wang-iota',type=float,default=.02)
    parser.add_argument('--wang-radius',type=float,default=1.)
    parser.add_argument('--mpc-horizon',type=int,default=10)
    parser.add_argument('--pending-seed-with-backup',choices=['true','false'],default='false')
    parser.add_argument('--log-mpc-inputs',choices=['true','false'],default='false')
    parser.add_argument('--rear-pass',choices=['true','false'],default='false')
    parser.add_argument('--rear-preview-seconds',type=float,default=6.)
    parser.add_argument('--infeasible-escape',choices=['true','false'],default='false')
    parser.add_argument('--execution-backup',choices=['true','false'],default='false')
    parser.add_argument('--progress-abstain',choices=['true','false'],default='true')
    parser.add_argument('--progress-guidance',choices=['true','false'],default='false')
    parser.add_argument('--moving-frame-projection',choices=['true','false'],default='false')
    parser.add_argument('--singer-tau',type=float,default=1.)
    parser.add_argument('--acceleration-buffer',choices=['true','false'],default='true')
    parser.add_argument('--stage-velocity-guidance',choices=['true','false'],default='true')
    parser.add_argument('--output',required=True)
    parser.add_argument('--wall-timeout',type=float,default=240.)
    args=parser.parse_args();out=Path(args.output).resolve()
    if args.five_two_actor_profile:
        try:configure_five_multi(args)
        except ValueError as exc:parser.error(str(exc))
    if args.scenario=='active_five_double_crossing_v1' and not args.five_two_actor_profile:
        parser.error('Five/two-actor scene requires its explicit development profile')
    if args.return_focus_handoff and not (args.successor_backup_guard and (args.two_dynamic_actor_scene or args.five_two_actor_profile)):
        parser.error('Return-focus handoff requires the explicit guarded two-actor development profile')
    if args.successor_backup_guard and not (args.five_two_actor_profile or args.single_comparison_profile=='cv_spatial' and args.single_comparison_runtime=='worker' and args.single_comparison_horizon==10 and args.backup_increment_boundaries and not args.reference_control_core and (args.two_actor_isolation or args.two_dynamic_actor_scene)):
        parser.error('Successor-backup guard is qualified only on explicit complete-worker isolated/two-actor development profiles')
    if args.two_actor_isolation and not (args.single_comparison_profile=='cv_spatial' and args.single_comparison_runtime=='worker' and args.single_comparison_horizon==10 and args.scenario=='active_isolated_'+args.two_actor_isolation+'_v1' and not args.reference_control_core and not args.two_dynamic_actor_scene):
        parser.error('Actor isolation requires the unchanged complete single CV N10 worker method')
    if args.scenario.startswith('active_isolated_') and not args.two_actor_isolation:
        parser.error('Isolated scenario requires its explicit diagnostic profile')
    if args.two_dynamic_actor_scene and not (args.single_comparison_profile=='cv_spatial' and args.single_comparison_runtime=='worker' and args.single_comparison_horizon==10 and args.scenario=='active_double_crossing_v1' and not args.reference_control_core):
        parser.error('Two-actor scene requires the unchanged complete single CV N10 worker method')
    if args.scenario=='active_double_crossing_v1' and not args.two_dynamic_actor_scene:
        parser.error('Two-actor scenario requires its explicit qualification profile')
    if args.single_comparison_horizon!=10 and not args.single_comparison_profile:
        parser.error('Comparison horizon requires an explicit single comparison profile')
    if args.single_comparison_runtime!='sync' and not args.single_comparison_profile:
        parser.error('Single runtime requires an explicit comparison profile')
    if args.backup_increment_boundaries and not (args.five_two_actor_profile or args.single_comparison_profile in ('cv_dcbf','cv_spatial') and args.single_comparison_runtime=='worker' and args.single_comparison_horizon==10):
        parser.error('Boundary fix qualification requires the original CV N10 single-worker comparison')
    if args.reference_control_core and not (args.single_comparison_profile=='cv_dcbf' and args.single_comparison_runtime=='worker' and args.single_comparison_horizon==10 and args.backup_increment_boundaries):
        parser.error('Reference adapter wiring requires CV N10 worker, no proposed guidance, and the qualified boundary fix')
    if args.single_comparison_profile:
        try:configure_single_comparison(args)
        except ValueError as exc:parser.error(str(exc))
    if args.return_stability and not args.return_admission:parser.error('Return stability requires admission')
    if args.return_admission and not args.return_curvature_ff:parser.error('Return admission requires the curvature experiment profile')
    if args.return_curvature_ff and (not args.peer_radius_profile or args.return_retime or args.cohort_contraction):parser.error('Curvature FF requires stable peer profile without timing/contraction experiments')
    if args.single_return_owner and (not args.return_retime or args.return_retime_scope!='both'):parser.error('Single owner requires both-layer return timing')
    if args.return_retime_scope!='both' and not args.return_retime:parser.error('Retime scope requires retiming enabled')
    if args.return_retime and not args.cohort_contraction:parser.error('Retiming experiment requires cohort contraction profile')
    if args.cohort_contraction and not args.peer_radius_profile:parser.error('Contraction experiment requires explicit peer radius profile')
    if args.peer_radius_profile and not args.peer_forecast_view:parser.error('Radius calibration requires peer forecast view')
    if args.peer_forecast_view and (not args.compact_cohort or not args.section_clearance):parser.error('Peer view requires the compact section candidate')
    if args.section_clearance and not args.compact_cohort:parser.error('Section candidates require explicit compact profile')
    if args.compact_cohort and not args.cohort_return:parser.error('Compact clearance requires cohort-return control')
    if args.cohort_return and (not args.leader_speed_profile or args.qualified_intent_publish):parser.error('Cohort return requires speed profile and original request publication')
    if args.qualified_intent_publish and not args.leader_speed_profile:parser.error('Qualified intent publication requires explicit speed-reserve protocol')
    if args.leader_speed_profile and (not args.actuation_delta_profile or args.intent_current_direction or args.delta_limit=='false'):parser.error('Speed reserve requires original actuation profile with increments and no rejected direction variant')
    if args.intent_current_direction and not args.actuation_delta_profile:parser.error('Current direction validation requires the actuation profile')
    if args.actuation_delta_profile and (not args.nominal_mainline_profile or not args.formation_intent_support or args.robots!=5 or args.current_intent_repair or args.current_worker_projection or args.formation_prefix_side):parser.error('Actuation profile requires original five-robot intent control without rejected repair variants')
    if not args.actuation_delta_profile and not args.single_comparison_profile and (args.delta_limit is not None or args.delta_v!=.06 or args.delta_w!=.5):parser.error('Delta overrides require explicit actuation profile')
    if not np.isfinite([args.delta_v,args.delta_w]).all() or min(args.delta_v,args.delta_w)<=0:parser.error('Delta bounds must be positive finite values')
    delta_enabled=bool((args.actuation_delta_profile or args.single_comparison_profile) and args.delta_limit!='false')
    if args.local_mpc_worker and not (args.nominal_mainline_profile or args.single_comparison_profile and args.single_comparison_runtime=='worker'):parser.error('Local worker requires mainline or explicit single-worker comparison')
    if args.worker_delay_compensation and not args.local_mpc_worker:parser.error('Delay compensation requires local worker')
    if args.peer_recovery_corridor and not args.worker_delay_compensation:parser.error('Peer recovery candidate protocol requires compensated local worker')
    if args.peer_recovery_signed_chart and not args.peer_recovery_corridor:parser.error('Signed reference chart requires peer recovery')
    if args.formation_intent_support and (not args.worker_delay_compensation or args.peer_recovery_corridor):parser.error('Intent support requires compensated worker and disabled old recovery')
    if args.current_intent_repair and not args.formation_intent_support:parser.error('Current repair requires formation intent support')
    if args.current_worker_projection and (not args.formation_intent_support or args.current_intent_repair):parser.error('Worker projection requires intent support and disabled alternative repair')
    if args.crossing_side_policy=='score' and (not args.formation_intent_support or args.current_intent_repair or args.current_worker_projection):parser.error('Two-sided scoring protocol requires original intent support without repair variants')
    if args.intent_aware_screen and (not args.formation_intent_support or args.current_intent_repair or args.current_worker_projection):parser.error('Intent-aware screening requires intent support without the previous repairs')
    if args.formation_prefix_side and (not args.formation_intent_support or args.crossing_side_policy!='score' or args.current_intent_repair or args.current_worker_projection):parser.error('Formation prefix side requires two-sided intent control without the previous repairs')
    active=args.scenario.startswith('active_')
    if args.nominal_mainline_profile and (args.robots!=5 or not args.five_motion_profile or not args.five_bin_profile or args.cycle_budget_profile or args.compact_history_profile):parser.error('Nominal mainline requires explicit five/bin profile and no experimental budget profile')
    if args.compact_history_profile and (not args.gc_diagnostics or not args.cycle_budget_profile):parser.error('Compact-history validation requires cycle profile and GC recording')
    if args.gc_diagnostics and not args.nominal_mainline_profile and (not args.cycle_budget_profile or args.cycle_cost_certificate or args.cycle_scheduler_profile):parser.error('GC diagnostic entry currently requires plain cycle-budget profile')
    if args.cycle_scheduler_profile and (not args.cycle_budget_profile or args.cycle_cost_certificate):parser.error('Scheduler profile requires cycle budget and no cost certificate')
    if args.cycle_cost_certificate and (not args.cycle_budget_profile or args.budget_objective_gap<=0):parser.error('Cost certificate requires cycle profile and positive explicit objective gap')
    if args.budget_objective_gap>0 and not args.cycle_cost_certificate:parser.error('Objective gap requires explicit certificate profile')
    if args.cycle_budget_profile and not args.bin_noise_confidence_profile:parser.error('Cycle budget profile requires the frozen noise profile')
    if args.bin_noise_confidence_profile and (not args.bin_tight_initialization_profile or args.known_noise_sigma<=0):parser.error('Noise profile requires tight bin and explicit sensor sigma')
    if args.known_noise_sigma>0 and not (args.bin_noise_confidence_profile or args.nominal_mainline_profile):parser.error('Noise settings require explicit noise profile')
    if args.bin_tight_initialization_profile and (not args.bin_initialization_profile or args.known_radius_refine!='true'):parser.error('Tight profile requires initialization profile and explicit refinement')
    if args.known_radius_refine=='true' and not (args.bin_tight_initialization_profile or args.nominal_mainline_profile):parser.error('Refinement requires explicit tight profile')
    if args.bin_initialization_profile and (not args.five_bin_profile or args.known_radius<=0):parser.error('Initialization profile requires bin profile and explicit calibrated radius')
    if args.known_radius>0 and not (args.bin_initialization_profile or args.nominal_mainline_profile):parser.error('Calibrated radius opt-in requires initialization profile')
    if args.five_bin_profile and not args.five_motion_profile:parser.error('Bin profile requires explicit --five-motion-profile')
    if args.two_motion_profile and args.robots!=2:parser.error('Dual profile requires robots=2')
    if args.five_motion_profile and (args.robots!=5 or not active):parser.error('Five profile requires robots=5 and qualified active scene')
    if args.log_local_clusters and not (args.robots==2 or args.robots==5 and args.five_motion_profile):parser.error('Local recording requires dual or explicit five profile')
    if args.log_cluster_points and args.robots!=1:parser.error('Point recording is single-robot diagnostic only')
    try:
        extras=json.loads(args.spatial_lateral_extras)
        if np.shape(extras)!=(3,) or not np.isfinite(extras).all() or min(extras)<0 or np.any(np.diff(extras)<0):raise ValueError()
    except (ValueError,TypeError):parser.error('Expected three finite nonnegative ordered lateral extras')
    if args.compact_cohort and extras!=[.03,.06,.10]:parser.error('Explicit compact lateral extras must be [.03,.06,.10]')
    if args.local_reference_mode=='nearest_line' and args.robots!=1:parser.error('Nearest reference is single-robot only')
    if active and args.robots not in (1,2) and not args.five_motion_profile:parser.error('Active-motion protocol requires single/two or explicit five profile')
    if args.robots==2 and not active:parser.error('Two-robot entry currently requires a qualified active scene')
    if active and args.duration!=40.:parser.error('Frozen active-motion protocol requires duration=40')
    if any(out.glob('tb3_*.csv')) or (out/'evaluation.json').exists():
        raise FileExistsError('Existing experiment: choose a new output directory')
    try:
        shift_durations=json.loads(args.spatial_shift_durations)
        if (np.shape(shift_durations)!=(3,) or not np.isfinite(shift_durations).all()
                or min(shift_durations)<=0 or np.any(np.diff(shift_durations)<0)):raise ValueError()
    except (ValueError,TypeError):parser.error('Expected three finite positive ordered shift durations')
    out.mkdir(parents=True,exist_ok=True)
    package=Path(__file__).resolve().parents[2]
    sources=out/'sources';sources.mkdir(exist_ok=True)
    manifest={}
    for relative in ['launch/five_turtlebot3_cbf_return_stability.launch','launch/five_turtlebot3_cbf_return_admission.launch','launch/five_turtlebot3_cbf_return_curvature.launch','launch/five_turtlebot3_cbf_return_owner.launch','launch/five_turtlebot3_cbf_return_retime.launch','launch/five_turtlebot3_cbf_cohort_contraction.launch','launch/five_turtlebot3_cbf_peer_calibration.launch','rviz/tb3_cbf_peer_layers.rviz','launch/five_turtlebot3_cbf_cohort_peer_view.launch','rviz/tb3_cbf_peer_prediction_view.rviz','launch/five_turtlebot3_cbf_cohort_compact.launch','launch/five_turtlebot3_cbf_cohort_return.launch','launch/five_turtlebot3_cbf_qualified_intent.launch','launch/five_turtlebot3_cbf_speed_reserve.launch','config/cbf_speed012_original_protocol.yaml','config/cbf_speed012_aligned_protocol.yaml','config/cbf_speed012_aligned_scenarios.yaml','launch/five_turtlebot3_cbf_current_direction.launch','launch/five_turtlebot3_cbf_actuation_delta.launch','launch/five_turtlebot3_cbf_formation_prefix.launch','launch/five_turtlebot3_cbf_intent_screen.launch','launch/five_turtlebot3_cbf_two_sided.launch','launch/five_turtlebot3_cbf_projected_worker.launch','launch/five_turtlebot3_cbf_current_intent.launch','launch/five_turtlebot3_cbf_formation_intent.launch','launch/five_turtlebot3_cbf_peer_recovery.launch','launch/five_turtlebot3_cbf_local_worker.launch','launch/five_turtlebot3_cbf_nominal_mainline.launch','launch/five_turtlebot3_cbf_compact_history.launch','launch/five_turtlebot3_cbf_cycle_scheduler.launch','launch/five_turtlebot3_cbf_cycle_budget_certificate.launch','launch/five_turtlebot3_cbf_cycle_budget.launch','launch/five_turtlebot3_cbf_bin012_noise_confidence.launch','launch/five_turtlebot3_cbf_bin012_tight_initialization.launch','launch/five_turtlebot3_cbf_bin012_initialization.launch','launch/five_turtlebot3_cbf_bin012.launch','config/cbf_bin012_scenarios.yaml','config/cbf_five_bin012_protocol.yaml','scripts/evaluate_cbf_five_motion.py','config/cbf_five_robot_protocol.yaml','launch/five_turtlebot3_cbf_motion_geometry.launch','rviz/tb3_cbf_five_motion_geometry.rviz','scripts/tb3_controller_node_cbf.py','scripts/cbf_mpc_core.py','scripts/leader_node_cbf.py','scripts/leader_node.py',
            'scripts/cbf_dynamic_scenario.py','scripts/cbf_spawn_checked.py','scripts/cbf_experiment_results.py','config/cbf_dynamic_scenarios.yaml',
            'scripts/cbf_active_monitor.py','scripts/evaluate_cbf_team_motion.py','config/cbf_two_robot_protocol.yaml','launch/two_turtlebot3_cbf_dynamic.launch','launch/two_turtlebot3_cbf_motion_geometry.launch','rviz/tb3_cbf_two_motion_geometry.rviz','launch/single_turtlebot3_cbf_compact.launch','scripts/evaluate_cbf_active_motion.py','config/cbf_active_avoidance_scenarios.yaml','config/cbf_active_avoidance_protocol.yaml',
            '纯仿真代码/mpc_dcbf_cached_solver.py','launch/multi_turtlebot3_consensus_gazebo_cbf.launch',
            'launch/single_turtlebot3_cbf_dynamic.launch','launch/multi_turtlebot3_consensus_gazebo_cbf_dynamic.launch',
            'launch/single_turtlebot3_cbf_trigger022.launch','launch/single_turtlebot3_cbf_motion_geometry.launch','rviz/tb3_cbf.rviz','rviz/tb3_cbf_single.rviz','scripts/tests/run_cbf_dynamic_gazebo.py']:
        p=package/relative;shutil.copy2(p,sources/p.name);manifest[relative]=hashlib.sha256(p.read_bytes()).hexdigest()
    (sources/'sha256.json').write_text(json.dumps(manifest,indent=2))
    if args.two_dynamic_actor_scene:
        for relative in ['scripts/evaluate_cbf_multi_actor_motion.py','config/cbf_two_dynamic_actor_scenarios.yaml',
                         'config/cbf_two_dynamic_actor_protocol.yaml','launch/single_turtlebot3_cbf_two_dynamic.launch']:
            p=package/relative;shutil.copy2(p,sources/p.name);manifest[relative]=hashlib.sha256(p.read_bytes()).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2))
    if args.two_actor_isolation:
        for relative in ['config/cbf_two_actor_isolation_scenarios.yaml','config/cbf_single_matched_protocol.yaml',
                         'launch/single_turtlebot3_cbf_actor_isolation.launch','config/cbf_two_dynamic_actor_scenarios.yaml']:
            p=package/relative;shutil.copy2(p,sources/p.name);manifest[relative]=hashlib.sha256(p.read_bytes()).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2))
    if args.successor_backup_guard:
        p=package/'launch/single_turtlebot3_cbf_guarded_backup.launch';shutil.copy2(p,sources/p.name)
        manifest['launch/single_turtlebot3_cbf_guarded_backup.launch']=hashlib.sha256(p.read_bytes()).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2))
    if args.five_two_actor_profile:
        for relative in ['scripts/evaluate_cbf_five_multi_actor.py','config/cbf_five_two_actor_protocol.yaml','config/cbf_five_two_actor_scenarios.yaml',
                         'launch/five_turtlebot3_cbf_two_dynamic.launch','scripts/tests/cbf_five_two_actor_profile.py']:
            p=package/relative;shutil.copy2(p,sources/p.name);manifest[relative]=hashlib.sha256(p.read_bytes()).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2))
    if args.reference_control_core:
        for relative in ['纯仿真代码/mpc_dcbf_reference_adapter.py','launch/single_turtlebot3_cbf_reference_core.launch']:
            p=package/relative;shutil.copy2(p,sources/p.name);manifest[relative]=hashlib.sha256(p.read_bytes()).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2))
    if args.single_comparison_profile:
        for relative in ['launch/single_turtlebot3_cbf_matched_comparison.launch',
                         'launch/single_turtlebot3_cbf_worker_comparison.launch',
                         'config/cbf_single_matched_protocol.yaml',
                         'scripts/tests/cbf_single_comparison.py']:
            p=package/relative;shutil.copy2(p,sources/p.name)
            manifest[relative]=hashlib.sha256(p.read_bytes()).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2))
    env=os.environ.copy();env.pop('ROS_HOSTNAME',None);env.pop('ROS_NAMESPACE',None)
    env.update(ROS_MASTER_URI='http://127.0.0.1:'+str(free_port()),ROS_IP='127.0.0.1',
        GAZEBO_MASTER_URI='http://127.0.0.1:'+str(free_port()),ROS_HOME=str(out/'ros'),ROS_LOG_DIR=str(out/'roslog'),
        GAZEBO_MODEL_DATABASE_URI='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg')
    # update() alone does not remove inherited ROS_HOSTNAME/ROS_NAMESPACE.
    # Parent evaluator must advertise the same loopback interface as children.
    os.environ.pop('ROS_HOSTNAME',None);os.environ.pop('ROS_NAMESPACE',None)
    os.environ.update(env);processes=[];streams=[];truth=[];begins=[];completed=[];last={};audit={};seed_info={}
    marker_messages=[];peer_marker_messages=[];capture_error=None;captured=False
    def launch(command,name):
        stream=(out/(name+'.log')).open('w');streams.append(stream)
        process=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(process);return process
    failure=None;wall=time.monotonic()
    try:
        launch(['roscore','-p',env['ROS_MASTER_URI'].rsplit(':',1)[1]],'master')
        server=xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
        for _ in range(150):
            try:
                if server.getPid('/cbf_dynamic_test')[0]==1:break
            except (OSError,xmlrpc.client.Error):pass
            time.sleep(.1)
        else:raise RuntimeError('ROS master startup timeout')
        import rospy
        rospy.set_param('/use_sim_time',True)
        from gazebo_msgs.msg import ModelStates
        from std_msgs.msg import Bool,String
        from visualization_msgs.msg import MarkerArray
        from tb3_distributed_control.msg import LeaderHistoryData
        rospy.init_node('cbf_dynamic_evaluator',anonymous=True,disable_signals=True)
        rospy.set_param('/cbf/dynamic/log_cluster_points',args.log_cluster_points)
        def lead(msg):
            if not begins:begins.append(msg.ros_timestamp-msg.trajectory_time)
        def models(msg):
            stamp=rospy.get_time()
            if truth and stamp-truth[-1]['ros_time']<.045:return
            if not begins or not all('tb3_'+str(i) in msg.name for i in range(args.robots)):return
            row=dict(ros_time=stamp,time=stamp-begins[0])
            for name in msg.name:
                if name.startswith('tb3_') or name.startswith('cbf_dynamic_'):
                    p=msg.pose[msg.name.index(name)].position
                    row[name+'_x']=p.x;row[name+'_y']=p.y
            truth.append(row)
        def diagnostic(msg,i):last[i]=json.loads(msg.data)
        def prediction_markers(msg,observer,storage=None):
            (marker_messages if storage is None else storage).append(dict(observer=observer,received=rospy.get_time(),markers=[dict(
                stamp=m.header.stamp.to_sec(),frame=m.header.frame_id,ns=m.ns,id=m.id,type=m.type,action=m.action,
                position=[m.pose.position.x,m.pose.position.y,m.pose.position.z],
                orientation=[m.pose.orientation.x,m.pose.orientation.y,m.pose.orientation.z,m.pose.orientation.w],
                scale=[m.scale.x,m.scale.y,m.scale.z],color=[m.color.r,m.color.g,m.color.b,m.color.a],
                lifetime=m.lifetime.to_sec(),text=m.text,points=[[p.x,p.y,p.z] for p in m.points]) for m in msg.markers]))
        subscribers=[rospy.Subscriber('/leader/history',LeaderHistoryData,lead,queue_size=1),
            rospy.Subscriber('/gazebo/model_states',ModelStates,models,queue_size=1),
            rospy.Subscriber('/system/shutdown',Bool,lambda m:completed.append(time.monotonic()) if m.data else None)]
        for i in range(args.robots):subscribers.append(rospy.Subscriber('/tb3_%d/cbf_diagnostics'%i,String,diagnostic,callback_args=i,queue_size=1))
        if args.check_prediction_markers:
            for i in range(args.robots):subscribers.append(rospy.Subscriber('/tb3_%d/cbf_geometry/prediction_regions'%i,MarkerArray,prediction_markers,callback_args=str(i),queue_size=1))
            subscribers.append(rospy.Subscriber('/cbf/geometry/prediction_regions',MarkerArray,prediction_markers,callback_args='selected',queue_size=1))
        if args.peer_forecast_view:
            subscribers.append(rospy.Subscriber('/cbf/geometry/peers',MarkerArray,lambda m:prediction_markers(m,'selected_peer',peer_marker_messages),queue_size=1))
        name=('single_turtlebot3_cbf_dynamic.launch' if args.robots==1 else 'two_turtlebot3_cbf_dynamic.launch'
              if args.robots==2 else 'multi_turtlebot3_consensus_gazebo_cbf_dynamic.launch')
        if args.two_motion_profile:name='two_turtlebot3_cbf_motion_geometry.launch'
        if args.five_motion_profile:name='five_turtlebot3_cbf_motion_geometry.launch'
        if args.five_bin_profile:name='five_turtlebot3_cbf_bin012.launch'
        if args.bin_initialization_profile:name='five_turtlebot3_cbf_bin012_initialization.launch'
        if args.bin_tight_initialization_profile:name='five_turtlebot3_cbf_bin012_tight_initialization.launch'
        if args.bin_noise_confidence_profile:name='five_turtlebot3_cbf_bin012_noise_confidence.launch'
        if args.cycle_budget_profile:name='five_turtlebot3_cbf_cycle_budget.launch'
        if args.cycle_cost_certificate:name='five_turtlebot3_cbf_cycle_budget_certificate.launch'
        if args.cycle_scheduler_profile:name='five_turtlebot3_cbf_cycle_scheduler.launch'
        if args.compact_history_profile:name='five_turtlebot3_cbf_compact_history.launch'
        if args.nominal_mainline_profile:name='five_turtlebot3_cbf_nominal_mainline.launch'
        delta_args=[]
        if args.actuation_delta_profile:
            name='five_turtlebot3_cbf_current_direction.launch' if args.intent_current_direction else 'five_turtlebot3_cbf_actuation_delta.launch'
            delta_args=['delta_limit:='+str(delta_enabled).lower(),'delta_v:='+str(args.delta_v),'delta_w:='+str(args.delta_w)]
        if args.leader_speed_profile:
            name='five_turtlebot3_cbf_cohort_return.launch' if args.cohort_return else 'five_turtlebot3_cbf_qualified_intent.launch' if args.qualified_intent_publish else 'five_turtlebot3_cbf_speed_reserve.launch';delta_args+=['speed_case:='+args.leader_speed_profile]
        if args.compact_cohort:
            name='five_turtlebot3_cbf_cohort_compact.launch'
            delta_args+=['spatial_section_candidates:='+str(args.section_clearance).lower()]
        if args.peer_forecast_view:name='five_turtlebot3_cbf_cohort_peer_view.launch'
        if args.peer_radius_profile:
            name='five_turtlebot3_cbf_peer_calibration.launch'
            delta_args+=['peer_radius:='+str({'r020':.20,'r018':.18,'r016':.16}[args.peer_radius_profile])]
        if args.cohort_contraction:name='five_turtlebot3_cbf_cohort_contraction.launch'
        if args.return_retime:
            name='five_turtlebot3_cbf_return_retime.launch'
            delta_args+=['intent_return_retime:=true','return_retime_scope:='+args.return_retime_scope]
        if args.single_return_owner:
            name='five_turtlebot3_cbf_return_owner.launch'
            delta_args+=['single_return_owner:=true']
        if args.return_curvature_ff:name='five_turtlebot3_cbf_return_curvature.launch'
        if args.return_admission:
            name='five_turtlebot3_cbf_return_admission.launch'
            delta_args+=['spatial_return_admission:=true']
        if args.return_stability:
            name='five_turtlebot3_cbf_return_stability.launch'
            delta_args+=['spatial_return_stability:=true']
        if args.single_comparison_profile:
            name=('single_turtlebot3_cbf_worker_comparison.launch' if args.single_comparison_runtime=='worker'
                  else 'single_turtlebot3_cbf_matched_comparison.launch')
            delta_args+=['method:='+args.single_comparison_profile]
            if args.backup_increment_boundaries:delta_args+=['backup_increment_boundaries:=true']
            if args.reference_control_core:name='single_turtlebot3_cbf_reference_core.launch'
            if args.two_dynamic_actor_scene:name='single_turtlebot3_cbf_two_dynamic.launch'
            if args.two_actor_isolation:name='single_turtlebot3_cbf_actor_isolation.launch'
            if args.successor_backup_guard:
                name='single_turtlebot3_cbf_guarded_backup.launch'
                scene='cbf_two_dynamic_actor_scenarios.yaml' if args.two_dynamic_actor_scene else 'cbf_two_actor_isolation_scenarios.yaml'
                protocol='cbf_two_dynamic_actor_protocol.yaml' if args.two_dynamic_actor_scene else 'cbf_single_matched_protocol.yaml'
                delta_args+=['guard_scene_file:='+str(package/'config'/scene),'guard_protocol_file:='+str(package/'config'/protocol)]
                if args.return_focus_handoff:delta_args+=['focus_handoff:=true']
        if args.five_two_actor_profile:
            name='five_turtlebot3_cbf_two_dynamic.launch'
            delta_args+=['backup_increment_boundaries:=true']
        process=launch(['roslaunch','tb3_distributed_control',name,'gui:=false','open_rviz:='+str(args.open_rviz or args.capture_rviz).lower(),
            'scenario:='+args.scenario,'total_time:='+str(args.duration),'output_dir:='+str(out),'active_experiment:='+str(active).lower(),'local_reference_mode:='+args.local_reference_mode,'spatial_pass:='+args.spatial_pass,'spatial_lateral_extras:='+args.spatial_lateral_extras,'spatial_shift_durations:='+args.spatial_shift_durations,'spatial_predictive_return:='+args.spatial_predictive_return,'spatial_activation_threshold:='+str(args.spatial_activation_threshold),'spatial_activation_preview_seconds:='+str(args.spatial_activation_preview_seconds),'spatial_compiled_rollout:='+args.spatial_compiled_rollout,'spatial_timeout_carry:='+args.spatial_timeout_carry,'spatial_runtime_guard:='+args.spatial_runtime_guard,'spatial_prefix_retention:='+args.spatial_prefix_retention,
            'gazebo_seed:='+('' if args.gazebo_seed is None else str(args.gazebo_seed)),
            'prediction_mode:='+args.prediction_mode,'motion_geometry_observer:='+args.motion_geometry_observer,'circle_prior_retention:='+args.circle_prior_retention,'progress_guidance:='+args.progress_guidance,'progress_abstain:='+args.progress_abstain,'execution_backup:='+args.execution_backup,'infeasible_escape:='+args.infeasible_escape,'predictive_bypass:='+args.predictive_bypass,'active_guidance_only:='+args.active_guidance_only,'prediction_risk:='+args.prediction_risk,'suppress_guidance:='+args.suppress_guidance,'risk_weight:='+str(args.risk_weight),'risk_clearance:='+str(args.risk_clearance),'risk_discount:='+str(args.risk_discount),'risk_tail_seconds:='+str(args.risk_tail_seconds),'constraint_mode:='+args.constraint_mode,'risk_penalty:='+args.risk_penalty,'wang_alpha:='+str(args.wang_alpha),'wang_mu:='+str(args.wang_mu),'wang_iota:='+str(args.wang_iota),'wang_radius:='+str(args.wang_radius),'mpc_horizon:='+str(args.mpc_horizon),'pending_seed_with_backup:='+args.pending_seed_with_backup,'log_mpc_inputs:='+args.log_mpc_inputs,'rear_pass:='+args.rear_pass,'rear_preview_seconds:='+str(args.rear_preview_seconds),'transport_geometry:='+args.transport_geometry,'adaptive_recovery:='+args.adaptive_recovery,'progress_hypotheses:='+args.progress_hypotheses,'moving_frame_projection:='+args.moving_frame_projection,'singer_tau:='+str(args.singer_tau),
            'acceleration_buffer:='+args.acceleration_buffer,'stage_velocity_guidance:='+args.stage_velocity_guidance]+(['local_cluster_recording:='+str(args.log_local_clusters).lower()] if args.robots==2 or args.five_motion_profile else [])+(['known_radius:='+str(args.known_radius),'known_radius_tolerance:='+str(args.known_radius_tolerance),'known_point_error:='+str(args.known_point_error),'known_radius_refine:='+args.known_radius_refine] if args.bin_initialization_profile or args.nominal_mainline_profile else [])+(['known_noise_sigma:='+str(args.known_noise_sigma),'known_noise_alpha:='+str(args.known_noise_alpha),'known_range_error:='+str(args.known_range_error),'known_transform_error:='+str(args.known_transform_error)] if args.bin_noise_confidence_profile or args.nominal_mainline_profile else [])+(['budget_objective_gap:='+str(args.budget_objective_gap)] if args.cycle_budget_profile else [])+(['gc_diagnostics:=true'] if args.gc_diagnostics else [])+(['protection_mode:='+args.protection_mode,'local_worker:='+str(args.local_mpc_worker).lower(),'worker_delay_compensation:='+str(args.worker_delay_compensation).lower(),'peer_recovery_corridor:='+str(args.peer_recovery_corridor).lower(),'peer_recovery_signed_chart:='+str(args.peer_recovery_signed_chart).lower(),'formation_intent_support:='+str(args.formation_intent_support).lower(),'intent_exchange:='+args.intent_exchange,'current_intent_repair:='+str(args.current_intent_repair).lower(),'current_worker_projection:='+str(args.current_worker_projection).lower(),'spatial_rear_preference:='+str(args.crossing_side_policy=='rear').lower(),'intent_aware_screen:='+str(args.intent_aware_screen).lower(),'formation_prefix_side:='+str(args.formation_prefix_side).lower()] if args.nominal_mainline_profile else [])+delta_args,'launch')
        report=0.
        while time.monotonic()-wall<args.wall_timeout:
            if args.capture_rviz and not captured and begins and rospy.get_time()-begins[0]>8.:
                try:
                    uri=server.lookupNode('/cbf_dynamic_test','/rviz')[2]
                    pid=xmlrpc.client.ServerProxy(uri).getPid('/cbf_dynamic_test')[2]
                    tree=subprocess.check_output(['xwininfo','-root','-tree'],text=True,timeout=2)
                    candidates=[re.search(r'(0x[0-9a-f]+)',line).group(1) for line in tree.splitlines()
                                if 'rviz' in line.lower() and re.search(r'0x[0-9a-f]+',line)]
                    window=None
                    for candidate in candidates:
                        prop=subprocess.check_output(['xprop','-id',candidate,'_NET_WM_PID'],text=True,timeout=2)
                        if re.search(r'=\s*'+str(pid)+r'\s*$',prop):window=candidate;break
                    if window is None:raise RuntimeError('This test RViz window was not found')
                    subprocess.run(['xwd','-silent','-id',window,'-out',str(out/'rviz_prediction.xwd')],check=True,timeout=3)
                    captured=True
                except Exception as exc:capture_error=str(exc);captured=True
            if begins and not audit:
                _,_,graph=server.getSystemState('/cbf_dynamic_test')
                audit={topic:members for topic,members in graph[1] if any('/tb3_controller_cbf_' in n for n in members)}
                try:
                    uri=server.lookupNode('/cbf_dynamic_test','/gazebo')[2]
                    pid=xmlrpc.client.ServerProxy(uri).getPid('/cbf_dynamic_test')[2]
                    seed_info['gazebo_command']=[s.decode('utf-8',errors='replace') for s in Path('/proc/%d/cmdline'%pid).read_bytes().split(b'\0') if s]
                except Exception as exc:seed_info['seed_check_error']=str(exc)
            if completed and (out/'RESULTS_SAVED').exists():break
            if completed and time.monotonic()-completed[0]>45:raise RuntimeError('Result export timeout')
            if process.poll() is not None:raise RuntimeError('roslaunch exited')
            if 'Segmentation fault' in (out/'launch.log').read_text(errors='replace'):
                raise RuntimeError('Native simulation process crashed (segmentation fault); see preserved launch log')
            if not begins and time.monotonic()-wall>75:raise RuntimeError('Sensor/MPC/scenario readiness timeout')
            if time.monotonic()-report>10:
                print('Dynamic Gazebo %s: %s'%(args.scenario,{i:(round(d['time'],1),d['status']) for i,d in last.items()}),flush=True);report=time.monotonic()
            time.sleep(.2)
        else:raise RuntimeError('Experiment wall timeout')
    except Exception as exc:failure=str(exc)
    finally:
        for p in reversed(processes):stop(p)
        for stream in streams:stream.close()
    result=dict(return_stability=args.return_stability,return_admission=args.return_admission,return_curvature_ff=args.return_curvature_ff,single_return_owner=args.single_return_owner,return_retime_scope=args.return_retime_scope,return_retime=args.return_retime,cohort_contraction=args.cohort_contraction,peer_radius_profile=args.peer_radius_profile,peer_forecast_view=args.peer_forecast_view,section_clearance=args.section_clearance,compact_cohort=args.compact_cohort,cohort_return=args.cohort_return,qualified_intent_publish=args.qualified_intent_publish,leader_speed_profile=args.leader_speed_profile,intent_current_direction=args.intent_current_direction,actuation_delta_profile=args.actuation_delta_profile,delta_limit=delta_enabled,delta_v=args.delta_v,delta_w=args.delta_w,formation_prefix_side=args.formation_prefix_side,intent_aware_screen=args.intent_aware_screen,crossing_side_policy=args.crossing_side_policy,current_worker_projection=args.current_worker_projection,current_intent_repair=args.current_intent_repair,formation_intent_support=args.formation_intent_support,intent_exchange=args.intent_exchange=='true',peer_recovery_signed_chart=args.peer_recovery_signed_chart,peer_recovery_corridor=args.peer_recovery_corridor,worker_delay_compensation=args.worker_delay_compensation,local_mpc_worker=args.local_mpc_worker,nominal_mainline_profile=args.nominal_mainline_profile,protection_mode=args.protection_mode,compact_history_profile=args.compact_history_profile,gc_diagnostics=args.gc_diagnostics,cycle_scheduler_profile=args.cycle_scheduler_profile,cycle_cost_certificate=args.cycle_cost_certificate,budget_objective_gap=args.budget_objective_gap,cycle_budget_profile=args.cycle_budget_profile,bin_noise_confidence_profile=args.bin_noise_confidence_profile,known_noise_sigma=args.known_noise_sigma,known_noise_alpha=args.known_noise_alpha,known_range_error=args.known_range_error,known_transform_error=args.known_transform_error,bin_tight_initialization_profile=args.bin_tight_initialization_profile,known_radius_refine=args.known_radius_refine=='true',bin_initialization_profile=args.bin_initialization_profile,known_radius=args.known_radius,known_radius_tolerance=args.known_radius_tolerance,known_point_error=args.known_point_error,local_cluster_recording=args.log_local_clusters,two_motion_profile=args.two_motion_profile,five_motion_profile=args.five_motion_profile,five_bin_profile=args.five_bin_profile,circle_prior_retention=args.circle_prior_retention=='true',geometry_observer=args.motion_geometry_observer,spatial_predictive_return=args.spatial_predictive_return=='true',spatial_shift_durations=shift_durations,spatial_activation_threshold=args.spatial_activation_threshold,spatial_activation_preview_seconds=args.spatial_activation_preview_seconds,spatial_lateral_extras=extras,spatial_runtime_guard=args.spatial_runtime_guard=='true',spatial_prefix_retention=args.spatial_prefix_retention=='true' or args.robots==2 and args.spatial_pass=='true',spatial_compiled_rollout=args.spatial_compiled_rollout=='true',spatial_timeout_carry=args.spatial_timeout_carry=='true',spatial_pass=args.spatial_pass=='true',local_reference_mode=args.local_reference_mode,rear_pass=args.rear_pass=='true',rear_preview_seconds=args.rear_preview_seconds,mpc_horizon=args.mpc_horizon,pending_seed_with_backup=args.pending_seed_with_backup=='true',log_mpc_inputs=args.log_mpc_inputs=='true',constraint_mode=args.constraint_mode,risk_penalty=args.risk_penalty,wang_alpha=args.wang_alpha,wang_mu=args.wang_mu,wang_iota=args.wang_iota,wang_radius=args.wang_radius,prediction_risk=args.prediction_risk=='true',suppress_guidance=args.suppress_guidance=='true',risk_weight=args.risk_weight,risk_clearance=args.risk_clearance,risk_discount=args.risk_discount,risk_tail_seconds=args.risk_tail_seconds,active_guidance_only=args.active_guidance_only=='true',adaptive_recovery=args.adaptive_recovery=='true',transport_geometry=args.transport_geometry=='true',predictive_bypass=args.predictive_bypass=='true',infeasible_escape=args.infeasible_escape=='true',execution_backup=args.execution_backup=='true',scenario=args.scenario,robots=args.robots,gazebo_seed=args.gazebo_seed,progress_guidance=args.progress_guidance=='true',progress_abstain=args.progress_abstain=='true',progress_hypotheses=args.progress_hypotheses=='true',prediction_mode=args.prediction_mode,failure=failure,
        completed=bool(completed),controller_subscriptions=audit,robot_statistics={})
    if args.peer_forecast_view:
        with (out/'peer_prediction_markers.jsonl').open('w') as f:
            for row in peer_marker_messages:f.write(json.dumps(row)+'\n')
        result['peer_prediction_view']=dict(messages=len(peer_marker_messages),future_contours=sum(m['ns']=='peer_future' and m['action']==0 for r in peer_marker_messages for m in r['markers']),paths=sum(m['ns']=='peer_path' and m['action']==0 for r in peer_marker_messages for m in r['markers']))
    if args.check_prediction_markers:
        with (out/'prediction_regions.jsonl').open('w') as f:
            for row in marker_messages:f.write(json.dumps(row)+'\n')
        hard=sum(m['type']==3 and m['action']==0 and m['ns'].startswith('prediction_hard_') for r in marker_messages for m in r['markers'])
        soft=sum(m['type']==5 and m['action']==0 and m['ns'].startswith('prediction_soft_') for r in marker_messages for m in r['markers'])
        observers={r['observer'] for r in marker_messages if r['markers']}
        result['prediction_markers']=dict(messages=len(marker_messages),hard_cylinders=hard,soft_dashed_ellipses=soft,
            observers=sorted(observers),passed=hard>0 and {'selected',*map(str,range(args.robots))}<=observers
            and (args.spatial_activation_threshold<0 or args.spatial_activation_preview_seconds<=args.mpc_horizon*.1 or soft>0))
    if args.capture_rviz:
        if (out/'rviz_prediction.xwd').exists():
            subprocess.run(['convert',str(out/'rviz_prediction.xwd'),str(out/'rviz_prediction.png')],check=True)
        result['rviz_capture']=dict(passed=(out/'rviz_prediction.png').exists(),error=capture_error)
    if truth:
        fields=sorted(set().union(*(r.keys() for r in truth)))
        with (out/'gazebo_truth.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(truth)
        specs=json.loads((out/'dynamic_scenario.json').read_text())['specifications']
        clearance=1e9;pair=1e9;static_clearance=1e9
        metadata=json.loads((out/'run_metadata.json').read_text())
        links=ET.parse(metadata['world_file']).findall('.//model[@name="obstacles"]/link')
        for row in truth:
            for i in range(args.robots):
                pos=np.array([row['tb3_%d_x'%i],row['tb3_%d_y'%i]])
                for link in links:
                    pose=[float(x) for x in link.findtext('pose').split()]
                    geometry=link.find('collision/geometry');delta=pos-pose[:2]
                    if geometry.find('cylinder') is not None:
                        distance=np.linalg.norm(delta)-float(geometry.findtext('cylinder/radius'))
                    else:
                        a,b,_=[float(x) for x in geometry.findtext('box/size').split()]
                        c,s=np.cos(pose[5]),np.sin(pose[5]);q=np.abs(delta@np.array([[c,-s],[s,c]]))-[a/2,b/2]
                        distance=np.linalg.norm(np.maximum(q,0))+min(float(max(q)),0.)
                    static_clearance=min(static_clearance,float(distance)-.13)
                for spec in specs:
                    if spec['name']+'_x' not in row:continue
                    actor=np.array([row[spec['name']+'_x'],row[spec['name']+'_y']])
                    clearance=min(clearance,float(np.linalg.norm(pos-actor)-.13-spec['radius']))
                for j in range(i):pair=min(pair,float(np.linalg.norm(pos-[row['tb3_%d_x'%j],row['tb3_%d_y'%j]])-.26))
        result.update(body_radius_proxy=.13,dynamic_clearance_min=clearance,peer_clearance_min=pair,
            static_clearance_min=static_clearance,
            truth_samples=len(truth),clearance_note='20 Hz actual Gazebo positions; circular body proxy, not a continuous collision proof.')
    for i in range(args.robots):
        file=out/('tb3_%d.csv'%i)
        if not file.exists():continue
        rows=list(csv.DictReader(file.open()))
        if not rows:continue
        times=np.array([float(r['solve_ms']) for r in rows]);statuses={s:sum(r['status']==s for r in rows) for s in set(r['status'] for r in rows)}
        exported=out/'experiment_statistics.json'
        window_final=(json.loads(exported.read_text()).get(str(i),{}).get('position_error_summary',{}).get('final',float('nan'))
                      if exported.exists() else float('nan'))
        result['robot_statistics'][str(i)]=dict(window_final_error=window_final,rows=len(rows),last_time=float(rows[-1]['time']),
            statuses=statuses,timing_p95_ms=float(np.percentile(times,95)),timing_max_ms=float(times.max()),
            final_error=float(np.hypot(float(rows[-1]['consensus_error_x']),float(rows[-1]['consensus_error_y']))),
            dynamic_cycles=sum(float(r['dynamic_tracks'])>0 for r in rows),
            max_estimated_speed=max(float(r['max_obstacle_speed']) for r in rows))
    result.update(seed_info)
    argv=seed_info.get('gazebo_command',[])
    metadata_path=out/'run_metadata.json'
    seed_metadata=json.loads(metadata_path.read_text()).get('gazebo_seed','') if metadata_path.exists() else ''
    result['seed_configured']=(args.gazebo_seed is None or (str(seed_metadata)==str(args.gazebo_seed)
        and '--seed' in argv and argv.index('--seed')+1<len(argv) and argv[argv.index('--seed')+1]==str(args.gazebo_seed)))
    result['progress_configured']=(bool(json.loads(metadata_path.read_text()).get('progress_guidance',False))==result['progress_guidance']) if metadata_path.exists() else False
    if metadata_path.exists():result['progress_configured'] &= bool(json.loads(metadata_path.read_text()).get('progress_hypotheses',True))==result['progress_hypotheses']
    if metadata_path.exists():result['progress_configured'] &= bool(json.loads(metadata_path.read_text()).get('progress_abstain',True))==result['progress_abstain']
    result['execution_backup_configured']=(bool(json.loads(metadata_path.read_text()).get('execution_backup',False))==result['execution_backup']) if metadata_path.exists() else False
    result['infeasible_escape_configured']=(bool(json.loads(metadata_path.read_text()).get('infeasible_escape',False))==result['infeasible_escape']) if metadata_path.exists() else False
    result['predictive_bypass_configured']=(bool(json.loads(metadata_path.read_text()).get('predictive_bypass',False))==result['predictive_bypass']) if metadata_path.exists() else False
    result['active_guidance_only_configured']=(bool(json.loads(metadata_path.read_text()).get('active_guidance_only',False))==result['active_guidance_only']) if metadata_path.exists() else False
    meta=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    result['return_stability_configured']=(bool(meta.get('spatial_return_stability',False))==args.return_stability)
    result['return_admission_configured']=(bool(meta.get('spatial_return_admission',False))==args.return_admission)
    result['return_curvature_configured']=(bool(meta.get('intent_return_curvature_ff',False))==args.return_curvature_ff)
    result['return_owner_configured']=(bool(meta.get('intent_single_return_owner',False))==args.single_return_owner)
    result['return_retime_configured']=(bool(meta.get('intent_return_retime',False))==args.return_retime and meta.get('intent_return_retime_scope','both')==args.return_retime_scope)
    result['cohort_contraction_configured']=(bool(meta.get('intent_cohort_contraction',False))==args.cohort_contraction)
    result['peer_radius_configured']=(not args.peer_radius_profile or (meta.get('peer_radius')=={'r020':.20,'r018':.18,'r016':.16}[args.peer_radius_profile] and meta.get('visualization_peer_layers') is True))
    result['risk_configured']=(meta.get('prediction_risk')==result['prediction_risk'] and meta.get('suppress_guidance')==result['suppress_guidance']
        and all(meta.get('risk_parameters',{}).get(k)==value for k,value in [('weight',args.risk_weight),('clearance',args.risk_clearance),('discount',args.risk_discount),('tail_seconds',args.risk_tail_seconds)]))
    result['core_mode_configured']=(meta.get('constraint_mode')==args.constraint_mode and meta.get('risk_parameters',{}).get('penalty')==args.risk_penalty
        and all(meta.get('risk_parameters',{}).get(k)==v for k,v in [('wang_alpha',args.wang_alpha),('wang_mu_per_node',args.wang_mu),('wang_iota',args.wang_iota),('wang_radius',args.wang_radius)]))
    result['rear_configured']=(meta.get('rear_pass')==result['rear_pass'] and meta.get('rear_preview_seconds')==args.rear_preview_seconds)
    result['horizon_configured']=(meta.get('mpc_horizon')==args.mpc_horizon)
    result['local_reference_configured']=(meta.get('local_reference_mode','timed')==args.local_reference_mode)
    result['spatial_pass_configured']=(meta.get('spatial_pass',False)==(args.spatial_pass=='true'))
    if args.log_local_clusters:
        private_files=[out/('tb3_%d_local_clusters.jsonl'%i) for i in range(args.robots)]
        public_frames=list(map(json.loads,(out/'obstacle_predictions.jsonl').open())) if (out/'obstacle_predictions.jsonl').exists() else []
        result['local_cluster_recording_passed']=(all(f.exists() and f.stat().st_size>0 for f in private_files) and bool(public_frames)
            and not any('points' in m for frame in public_frames for m in frame['measurements']))
    else:result['local_cluster_recording_passed']=True
    result['actuation_delta_configured']=(meta.get('intent_cohort_return',False)==args.cohort_return and meta.get('intent_qualified_publish',False)==args.qualified_intent_publish and meta.get('intent_current_direction',False)==args.intent_current_direction and meta.get('delta_limit',False)==delta_enabled and meta.get('delta_v',.06)==args.delta_v and meta.get('delta_w',.5)==args.delta_w)
    result['local_worker_configured']=(meta.get('formation_prefix_side',False)==args.formation_prefix_side and meta.get('intent_aware_screen',False)==args.intent_aware_screen and (not args.nominal_mainline_profile or meta.get('spatial_rear_preference',True)==(args.crossing_side_policy=='rear')) and meta.get('current_worker_projection',False)==args.current_worker_projection and meta.get('current_intent_repair',False)==args.current_intent_repair and meta.get('formation_intent_support',False)==args.formation_intent_support and meta.get('intent_exchange',True)==(args.intent_exchange=='true') and meta.get('peer_recovery_signed_chart',False)==args.peer_recovery_signed_chart and meta.get('peer_recovery_corridor',False)==args.peer_recovery_corridor and meta.get('local_worker',False)==args.local_mpc_worker and meta.get('worker_delay_compensation',False)==args.worker_delay_compensation)
    result['mainline_mode_configured']=not args.nominal_mainline_profile or (meta.get('research_protection_mode')==args.protection_mode and meta.get('nominal_body_radius',0.)==(.12 if args.protection_mode=='nominal' else 0.))
    result['compact_history_configured']=(meta.get('compact_solver_history',False)==(args.compact_history_profile or args.nominal_mainline_profile))
    result['cycle_scheduler_configured']=(meta.get('cycle_scheduler_guard',False)==args.cycle_scheduler_profile)
    result['cycle_budget_configured']=(meta.get('cycle_budget_guard',False)==args.cycle_budget_profile and meta.get('budget_objective_gap',0.)==args.budget_objective_gap)
    result['noise_configured']=all(meta.get(k,d)==getattr(args,k) for k,d in [('known_noise_sigma',0.),('known_noise_alpha',.01),('known_range_error',0.),('known_transform_error',0.)])
    result['known_radius_refine_configured']=(meta.get('known_radius_refine',False)==result['known_radius_refine'])
    result['known_radius_configured']=all(meta.get(k,default)==getattr(args,k) for k,default in [('known_radius',0.),('known_radius_tolerance',.005),('known_point_error',.01)])
    result['circle_prior_configured']=(meta.get('circle_prior_retention',False)==result['circle_prior_retention'])
    result['geometry_observer_configured']=(meta.get('geometry_observer','mvee')==args.motion_geometry_observer)
    result['return_configured']=(meta.get('spatial_predictive_return',False)==result['spatial_predictive_return'])
    result['shift_durations_configured']=(meta.get('spatial_shift_durations',[4.5,6.,7.5])==shift_durations)
    result['lateral_extras_configured']=(meta.get('spatial_section_candidates',False)==bool(args.section_clearance or args.single_comparison_profile) and meta.get('spatial_lateral_extras',[.12,.22,.32])==extras)
    result['activation_configured']=(meta.get('spatial_activation_threshold',-1.)==args.spatial_activation_threshold and meta.get('spatial_activation_preview_seconds',1.)==args.spatial_activation_preview_seconds)
    result['spatial_prefix_retention_effective']=effective_spatial_prefix_retention(result['spatial_pass'],result['spatial_prefix_retention'],args.robots)
    result['spatial_backend_configured']=(meta.get('spatial_compiled_rollout',False)==result['spatial_compiled_rollout'] and meta.get('spatial_timeout_carry',False)==result['spatial_timeout_carry'] and meta.get('spatial_prefix_retention',False)==result['spatial_prefix_retention_effective'] and meta.get('spatial_runtime_guard',False)==result['spatial_runtime_guard'])
    result['seed_policy_configured']=(meta.get('pending_seed_with_backup')==result['pending_seed_with_backup'] and meta.get('log_mpc_inputs')==result['log_mpc_inputs'])
    result['transport_geometry_configured']=(bool(json.loads(metadata_path.read_text()).get('transport_geometry',False))==result['transport_geometry']) if metadata_path.exists() else False
    result['adaptive_recovery_configured']=(bool(json.loads(metadata_path.read_text()).get('adaptive_recovery',False))==result['adaptive_recovery']) if metadata_path.exists() else False
    result['no_truth_input_passed']=bool(audit) and not any(topic in audit for topic in ('/gazebo/model_states','/cbf/scenario/truth','/gazebo/set_model_state'))
    bin_specs=json.loads((out/'dynamic_scenario.json').read_text()).get('specifications',[]) if (out/'dynamic_scenario.json').exists() else []
    expected_version=({'control':'five_robot_bin012_v1_2026_11_19','low_original':'five_robot_speed012_original_v1_2026_12_01','low_aligned':'five_robot_speed012_aligned_v1_2026_12_01'}[args.leader_speed_profile] if args.leader_speed_profile else 'five_robot_bin012_v1_2026_11_19')
    if args.five_two_actor_profile:expected_version=FIVE_MULTI_VERSION
    expected_speed=.12 if args.leader_speed_profile in ('low_original','low_aligned') else .15
    result['leader_speed_configured']=(not args.leader_speed_profile or (meta.get('leader_line_velocity')==expected_speed and meta.get('active_protocol',{}).get('reference_velocity')==[expected_speed,0.]))
    result['bin_profile_configured']=not args.five_bin_profile or (meta.get('active_protocol',{}).get('version')==expected_version and bool(bin_specs) and all(s['radius']==.12 for s in bin_specs))
    result['own_scan_only']=all(sorted(topic for topic,members in audit.items()
        if '/tb3_controller_cbf_'+str(i) in members and topic.endswith('/scan'))==['/tb3_'+str(i)+'/scan'] for i in range(args.robots))
    if args.single_comparison_profile:
        result['single_comparison']=check_single_comparison(meta,args)
    if args.five_two_actor_profile:result['five_two_actor_profile']=check_five_multi_metadata(meta)
    result['passed']=(failure is None and bool(completed) and (out/'RESULTS_SAVED').exists()
        and (not args.check_prediction_markers or result['prediction_markers']['passed'])
        and (not args.capture_rviz or result['rviz_capture']['passed'])
        and len(result['robot_statistics'])==args.robots and result.get('dynamic_clearance_min',-1)>0.
        and result.get('peer_clearance_min',-1)>0. and result.get('static_clearance_min',-1)>0.
        and result['return_stability_configured'] and result['return_admission_configured'] and result['return_curvature_configured'] and result['return_owner_configured'] and result['return_retime_configured'] and result['cohort_contraction_configured'] and result['peer_radius_configured'] and result['leader_speed_configured'] and result['actuation_delta_configured'] and result['local_worker_configured'] and result['mainline_mode_configured'] and result['compact_history_configured'] and result['cycle_scheduler_configured'] and result['cycle_budget_configured'] and result['noise_configured'] and result['known_radius_refine_configured'] and result['known_radius_configured'] and result['bin_profile_configured'] and result['local_cluster_recording_passed'] and result['circle_prior_configured'] and result['geometry_observer_configured'] and result['return_configured'] and result['shift_durations_configured'] and result['activation_configured'] and result['lateral_extras_configured'] and result['spatial_backend_configured'] and result['own_scan_only'] and result['spatial_pass_configured'] and result['local_reference_configured'] and result['no_truth_input_passed'] and result['seed_configured'] and result['progress_configured'] and result['execution_backup_configured'] and result['infeasible_escape_configured'] and result['predictive_bypass_configured'] and result['active_guidance_only_configured'] and result['risk_configured'] and result['core_mode_configured'] and result['seed_policy_configured'] and result['horizon_configured'] and result['rear_configured'] and result['transport_geometry_configured'] and result['adaptive_recovery_configured']
        and all(s['last_time']>args.duration-.5 and s['dynamic_cycles']>0 and np.isfinite(s['window_final_error']) and s['window_final_error']<.25
                for s in result['robot_statistics'].values()))
    if active:
        if args.five_two_actor_profile:result['passed'] &= result['five_two_actor_profile']['passed']
        if args.single_comparison_profile:
            result['passed'] &= result['single_comparison']['passed']
        result['base_passed']=result['passed']
        try:continuous=(evaluate_five_multi_run(out,base_passed=result['base_passed']) if args.five_two_actor_profile
                        else evaluate_team_run(out,base_passed=result['base_passed']) if args.robots==2
                        else evaluate_five_run(out,base_passed=result['base_passed']) if args.five_motion_profile
                        else evaluate_multi_run(out,base_passed=result['base_passed']) if args.two_dynamic_actor_scene
                        else evaluate_active_run(out,base_passed=result['base_passed']))
        except Exception as exc:continuous=dict(passed=False,failed_checks=['active_evaluation_error'],error=str(exc))
        (out/'active_evaluation.json').write_text(json.dumps(continuous,indent=2,allow_nan=False))
        result.update(acceptance_protocol=expected_version if args.leader_speed_profile else 'five_robot_bin012_v1' if args.five_bin_profile else 'five_robot_motion_v1' if args.five_motion_profile else 'two_robot_motion_v1' if args.robots==2 else 'active_motion_v1',active_motion=continuous,passed=continuous['passed'])
        if args.two_dynamic_actor_scene:result['acceptance_protocol']='single_two_actor_v1_2026_12_12'
        if args.five_two_actor_profile:result['acceptance_protocol']=FIVE_MULTI_VERSION
    (out/'evaluation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
