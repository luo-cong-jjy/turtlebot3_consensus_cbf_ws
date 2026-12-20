"""Verify and load the preserved October 20 controller in an isolated process."""
import hashlib,importlib.util,json,sys,math
from pathlib import Path

P=Path(__file__).resolve().parents[1]


def verify_snapshot(package=P):
    p=Path(package);source=json.loads((p/'config/cbf_teacher_static_source.json').read_text())
    if hashlib.sha256((p/'config/cbf_teacher_static_mpc.yaml').read_bytes()).hexdigest()!=source['derived_mpc_config_sha256']:
        raise ValueError('Teacher mathematical defaults SHA mismatch')
    for row in source['files']:
        path=p/row['local']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Teacher snapshot SHA mismatch: '+row['local'])
    return source


def load_snapshot(package=P,controller=True):
    """Only call in the dedicated teacher process, never a current MPC worker.

    The old controller prepends today's package paths during import. Preloading
    its exact old dependency names prevents accidentally mixing new solvers
    with the preserved controller. Source bytes remain unchanged.
    """
    p=Path(package);verify_snapshot(p);folder=p/'scripts/teacher_static_2026_10_20'
    modules=[('mpc_dcbf_static_obstacles','teacher_geometry.py'),
        ('mpc_dcbf_cached_solver','teacher_solver.py'),('cbf_mpc_core','teacher_core.py')]
    if controller:modules.append(('teacher_cbf_controller','teacher_controller.py'))
    loaded={}
    for name,filename in modules:
        spec=importlib.util.spec_from_file_location(name,folder/filename)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module
        spec.loader.exec_module(module);loaded[name]=module
    return loaded


def identity(package=P,per_scan=False):
    s=verify_snapshot(package)
    row=next(v for v in s['files'] if v['original']=='scripts/tb3_controller_node_cbf.py')
    return dict(controller=row['local'],controller_sha256=row['sha256'],
        role='oct20_teacher_static_integrated_mpc_dcbf',source_tag=s['tag'],
        original_source_commit=s['commit'],external_motion_prediction=False,
        static_accumulation=not per_scan,snapshot_files=s['files'],
        adaptations=s['task_adaptations'],published_first_paper_baseline=False,
        static_accumulation_override='disabled for per-scan diagnostic' if per_scan else None)


def verify_parameters(params,package=P,per_scan=False,duration=180.,scene_profile='legacy'):
    """Check original controller settings and current task before any launch."""
    import yaml
    p=Path(package);source=verify_snapshot(p)
    cfg=source['math_defaults']
    required={'/cbf/formation_radius':.4,'/cbf/peer_radius':.20,
        '/cbf/pinning':[1,0,0,0,0],'/cbf/observer_eta':.7,
        '/cbf/dynamic_prediction':False,'/cbf/realtime_solver':True,
        '/cbf/control_budget_ms':100.,'/cbf/nlp_budget_ms':65.,
        '/cbf/dual_warm_start':True,'/cbf/stagger_callbacks':True,
        '/cbf/recovery_gamma':.03,'/cbf/stall_recovery':True,
        '/cbf/trajectory_type':'eight_slow_slow','/eight_scene/method':'teacher_static',
        '/eight_scene/profile':scene_profile,
        '/cbf/world_file':str((p/'worlds/consensus_obstacle_1.world').resolve()),
        '/tb3_virtual_leader/leader_node/trajectory_type':'eight_slow_slow',
        '/tb3_virtual_leader/leader_node/total_time':duration,
        '/tb3_virtual_leader/leader_node/leader_init_x':.3,
        '/tb3_virtual_leader/leader_node/leader_init_y':0.}
    required.update({'/cbf/mpc/'+k:v for k,v in cfg.items()})
    for i in range(5):required['/teacher_controller_'+str(i)+'/static_accumulation']=not per_scan
    differences={}
    for k,wanted in required.items():
        actual=params.get(k,'legacy') if k=='/eight_scene/profile' else params.get(k)
        if isinstance(wanted,bool):same=isinstance(actual,bool) and actual==wanted
        elif isinstance(wanted,(int,float)):same=isinstance(actual,(int,float)) and not isinstance(actual,bool) and math.isclose(actual,wanted,abs_tol=1e-9,rel_tol=1e-9)
        else:same=actual==wanted
        if not same:differences[k]={'expected':wanted,'actual':actual}
    rule=json.loads((p/'config/cbf_eight_latest_full.json').read_text())
    for relative,expected in rule['fixed_source_sha256'].items():
        if hashlib.sha256((p/relative).read_bytes()).hexdigest()!=expected:differences[relative]='Current scene/task source changed'
    if scene_profile=='one_shot':
        from cbf_baseline_scene import make_case
        frozen=json.loads((p/'config/cbf_eight_one_shot_protocol.json').read_text())
        for relative,expected in frozen['fixed_source_sha256'].items():
            if hashlib.sha256((p/relative).read_bytes()).hexdigest()!=expected:differences[relative]='One-shot scene source changed'
        if hashlib.sha256(json.dumps(make_case('eight','one_shot'),sort_keys=True).encode()).hexdigest()!=frozen['scene_fingerprint']:
            differences['scene_fingerprint']='One-shot scene construction changed'
    return dict(passed=not differences,differences=differences,source_tag=source['tag'],
        static_accumulation=not per_scan,scope='Historical source and same-task preflight only; not a Gazebo run')
