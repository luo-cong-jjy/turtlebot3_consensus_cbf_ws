#!/usr/bin/env python3
"""Original-paper baseline vs opt-in curved full method: development only."""
import argparse,csv,json,os,sys,time,subprocess,hashlib,threading,re
from pathlib import Path
import xmlrpc.client
import numpy as np
from run_cbf_gazebo import free_port,stop
P=Path(__file__).resolve().parents[2];REPO=P.parents[1]
sys.path.insert(0,str(P/'scripts'))
from cbf_baseline_scene import make_case,baseline_reference,static_clearance


def save_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(out,truth,epoch,commands,histories,duration,complete,failure,graph,scene_case=None):
    report=dict(completed=complete,failure=failure,controller_experiment=True,development_only=True,truth_samples=len(truth),graph=graph)
    save_csv(out/'world_truth.csv',truth)
    for i in range(5):
        save_csv(out/('command_'+str(i)+'.csv'),commands[i]);save_csv(out/('history_'+str(i)+'.csv'),histories[i])
    if epoch is None or not truth:
        report['metrics_available']=False;(out/'evaluation.json').write_text(json.dumps(report,indent=2));return
    t=np.array([r['ros_time']-epoch for r in truth]);mask=(t>=0)&(t<=duration)
    t=t[mask];rows=[r for r,m in zip(truth,mask) if m]
    if len(t)<2:
        report['metrics_available']=False;(out/'evaluation.json').write_text(json.dumps(report,indent=2));return
    # Original analytic position at logical t. baseline_reference itself applies +0.1.
    leader,velocity=baseline_reference('eight',t-.1)
    positions=np.array([[[r['x'+str(i)],r['y'+str(i)]] for r in rows] for i in range(5)])
    offsets=.4*np.c_[np.cos(np.arange(5)*2*np.pi/5),np.sin(np.arange(5)*2*np.pi/5)]
    targets=leader[None]+offsets[:,None];error=np.linalg.norm(positions-targets,axis=2)
    actors=(scene_case or make_case('eight'))['actors'];all_metrics={};pair=[]
    for i in range(5):
        per_actor={}
        for k,a in enumerate(actors):
            xy=np.array([[r['ax'+str(k)],r['ay'+str(k)]] for r in rows])
            distance=np.linalg.norm(positions[i]-xy,axis=1)-.13-a['radius']
            idx=int(np.argmin(distance));per_actor[a['name']]=dict(minimum_proxy_surface_gap=float(distance[idx]),time_of_minimum=float(t[idx]),overlap_samples=int((distance<0).sum()))
        # Original static geometry, evaluated offline only.
        static=np.array([static_clearance('eight',xy,np.array([1.,0.]),0.,.13) for xy in positions[i]])
        wall=np.minimum((positions[i]-[-4.085,-4.015]).min(axis=1),([4.115,4.185]-positions[i]).min(axis=1))-.13
        path=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(positions[i],axis=0),axis=1))]
        indices=np.searchsorted(t,t-1.);eligible=t-t[indices]>=.9
        rolling=(path-path[indices])/np.maximum(t-t[indices],1e-9)
        tail=t>=max(5.,duration-3.)
        all_metrics[str(i)]=dict(mean_position_error=float(error[i,t>=5].mean()) if np.any(t>=5) else None,max_position_error=float(error[i].max()),final_position_error=float(error[i,-1]),last_three_seconds_mean_error=float(error[i,tail].mean()) if tail.any() else None,minimum_static_proxy_gap=float(static.min()),minimum_wall_proxy_gap=float(wall.min()),actors=per_actor,path_length=float(path[-1]),minimum_one_second_motion=float(rolling[eligible].min()) if eligible.any() else None,low_motion_windows=int((rolling[eligible]<.02).sum()),command_samples=len(commands[i]),history_samples=len(histories[i]))
    for i in range(5):
        for j in range(i+1,5):
            delta=positions[i]-positions[j];gap=np.linalg.norm(delta,axis=1)-.26
            pair.append(dict(robots=[i,j],minimum_proxy_gap=float(gap.min()),final_relative_error=float(np.linalg.norm(delta[-1]-(offsets[i]-offsets[j])))))
    report.update(metrics_available=True,time_range=[float(t[0]),float(t[-1])],robots=all_metrics,peer_pairs=pair,minimum_peer_proxy_gap=min(r['minimum_proxy_gap'] for r in pair),maximum_final_relative_error=max(r['final_relative_error'] for r in pair),limits='Finite sampled circular proxy gaps, not physical safety. Common world targets and R0.4 task; controller identity and adaptations are recorded separately. Algorithms/perception differ. No formal ranking.')
    (out/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(out/'comparison_arrays.npz',time=t,positions=positions,targets=targets,error=error)


def main():
    import shutil
    from datetime import datetime,timezone,timedelta
    from cbf_eight_capture import (LiveJournal,StopRequest,atomic_json,plot_capture,
        finalize_capture,source_archive,experiment_launch_command)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['ours','baseline','teacher_static'],required=True)
    p.add_argument('--teacher-no-static-accumulation',action='store_true',help='Teacher core only: explicit per-scan variant, not its original accumulated map')
    p.add_argument('--duration',type=float,default=180.)
    p.add_argument('--seed',type=int,default=733)
    p.add_argument('--output',type=Path,help='New directory; default is a unique data_collect directory')
    p.add_argument('--wall-timeout',type=float,default=1200.)
    p.add_argument('--export-timeout',type=float,default=60.)
    p.add_argument('--gui',action='store_true',help='Show Gazebo')
    p.add_argument('--rviz',action='store_true',help='Show RViz')
    p.add_argument('--no-rosbag',action='store_true',help='Disable raw sensor/TF bag recording explicitly')
    p.add_argument('--static-tracking-diagnostic',action='store_true',help='Internal static tracking branch, never full-method qualification')
    p.add_argument('--successor-backup-guard',action='store_true',help='Existing extra-step backup check for ours')
    p.add_argument('--full-standard',action='store_true',help='Fixed complete 180s latest eight run; verifies full features and task parameters')
    p.add_argument('--delta-limit-diagnostic',action='store_true',help='Simulation-only full V3 with hard increments disabled; distinct diagnostic protocol')
    p.add_argument('--circle-consistency-candidate',action='store_true',help='V3 plus measured circle-association consistency, with original hard increments')
    p.add_argument('--one-shot-scene',action='store_true',help='Three scheduled one-way intrusions, safe final parking; separate environment from old loops')
    p.add_argument('--outbound-update-candidate',action='store_true',help='Autonomous preference among qualified outbound references using observed forecast updates')
    p.add_argument('--geometry-reacquisition-candidate',action='store_true',help='Observed-geometry reinterpretation after circle centre loss, with 4cm soft trigger')
    p.add_argument('--corridor-geometry-candidate',action='store_true',help='Encoded 0.12m footprint and inferred-radius partial arc fits, signed 0.22m/s bounds')
    p.add_argument('--full-window-backup-candidate',action='store_true',help='Finite full-window backup under unchanged gamma/model after normal plans fail')
    p.add_argument('--peer-braking-candidate',action='store_true',help='Selective close-following peer stopping hypothesis')
    p.add_argument('--execution-window-candidate',action='store_true',help='Dual-model full-window backup with measured execution response')
    p.add_argument('--peer-conflict-window-candidate',action='store_true',help='Include approaching peers in execution-aware search and retain braking hypothesis while slowing')
    p.add_argument('--static-dynamic-candidate',action='store_true',help='Confirmed stationary objects use compact measurement geometry and static covariance propagation')
    p.add_argument('--reference-circle-candidate',action='store_true',help='Qualified direct free-circle fit geometry with estimated fit uncertainty')
    a=p.parse_args()
    if a.reference_circle_candidate and not a.static_dynamic_candidate:p.error('Reference circle requires static/dynamic candidate')
    if a.static_dynamic_candidate and not a.peer_conflict_window_candidate:p.error('Static/dynamic candidate requires peer conflict window')
    if a.peer_conflict_window_candidate and not a.execution_window_candidate:p.error('Peer conflict window requires execution-aware window')
    if a.execution_window_candidate and not a.peer_braking_candidate:p.error('Execution-aware window requires peer-braking candidate')
    if a.peer_braking_candidate and not a.full_window_backup_candidate:p.error('Peer braking requires full-window backup candidate')
    if a.full_window_backup_candidate and not a.corridor_geometry_candidate:p.error('Full-window backup requires the independent corridor candidate')
    if a.corridor_geometry_candidate and (not a.outbound_update_candidate or a.geometry_reacquisition_candidate):p.error('Corridor candidate requires update candidate and excludes coarse reacquisition')
    if a.geometry_reacquisition_candidate and not a.outbound_update_candidate:p.error('Geometry reacquisition requires the independent update candidate')
    if a.outbound_update_candidate and not (a.circle_consistency_candidate and a.one_shot_scene and a.full_standard):p.error('Update candidate requires full circle candidate in the preserved arrow scene')
    if a.one_shot_scene and a.static_tracking_diagnostic:p.error('One-shot scene is not the static-only diagnostic')
    if a.circle_consistency_candidate and (a.method!='ours' or not a.full_standard or a.static_tracking_diagnostic or a.delta_limit_diagnostic):p.error('Circle candidate requires separate full-standard ours with hard increments')
    if a.delta_limit_diagnostic and (a.method!='ours' or not a.full_standard or a.static_tracking_diagnostic):p.error('Delta diagnosis requires full-standard ours, no static diagnostic')
    if a.teacher_no_static_accumulation and a.method!='teacher_static':p.error('Teacher per-scan override requires --method teacher_static')
    if a.static_tracking_diagnostic and a.method!='ours':p.error('Static diagnostic is an internal ours branch')
    if a.successor_backup_guard and a.method!='ours':p.error('--successor-backup-guard requires --method ours')
    full_rule=None
    if a.full_standard:
        from cbf_eight_full_run import profile,validate_cli,delta_diagnostic_profile,circle_consistency_profile,one_shot_profile
        full_rule=(circle_consistency_profile() if a.circle_consistency_candidate else delta_diagnostic_profile() if a.delta_limit_diagnostic else profile())
        if a.one_shot_scene:full_rule=one_shot_profile(full_rule)
        if a.outbound_update_candidate:
            from cbf_eight_full_run import outbound_update_profile
            full_rule=outbound_update_profile(full_rule)
        if a.geometry_reacquisition_candidate:
            from cbf_eight_full_run import geometry_reacquisition_profile
            full_rule=geometry_reacquisition_profile(full_rule)
        if a.corridor_geometry_candidate:
            from cbf_eight_full_run import corridor_geometry_profile
            full_rule=corridor_geometry_profile(full_rule)
        if a.full_window_backup_candidate:
            from cbf_eight_full_run import full_window_backup_profile
            full_rule=full_window_backup_profile(full_rule)
        if a.peer_braking_candidate:
            from cbf_eight_full_run import peer_braking_profile
            full_rule=peer_braking_profile(full_rule)
        if a.execution_window_candidate:
            from cbf_eight_full_run import execution_window_profile
            full_rule=execution_window_profile(full_rule)
        if a.peer_conflict_window_candidate:
            from cbf_eight_full_run import peer_conflict_window_profile
            full_rule=peer_conflict_window_profile(full_rule)
        if a.static_dynamic_candidate:
            from cbf_eight_full_run import static_dynamic_profile
            full_rule=static_dynamic_profile(full_rule)
        if a.reference_circle_candidate:
            from cbf_eight_full_run import reference_circle_profile
            full_rule=reference_circle_profile(full_rule)
        differences=validate_cli(a,full_rule)
        if differences:p.error('Full standard requires ours, full 180s, seed733, raw bag and successor guard: '+str(differences))
    if not all(np.isfinite(v) and v>0 for v in (a.duration,a.wall_timeout,a.export_timeout)):
        p.error('Durations and timeouts must be finite and positive')
    scene_case=make_case('eight','one_shot' if a.one_shot_scene else 'legacy')
    mode='static_diagnostic' if a.static_tracking_diagnostic else 'full'
    if a.method=='teacher_static':mode='teacher_static_per_scan' if a.teacher_no_static_accumulation else 'teacher_static_accumulated'
    if a.one_shot_scene:mode+='_one_shot'
    if a.successor_backup_guard:mode+='_successor'
    if a.full_standard:mode=full_rule['id']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d-%H-%M-%S-%f')
    out=(a.output if a.output else P/'data_collect'/(stamp+'-eight-'+a.method+'-'+mode+'-结果')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    print('实验输出目录:',out,flush=True)
    print('按一次 Ctrl+C 提前结束；程序会停止本次进程并保存数据，请等待 RUN_SAVED 提示。',flush=True)
    if a.full_standard:print('完整标准：等待180秒自动结束；提前中断会保存记录，但不算完整结果。',flush=True)
    if a.delta_limit_diagnostic:print('仿真诊断组：仅关闭硬控制增量界；绝对速度、DCBF和场景保留，不是正式V3资格组。',flush=True)
    if a.reference_circle_candidate:print('参考包络候选：可靠自由圆弧采用单次直接几何与拟合不确定性，保留原CV预测增长、执行缓冲及车体裕量。',flush=True)
    if a.static_dynamic_candidate:print('静动态分离候选：可靠静止证据选择紧凑回波包络及静态均值预测，运动或未确认目标继续CV。',flush=True)
    if a.peer_conflict_window_candidate:print('同伴交会全窗候选：将接近的同伴纳入实测响应搜索，并保留减速期间的停车占据预测。',flush=True)
    if a.execution_window_candidate:print('执行响应全窗候选：近移动外部障碍时核对实测速度响应，有限搜索同时验证两模型，原gamma/输入/几何保持。',flush=True)
    if a.peer_braking_candidate:print('同伴制动预测候选：按实测速度和相对位置选择紧距离跟车，提前检查前车可能沿预测路径停车的占据范围。',flush=True)
    if a.full_window_backup_candidate:print('全窗后备候选：原gamma/几何/输入界保持，仅正常全窗计划不可用时有限搜索并重验N10，额外1cm为候选工程余量。',flush=True)
    if a.corridor_geometry_candidate:print('通道几何候选：物理速度[-0.22,0.22]，0.12m车体裕量已编码进椭圆，求解器不重复扣裕量；停用宽补全。',flush=True)
    if a.geometry_reacquisition_candidate:print('退化重估候选：软触发4厘米，原硬裕量12厘米，圆中心失观超过原超时后按当前测量重估；条件形状补全不等于物理安全证明。',flush=True)
    if a.outbound_update_candidate:print('自主候选更新余量优先：不指定左右侧；场景和原硬约束保持，等待完整180秒验证。',flush=True)
    if a.circle_consistency_candidate:print('V4候选：恢复原硬增量，仅核查圆形身份与新观测是否矛盾；完整闭环效果待验证。',flush=True)
    if a.one_shot_scene:
        starts='/'.join(format(actor['start_time'],'g') for actor in scene_case['actors'])
        events='/'.join(format(actor['event'],'g') for actor in scene_case['actors'])
        print('由内向外单次场景：'+starts+'秒起步，'+events+'秒名义交会，穿出后停在轨迹外侧；不自动折返。',flush=True)
    request=StopRequest();request.install();journal=LiveJournal(out/'live')
    env=os.environ.copy();env.pop('ROS_HOSTNAME',None);env.pop('ROS_NAMESPACE',None)
    children=[];streams=[];truth=[];commands={i:[] for i in range(5)};histories={i:[] for i in range(5)}
    epochs=[];finished=[];failure=None;graph=None;lock=threading.RLock();accepting=threading.Event();accepting.set()
    shutdown_pub=None;rospy=None;bag_process=None;normal_complete=False;interrupted=False
    cutoff=None;cbf_export_complete=False;save_errors=[];cleanup_errors=[];exit_reason='failure'
    def launch(cmd,label):
        f=(out/(label+'.log')).open('w');streams.append(f)
        child=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        children.append(child);return child
    begin=time.monotonic()
    try:
        if not a.no_rosbag and shutil.which('rosbag') is None:
            raise RuntimeError('rosbag is unavailable; source ROS or explicitly use --no-rosbag')
        port=free_port()
        env.update(ROS_MASTER_URI='http://127.0.0.1:'+str(port),GAZEBO_MASTER_URI='http://127.0.0.1:'+str(free_port()),ROS_IP='127.0.0.1',ROS_HOME=str(out/'ros'),ROS_LOG_DIR=str(out/'roslog'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',TURTLEBOT3_MODEL='burger',GAZEBO_MODEL_DATABASE_URI='')
        os.environ.pop('ROS_HOSTNAME',None);os.environ.pop('ROS_NAMESPACE',None);os.environ.update(env)
        manifest=source_archive(P,out)
        launch_command=experiment_launch_command(P,a.method,a.duration,out,a.seed,a.gui,a.rviz,a.static_tracking_diagnostic,a.successor_backup_guard,a.teacher_no_static_accumulation,a.delta_limit_diagnostic,a.circle_consistency_candidate,a.one_shot_scene,a.outbound_update_candidate,a.geometry_reacquisition_candidate,a.corridor_geometry_candidate,a.full_window_backup_candidate,a.peer_braking_candidate,a.execution_window_candidate,a.peer_conflict_window_candidate,a.static_dynamic_candidate,a.reference_circle_candidate)
        if a.method=='teacher_static':
            from cbf_teacher_static_snapshot import identity as teacher_identity
            identity=teacher_identity(P,a.teacher_no_static_accumulation)
        else:
            identity=dict(controller='scripts/tb3_controller_node.py' if a.method=='baseline' else 'scripts/tb3_controller_node_cbf.py',
                baseline_role='original_retained_published_method_ros_baseline',
                baseline_adapter_changes=['R=0.4 via existing bb parameter','startup readiness barrier','original __main__ log-variable binding'],
                baseline_is_oct20_integrated_cbf=False)
            identity['controller_sha256']=manifest[identity['controller']]
        atomic_json(out/'run_manifest.json',dict(method=a.method,controller_identity=identity,static_tracking_diagnostic=a.static_tracking_diagnostic,delta_limit_diagnostic=a.delta_limit_diagnostic,circle_consistency_candidate=a.circle_consistency_candidate,one_shot_scene=a.one_shot_scene,outbound_update_candidate=a.outbound_update_candidate,geometry_reacquisition_candidate=a.geometry_reacquisition_candidate,corridor_geometry_candidate=a.corridor_geometry_candidate,full_window_backup_candidate=a.full_window_backup_candidate,peer_braking_candidate=a.peer_braking_candidate,execution_window_candidate=a.execution_window_candidate,peer_conflict_window_candidate=a.peer_conflict_window_candidate,static_dynamic_candidate=a.static_dynamic_candidate,reference_circle_candidate=a.reference_circle_candidate,successor_backup_guard=a.successor_backup_guard,full_standard=a.full_standard,full_standard_profile=full_rule['id'] if full_rule else None,full_standard_rule=full_rule,seed=a.seed,duration=a.duration,gui=a.gui,rviz=a.rviz,rosbag_enabled=not a.no_rosbag,source_snapshot='source_snapshot.tar',launch_command=launch_command,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),source_git_status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True),files=manifest,scene_profile=scene_case,scope=__doc__))
        print('控制源码:',identity['controller'],'SHA-256:',identity['controller_sha256'],flush=True)
        if request.event.is_set():raise InterruptedError('Stop requested before startup')
        print('静态检查启动文件（不启动节点）:',launch_command[1],flush=True)
        with (out/'launch_preflight.log').open('w') as preflight:
            check=subprocess.run([launch_command[0],'--nodes']+launch_command[1:],cwd=REPO,env=env,
                stdout=preflight,stderr=subprocess.STDOUT,timeout=30)
        if request.event.is_set():raise InterruptedError('Stop requested during launch preflight')
        if check.returncode!=0:raise RuntimeError('Launch preflight failed; see launch_preflight.log')
        if a.one_shot_scene:
            from audit_cbf_eight_one_shot import audit as audit_scene
            atomic_json(out/'one_shot_scene_audit.json',audit_scene(scene_case))
        if a.method=='teacher_static':
            import yaml
            from cbf_teacher_static_snapshot import verify_parameters as verify_teacher_parameters
            with (out/'teacher_protocol_params.yaml').open('w') as f,(out/'teacher_protocol_preflight.log').open('w') as err:
                checked=subprocess.run([launch_command[0],'--dump-params']+launch_command[1:],cwd=REPO,env=env,stdout=f,stderr=err,timeout=30)
            if checked.returncode!=0:raise RuntimeError('Teacher protocol parameter parsing failed')
            verification=verify_teacher_parameters(yaml.safe_load((out/'teacher_protocol_params.yaml').read_text()),P,a.teacher_no_static_accumulation,a.duration,'one_shot' if a.one_shot_scene else 'legacy')
            atomic_json(out/'teacher_protocol_verification.json',verification)
            if not verification['passed']:raise RuntimeError('Teacher protocol mismatch: '+str(verification['differences']))
        if a.full_standard:
            import yaml
            from cbf_eight_full_run import verify_parameters
            with (out/'full_protocol_params.yaml').open('w') as f,(out/'full_protocol_preflight.log').open('w') as err:
                checked=subprocess.run([launch_command[0],'--dump-params']+launch_command[1:],cwd=REPO,env=env,stdout=f,stderr=err,timeout=30)
            if checked.returncode!=0:raise RuntimeError('Full protocol parameter parsing failed')
            verification=verify_parameters(yaml.safe_load((out/'full_protocol_params.yaml').read_text()),P,full_rule)
            atomic_json(out/'full_protocol_verification.json',verification)
            if not verification['passed']:raise RuntimeError('Full protocol mismatch: '+str(verification['differences']))
        launch(['roscore','-p',str(port)],'master');server=xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
        for _ in range(200):
            if request.event.is_set():raise InterruptedError('Stop requested during master startup')
            try:
                if server.getPid('/eight_eval')[0]==1:break
            except (OSError,xmlrpc.client.Error):pass
            time.sleep(.1)
        else:raise RuntimeError('Master startup failure')
        import rospy
        rospy.set_param('/use_sim_time',True)
        from gazebo_msgs.msg import ModelStates
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Bool
        from tb3_distributed_control.msg import LeaderHistoryData,RobotHistoryData
        rospy.init_node('eight_development_evaluator',anonymous=True,disable_signals=True)
        shutdown_pub=rospy.Publisher('/system/shutdown',Bool,queue_size=1,latch=True)
        if not a.no_rosbag:
            topics=['/clock','/leader/history','/tb3_virtual_leader/state','/system/shutdown','/tf','/tf_static']
            for i in range(5):
                topics.extend('/tb3_'+str(i)+'/'+name for name in ('scan','odom','cmd_vel','observer_state','history','cbf_diagnostics'))
            bag_process=launch(['rosbag','record','--lz4','-O',str(out/'sensor_inputs.bag')]+topics+['__name:=eight_sensor_recorder'],'rosbag')
        def leader(msg):
            with lock:
                if not accepting.is_set():return
                if not epochs:epochs.append(msg.ros_timestamp-msg.trajectory_time)
                journal.append('leader_history',{k:getattr(msg,k) for k in msg.__slots__})
        actor_names=[b['name'] for b in scene_case['actors']]
        def models(msg):
            with lock:
                if not accepting.is_set():return
                now=rospy.get_time()
                if truth and now-truth[-1]['ros_time']<.049:return
                names=['tb3_'+str(i) for i in range(5)]+actor_names
                if not epochs or not all(n in msg.name for n in names):return
                row=dict(ros_time=now)
                for i,name in enumerate(names):
                    pose=msg.pose[msg.name.index(name)];prefix='' if i<5 else 'a';k=i if i<5 else i-5
                    row[prefix+'x'+str(k)]=pose.position.x;row[prefix+'y'+str(k)]=pose.position.y
                truth.append(row);journal.append('world_truth',row)
        def command(msg,i):
            with lock:
                if not accepting.is_set():return
                row=dict(ros_time=rospy.get_time(),v=msg.linear.x,w=msg.angular.z)
                commands[i].append(row);journal.append('command_'+str(i),row)
        def history(msg):
            with lock:
                if not accepting.is_set():return
                row={k:getattr(msg,k) for k in msg.__slots__}
                histories[msg.robot_id].append(row);journal.append('history_'+str(msg.robot_id),row)
        subscribers=[rospy.Subscriber('/leader/history',LeaderHistoryData,leader,queue_size=100),rospy.Subscriber('/gazebo/model_states',ModelStates,models,queue_size=1),rospy.Subscriber('/system/shutdown',Bool,lambda m:finished.append(True) if m.data else None)]
        for i in range(5):
            subscribers.append(rospy.Subscriber('/tb3_'+str(i)+'/cmd_vel',Twist,command,callback_args=i,queue_size=100))
            if a.method in ('baseline','teacher_static'):subscribers.append(rospy.Subscriber('/tb3_'+str(i)+'/history',RobotHistoryData,history,queue_size=100))
        process=launch(launch_command,'launch')
        last=0.
        while time.monotonic()-begin<a.wall_timeout:
            if request.event.is_set():
                interrupted=True;exit_reason='user_interrupt'
                cutoff=max(0.,rospy.get_time()-epochs[0]) if epochs else 0.;break
            if journal.error:raise RuntimeError('Live capture error: '+journal.error)
            if process.poll() is not None:raise RuntimeError('Launch exited before completion')
            if bag_process is not None and bag_process.poll() is not None:raise RuntimeError('Raw sensor recorder exited unexpectedly; see rosbag.log')
            if not epochs and time.monotonic()-begin>120:raise TimeoutError('Leader did not start within the 120s startup limit')
            log_tail=(out/'launch.log').read_text(errors='replace')[-65536:]
            if re.search(r'process has died.*exit code [1-9]',log_tail):raise RuntimeError('A launched node exited with an error; see retained launch.log')
            if epochs and graph is None:
                _,_,state=server.getSystemState('/eight_eval');subs=dict(state[1])
                graph=dict(scan_subscribers={n:subs.get('/'+n+'/scan',[]) for n in ['tb3_'+str(i) for i in range(5)]},model_states_subscribers=subs.get('/gazebo/model_states',[]),recording_node='/eight_sensor_recorder' if bag_process is not None else None)
                atomic_json(out/'actual_params.json',rospy.get_param('/cbf'))
            if time.monotonic()-last>=15:
                print(json.dumps(dict(method=a.method,elapsed_wall=round(time.monotonic()-begin),trajectory_time=round(rospy.get_time()-epochs[0],2) if epochs else None,truth_samples=len(truth))),flush=True);last=time.monotonic()
            if finished:
                normal_complete=bool(epochs and truth and truth[-1]['ros_time']-epochs[0]>=a.duration-.5)
                cutoff=a.duration if normal_complete else max(0.,rospy.get_time()-epochs[0]) if epochs else 0.
                exit_reason='normal_completion' if normal_complete else 'external_early_shutdown'
                if normal_complete and a.method in ('baseline','teacher_static') and not all(len(histories[i])>=a.duration*2 for i in range(5)):
                    raise RuntimeError('Historical controller timer/history incomplete')
                break
            time.sleep(.1)
        else:raise TimeoutError('Development run wall timeout')
    except InterruptedError:
        interrupted=True;exit_reason='user_interrupt'
    except KeyboardInterrupt:
        interrupted=True;exit_reason='user_interrupt'
    except Exception as exc:
        failure=repr(exc);exit_reason='failure';print('FAILURE',failure,flush=True)
    finally:
        atomic_json(out/'exit_status_pre_cleanup.json',dict(exit_reason=exit_reason,experiment_completed=normal_complete and failure is None,failure=failure,interrupted=interrupted,planned_duration=a.duration,truth_samples=len(truth),epoch=epochs[0] if epochs else None,scope='Task state before process cleanup; not final save/cleanup success'))
        print('正在停止本次实验并保存数据，请稍候…',flush=True)
        if cutoff is None:
            cutoff=max(0.,min(a.duration,truth[-1]['ros_time']-epochs[0])) if truth and epochs else 0.
        if shutdown_pub is not None:
            try:
                shutdown_pub.publish(True)
                if a.method in ('ours','teacher_static'):
                    end=time.monotonic()+a.export_timeout
                    while not (out/'RESULTS_SAVED').exists() and time.monotonic()<end:
                        if not any(c.poll() is None for c in children[1:]):break
                        time.sleep(.2)
                    cbf_export_complete=(out/'RESULTS_SAVED').exists()
                else:time.sleep(.5)
            except Exception as exc:cleanup_errors.append('ROS shutdown/export: '+repr(exc))
        for child in reversed(children):
            atomic_json(out/'cleanup_progress.json',dict(stage='stopping_owned_process',pid=child.pid))
            try:stop(child)
            except Exception as exc:cleanup_errors.append('Child cleanup: '+repr(exc))
            if child.poll() is None:cleanup_errors.append('Owned process still alive after cleanup: '+str(child.pid))
        with lock:accepting.clear();save_errors.extend(journal.close())
        for stream in streams:stream.close()
        status=dict(exit_reason=exit_reason,method=a.method,static_tracking_diagnostic=a.static_tracking_diagnostic,
            one_shot_scene=a.one_shot_scene,outbound_update_candidate=a.outbound_update_candidate,geometry_reacquisition_candidate=a.geometry_reacquisition_candidate,corridor_geometry_candidate=a.corridor_geometry_candidate,full_window_backup_candidate=a.full_window_backup_candidate,peer_braking_candidate=a.peer_braking_candidate,execution_window_candidate=a.execution_window_candidate,peer_conflict_window_candidate=a.peer_conflict_window_candidate,static_dynamic_candidate=a.static_dynamic_candidate,reference_circle_candidate=a.reference_circle_candidate,
            circle_consistency_candidate=a.circle_consistency_candidate,
            delta_limit_diagnostic=a.delta_limit_diagnostic,
            successor_backup_guard=a.successor_backup_guard,
            full_standard=a.full_standard,full_standard_profile=full_rule['id'] if full_rule else None,
            experiment_completed=normal_complete and failure is None,interrupted=interrupted,
            signal_number=request.signal_number,signal_requests=request.count,failure=failure,
            save_errors=save_errors,cleanup_errors=cleanup_errors,planned_duration=a.duration,evaluation_duration=min(a.duration,cutoff),
            truth_samples=len(truth),live_directory='live',source_snapshot='source_snapshot.tar',
            cbf_export_complete=cbf_export_complete,raw_bag_enabled=not a.no_rosbag)
        status=finalize_capture(out,summarize,(out,truth,epochs[0] if epochs else None,commands,histories,
            min(a.duration,cutoff),normal_complete and failure is None,failure,graph,scene_case),status,plot_capture)
        if status['raw_data_saved']:
            payload='实验记录' if status['trajectory_available'] else '启动日志（尚无轨迹数据）'
            print('RUN_SAVED：'+payload+'已保存到 '+str(out),flush=True)
        if status['save_errors'] or status['analysis_errors'] or status['cleanup_errors']:
            print('部分保存/分析有异常，请查看 '+str(out/'exit_status.json'),flush=True)
        label='EXPERIMENT_FAILED' if failure else 'EXPERIMENT_INTERRUPTED' if interrupted else 'EXPERIMENT_COMPLETED' if normal_complete else 'EXPERIMENT_INCOMPLETE'
        print(label+'：有效轨迹样本 '+str(len(truth))+'，评价时长 '+str(round(min(a.duration,cutoff),3))+' 秒。详情：'+str(out/'exit_status.json'),flush=True)
        request.restore()
    return 1 if failure or status['save_errors'] or status['analysis_errors'] or status['cleanup_errors'] else 128+(request.signal_number or 2) if interrupted else 0


if __name__=='__main__':sys.exit(main())
