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


def summarize(out,truth,epoch,commands,histories,duration,complete,failure,graph):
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
    actors=make_case('eight')['actors'];all_metrics={};pair=[]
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
    report.update(metrics_available=True,time_range=[float(t[0]),float(t[-1])],robots=all_metrics,peer_pairs=pair,minimum_peer_proxy_gap=min(r['minimum_proxy_gap'] for r in pair),maximum_final_relative_error=max(r['final_relative_error'] for r in pair),limits='Finite sampled circular proxy gaps, not physical safety. Original baseline radius parameter is matched to R0.4 via wrapper; algorithms/perception differ. No formal ranking.')
    (out/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(out/'comparison_arrays.npz',time=t,positions=positions,targets=targets,error=error)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--method',choices=['ours','baseline'],required=True);p.add_argument('--duration',type=float,default=180.);p.add_argument('--seed',type=int,default=733);p.add_argument('--output',type=Path,required=True);p.add_argument('--wall-timeout',type=float,default=1200.)
    p.add_argument('--static-tracking-diagnostic',action='store_true',help='Internal static tracking branch, never full-method qualification')
    a=p.parse_args()
    if a.static_tracking_diagnostic and a.method!='ours':p.error('Static diagnostic is an internal ours branch')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.pop('ROS_HOSTNAME',None);env.pop('ROS_NAMESPACE',None);port=free_port()
    env.update(ROS_MASTER_URI='http://127.0.0.1:'+str(port),GAZEBO_MASTER_URI='http://127.0.0.1:'+str(free_port()),ROS_IP='127.0.0.1',ROS_HOME=str(out/'ros'),ROS_LOG_DIR=str(out/'roslog'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',TURTLEBOT3_MODEL='burger',GAZEBO_MODEL_DATABASE_URI='')
    os.environ.pop('ROS_HOSTNAME',None);os.environ.pop('ROS_NAMESPACE',None);os.environ.update(env)
    sources=out/'source_snapshot';sources.mkdir();manifest={}
    for folder in ('scripts','纯仿真代码','launch','config','worlds','urdf'):
        for f in (P/folder).rglob('*'):
            if f.suffix not in ('.py','.launch','.json','.yaml','.world','.xacro'):continue
            relative=f.relative_to(P);dest=sources/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes());manifest[str(relative)]=hashlib.sha256(f.read_bytes()).hexdigest()
    (out/'run_manifest.json').write_text(json.dumps(dict(method=a.method,static_tracking_diagnostic=a.static_tracking_diagnostic,seed=a.seed,duration=a.duration,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),files=manifest,scene_profile=make_case('eight'),scope=__doc__),indent=2))
    children=[];streams=[];truth=[];commands={i:[] for i in range(5)};histories={i:[] for i in range(5)};epochs=[];finished=[];failure=None;graph=None;lock=threading.RLock()
    def launch(cmd,label):
        f=(out/(label+'.log')).open('w');streams.append(f);child=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);children.append(child);return child
    begin=time.monotonic()
    try:
        launch(['roscore','-p',str(port)],'master');server=xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
        for _ in range(200):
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
        def leader(msg):
            if not epochs:epochs.append(msg.ros_timestamp-msg.trajectory_time)
        actor_names=[b['name'] for b in make_case('eight')['actors']]
        def models(msg):
            with lock:
                now=rospy.get_time()
                if truth and now-truth[-1]['ros_time']<.049:return
                names=['tb3_'+str(i) for i in range(5)]+actor_names
                if not epochs or not all(n in msg.name for n in names):return
                row=dict(ros_time=now)
                for i,name in enumerate(names):
                    pose=msg.pose[msg.name.index(name)];prefix='' if i<5 else 'a';k=i if i<5 else i-5
                    row[prefix+'x'+str(k)]=pose.position.x;row[prefix+'y'+str(k)]=pose.position.y
                truth.append(row)
        def command(msg,i):commands[i].append(dict(ros_time=rospy.get_time(),v=msg.linear.x,w=msg.angular.z))
        def history(msg):histories[msg.robot_id].append({k:getattr(msg,k) for k in msg.__slots__})
        subscribers=[rospy.Subscriber('/leader/history',LeaderHistoryData,leader,queue_size=100),rospy.Subscriber('/gazebo/model_states',ModelStates,models,queue_size=1),rospy.Subscriber('/system/shutdown',Bool,lambda m:finished.append(True) if m.data else None)]
        for i in range(5):
            subscribers.append(rospy.Subscriber('/tb3_'+str(i)+'/cmd_vel',Twist,command,callback_args=i,queue_size=100))
            if a.method=='baseline':subscribers.append(rospy.Subscriber('/tb3_'+str(i)+'/history',RobotHistoryData,history,queue_size=100))
        entry='eight_static_tracking_diagnostic.launch' if a.static_tracking_diagnostic else 'eight_dynamic_development.launch'
        process=launch(['roslaunch','tb3_distributed_control',entry,'method:='+a.method,'total_time:='+str(a.duration),'output_dir:='+str(out),'gazebo_seed:='+str(a.seed),'gui:=false','open_rviz:=false'],'launch')
        last=0.
        while time.monotonic()-begin<a.wall_timeout:
            if process.poll() is not None:raise RuntimeError('Launch exited before completion')
            if not epochs and time.monotonic()-begin>120:
                raise TimeoutError('Leader did not start within the 120s startup limit')
            log_tail=(out/'launch.log').read_text(errors='replace')[-65536:]
            if re.search(r'process has died.*exit code [1-9]',log_tail):
                raise RuntimeError('A launched node exited with an error; see retained launch.log')
            if epochs and graph is None:
                _,_,state=server.getSystemState('/eight_eval');subs=dict(state[1]);graph=dict(scan_subscribers={n:subs.get('/'+n+'/scan',[]) for n in ['tb3_'+str(i) for i in range(5)]},model_states_subscribers=subs.get('/gazebo/model_states',[]))
                (out/'actual_params.json').write_text(json.dumps(rospy.get_param('/cbf'),indent=2))
            if time.monotonic()-last>=15:
                print(json.dumps(dict(method=a.method,elapsed_wall=round(time.monotonic()-begin),trajectory_time=round(rospy.get_time()-epochs[0],2) if epochs else None,truth_samples=len(truth))),flush=True);last=time.monotonic()
            if finished:
                if a.method=='baseline' and not all(len(histories[i])>=a.duration*2 for i in range(5)):
                    raise RuntimeError('Baseline timer/history incomplete; cannot count as a completed comparison')
                if a.method=='ours':
                    end=time.monotonic()+40
                    while not (out/'RESULTS_SAVED').exists() and time.monotonic()<end:time.sleep(.2)
                    if not (out/'RESULTS_SAVED').exists():raise RuntimeError('CBF result export incomplete')
                time.sleep(.5);break
            time.sleep(.1)
        else:raise TimeoutError('Development run wall timeout')
        if not truth or not epochs or truth[-1]['ros_time']-epochs[0]<a.duration-.5:
            raise RuntimeError('Missing full-duration simulated-time truth coverage')
    except Exception as exc:failure=repr(exc);print('FAILURE',failure,flush=True)
    finally:
        for child in reversed(children):stop(child)
        for stream in streams:stream.close()
        summarize(out,truth,epochs[0] if epochs else None,commands,histories,a.duration,bool(finished) and failure is None,failure,graph)
    if failure:raise RuntimeError(failure)


if __name__=='__main__':main()
