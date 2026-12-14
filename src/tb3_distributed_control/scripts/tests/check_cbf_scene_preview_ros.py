#!/usr/bin/env python3
"""Isolated headless scene playback check; no robot/control experiment."""
import argparse,json,os,subprocess,time,sys
from pathlib import Path
import xmlrpc.client
import numpy as np
from run_cbf_single_comparison import REPO
from run_cbf_gazebo import free_port,stop
from design_cbf_scenario_suite import MANIFEST,actor_motion
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbf_scene_arena import prepare_case,ARENAS
from cbf_baseline_scene import make_case
from cbf_scene_preview import actor_motion


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--reference-mode',default='design',choices=['design','baseline']);p.add_argument('--arena',default='simulation',choices=['simulation','real','none']);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    if a.reference_mode=='baseline':case=make_case(a.scene);a.arena=case['arena_name']
    else:case=prepare_case(next(c for c in json.loads(MANIFEST.read_text())['primary_cases'] if c['kind']==a.scene),a.arena)
    initial=case['actors'][0]['event']-1.5
    env=os.environ.copy();env.pop('ROS_HOSTNAME',None);env.update(ROS_MASTER_URI='http://127.0.0.1:'+str(free_port()),ROS_IP='127.0.0.1',GAZEBO_MASTER_URI='http://127.0.0.1:'+str(free_port()),ROS_HOME=str(a.output/'ros_home'),ROS_LOG_DIR=str(a.output/'roslog'))
    os.environ.update(env);processes=[];streams=[];result=dict(scene=a.scene,passed=False,controller_experiment=False)
    try:
        for cmd,label in [(['roscore'],'master'),(['roslaunch','tb3_distributed_control','gazebo_scene_preview.launch','scene:='+a.scene,'arena:='+a.arena,'reference_mode:='+a.reference_mode,'autoplay:=false','gui:=false','start_time:='+str(initial),'output_dir:='+str(a.output/'playback')],'launch')]:
            f=(a.output/(label+'.log')).open('w');streams.append(f);processes.append(subprocess.Popen(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True))
            if label=='master':time.sleep(2)
        import rospy,rosnode
        from gazebo_msgs.srv import GetWorldProperties,GetModelState
        from std_srvs.srv import Trigger
        rospy.init_node('scene_only_validation',anonymous=True,disable_signals=True)
        end=time.monotonic()+90
        while time.monotonic()<end and not rospy.get_param('/scene_preview/ready',False):time.sleep(.1)
        assert rospy.get_param('/scene_preview/ready',False),'Scene not ready'
        nodes=rosnode.get_node_names();assert not any('controller' in n or 'leader' in n for n in nodes),nodes
        world=rospy.ServiceProxy('/gazebo/get_world_properties',GetWorldProperties)();assert not any('tb3' in n or 'jackal' in n for n in world.model_names)
        if a.arena!='none':assert ARENAS[a.arena]['wall_model'] in world.model_names
        if a.reference_mode=='baseline':
            assert 'obstacles' in world.model_names,'Original static obstacle model missing'
            from gazebo_msgs.srv import GetModelProperties
            props=rospy.ServiceProxy('/gazebo/get_model_properties',GetModelProperties)('obstacles')
            assert props.success
            if a.scene=='eight':assert len(props.body_names)==4,props.body_names
        get=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState)
        def error():
            stamp=rospy.get_param('/scene_preview/scene_time');values=[]
            for actor in case['actors']:
                observed=get(actor['name'],'world');assert observed.success;expected,_=actor_motion(actor,np.array([stamp]));values.append(float(np.linalg.norm(np.array([observed.pose.position.x,observed.pose.position.y])-expected[0])))
                if a.arena!='none':
                    xy=np.array([observed.pose.position.x,observed.pose.position.y]);radius=actor['radius'];assert np.all(xy-radius>=np.array(ARENAS[a.arena]['inner_min'])) and np.all(xy+radius<=np.array(ARENAS[a.arena]['inner_max']))
            return max(values)
        time.sleep(.2);before=rospy.get_param('/scene_preview/scene_time');assert abs(before-initial)<1e-8;assert error()<.025
        assert rospy.ServiceProxy('/scene_preview/start',Trigger)().success
        end=time.monotonic()+10
        while rospy.get_param('/scene_preview/scene_time')<initial+2 and time.monotonic()<end:time.sleep(.05)
        assert rospy.get_param('/scene_preview/scene_time')>=initial+2
        running_error=error();assert running_error<.025,running_error
        assert rospy.ServiceProxy('/scene_preview/pause',Trigger)().success;time.sleep(.15);paused=rospy.get_param('/scene_preview/scene_time');time.sleep(.25);assert rospy.get_param('/scene_preview/scene_time')==paused
        assert rospy.ServiceProxy('/scene_preview/reset',Trigger)().success;time.sleep(.15);assert abs(rospy.get_param('/scene_preview/scene_time')-initial)<1e-8;assert error()<.025
        late=[]
        for actor in case['actors'][1:]:
            stamp=actor['event']-.5;rospy.set_param('/scene_preview/start_time',stamp)
            assert rospy.ServiceProxy('/scene_preview/reset',Trigger)().success;time.sleep(.1);assert error()<.025
            assert rospy.ServiceProxy('/scene_preview/start',Trigger)().success;end=time.monotonic()+10
            while rospy.get_param('/scene_preview/scene_time')<stamp+1 and time.monotonic()<end:time.sleep(.05)
            assert rospy.get_param('/scene_preview/scene_time')>=stamp+1
            measured=error();assert measured<.025;late.append(dict(actor=actor['name'],scene_time=stamp,pose_error=measured))
            rospy.ServiceProxy('/scene_preview/pause',Trigger)()
        reverse=[]
        if a.reference_mode=='baseline':
            for actor in case['actors']:
                stamp=actor['event']+actor['period']/2-.25;rospy.set_param('/scene_preview/start_time',stamp)
                assert rospy.ServiceProxy('/scene_preview/reset',Trigger)().success
                time.sleep(.1);assert abs(rospy.get_param('/scene_preview/scene_time')-stamp)<1e-8
                rospy.ServiceProxy('/scene_preview/start',Trigger)();end=time.monotonic()+10
                while rospy.get_param('/scene_preview/scene_time')<stamp+.5 and time.monotonic()<end:time.sleep(.05)
                measured=get(actor['name'],'world');projection=measured.twist.linear.x*actor['direction'][0]+measured.twist.linear.y*actor['direction'][1]
                assert projection<-.6*actor['speed'],projection;assert error()<.025
                reverse.append(dict(actor=actor['name'],time=stamp,reverse_speed=projection));rospy.ServiceProxy('/scene_preview/pause',Trigger)()
        result.update(passed=True,reference_mode=a.reference_mode,reverse_checks=reverse,arena=a.arena,transform=case.get('preview_transform'),model_names=world.model_names,node_names=nodes,actor_count=len(case['actors']),start_time=initial,maximum_running_pose_error=running_error,pause_reset_passed=True,no_robots_or_controllers=True,late_actor_checks=late)
    except Exception as exc:result['error']=repr(exc);raise
    finally:
        for child in reversed(processes):stop(child)
        for f in streams:f.close()
        (a.output/'validation.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
