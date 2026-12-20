#!/usr/bin/env python3
"""Eight-scene startup/actor adapter; no ground truth enters control."""
import argparse,csv,json,sys,threading,time
from pathlib import Path
import numpy as np
import rospy
from geometry_msgs.msg import Twist,Pose
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SpawnModel
from std_msgs.msg import Bool
from tb3_distributed_control.msg import LeaderHistoryData
from cbf_baseline_scene import make_case,actor_motion
from cbf_scene_preview import actor_sdf,layout_sdf
from cbf_spawn_checked import factory_lock


class Actors:
    def __init__(self):
        self.lock=threading.RLock();self.epoch=None;self.closed=False;self.case=make_case('eight',rospy.get_param('/eight_scene/profile','legacy'))
        rospy.set_param('/eight_scene/ready',False)
        root=rospy.get_param('/cbf/output_dir','')
        self.path=Path(root) if root else Path(__file__).resolve().parents[1]/'data_collect'/('eight_scene_'+str(time.time_ns()))
        self.path.mkdir(parents=True,exist_ok=True)
        (self.path/'eight_scene.json').write_text(json.dumps(self.case,indent=2))
        self.file=(self.path/'eight_actor_prescription.csv').open('x',newline='');self.writer=csv.writer(self.file)
        self.writer.writerow(['ros_time','time','name','x','y','vx','vy','radius'])
        self.pub=rospy.Publisher('/gazebo/set_model_state',ModelState,queue_size=10)
        rospy.wait_for_service('/gazebo/spawn_sdf_model',timeout=120);spawn=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel)
        colors=['1 .45 .05 1','.15 .7 .2 1','.85 .1 .25 1']
        with factory_lock(shutdown=rospy.is_shutdown):
            pose=Pose();pose.orientation.w=1.
            result=spawn('scene_layout',layout_sdf(self.case),'',pose,'world')
            if not result.success:raise RuntimeError(result.status_message)
            for a,color in zip(self.case['actors'],colors):
                p,_=actor_motion(a,np.array([0.]));pose=Pose();pose.orientation.w=1.;pose.position.x=p[0,0];pose.position.y=p[0,1];pose.position.z=.4
                result=spawn(a['name'],actor_sdf(a['name'],a['radius'],color),'',pose,'world')
                if not result.success:raise RuntimeError(result.status_message)
        self.sub=rospy.Subscriber('/leader/history',LeaderHistoryData,self.leader,queue_size=10)
        self.shutdown=rospy.Subscriber('/system/shutdown',Bool,lambda m:self.close() if m.data else None)
        self.timer=rospy.Timer(rospy.Duration(.02),self.tick);rospy.on_shutdown(self.close)
        rospy.set_param('/eight_scene/ready',True)
    def leader(self,msg):
        with self.lock:
            if self.epoch is None:
                self.epoch=msg.ros_timestamp-msg.trajectory_time;rospy.set_param('/eight_scene/epoch',self.epoch)
    def tick(self,_):
        with self.lock:
            if self.closed:return
            now=rospy.get_time();t=max(0.,now-self.epoch) if self.epoch is not None else 0.
            for a in self.case['actors']:
                p,v=actor_motion(a,np.array([t]));m=ModelState();m.model_name=a['name'];m.reference_frame='world'
                m.pose.position.x=p[0,0];m.pose.position.y=p[0,1];m.pose.position.z=.4;m.pose.orientation.w=1.
                if self.epoch is not None:m.twist.linear.x=v[0,0];m.twist.linear.y=v[0,1]
                self.pub.publish(m);self.writer.writerow([now,t,a['name'],*p[0],m.twist.linear.x,m.twist.linear.y,a['radius']])
            self.file.flush()
    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True;self.file.flush();self.file.close()


def leader_node():
    from leader_node import LeaderNode
    class ReadyEightLeader(LeaderNode):
        def publish_leader_state(self,event):
            names=['tb3_'+str(i) for i in range(5)]
            ready=rospy.get_param('/eight_scene/ready',False) and all(rospy.get_param('/cbf/ready/'+n,False) for n in names)
            if rospy.get_param('/eight_scene/method') in ('ours','teacher_static'):
                key='/cbf/results/'+rospy.get_param('/cbf/run_id')+'/directory';ready=ready and rospy.has_param(key)
            if self.start_time is None and not ready:return
            super().publish_leader_state(event)
    return ReadyEightLeader()


def baseline_node():
    import tb3_controller_node as baseline_module
    # The original executable binds this module global in its __main__ block;
    # several original diagnostic strings refer to it.
    baseline_module.robot_id=int(rospy.get_param('~robot_id'))
    from tb3_controller_node import TurtleBot3Controller
    class BaselineAdapter(TurtleBot3Controller):
        def __init__(self,i):
            self.adapter_initialized=False;self.adapter_odom=False;self.adapter_scan=False;self.adapter_ready=False
            super().__init__(i)
            # Existing bb is only a fixed formation-radius parameter, not a new control law.
            self.bb=float(rospy.get_param('/cbf/formation_radius'))/.5
            self.adapter_initialized=True
        def odom_callback(self,msg):
            super().odom_callback(msg);self.adapter_odom=True
        def laser_callback(self,msg):
            super().laser_callback(msg);self.adapter_scan=True
        def control_loop(self,event):
            if not self.adapter_initialized:return
            if not self.adapter_ready and self.adapter_odom and self.adapter_scan:
                rospy.set_param('/cbf/ready/tb3_'+str(self.robot_id),True);self.adapter_ready=True
            if not rospy.has_param('/eight_scene/epoch'):
                self.cmd_vel_pub.publish(Twist());self.publish_own_observer_state();return
            super().control_loop(event)
    return BaselineAdapter(int(rospy.get_param('~robot_id')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['actors','leader','baseline'],required=True)
    args=parser.parse_args(rospy.myargv()[1:])
    if args.role=='leader':node=leader_node()
    else:
        rospy.init_node('eight_'+args.role)
        node=Actors() if args.role=='actors' else baseline_node()
    rospy.spin()
