#!/usr/bin/env python3
"""Evaluation-only model-pose recorder. Publishes no control or obstacle input."""
import csv
import json
from pathlib import Path
import sys
import threading
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rospy
from gazebo_msgs.msg import ModelStates
from std_msgs.msg import Bool
from tb3_distributed_control.msg import LeaderHistoryData
from evaluate_cbf_active_motion import evaluate_run
from evaluate_cbf_team_motion import evaluate_team_run
from evaluate_cbf_five_motion import evaluate_five_run
from evaluate_cbf_multi_actor_motion import evaluate_run as evaluate_multi_run
from evaluate_cbf_five_multi_actor import evaluate_run as evaluate_five_multi_run


class Monitor:
    def __init__(self):
        self.lock=threading.RLock();self.origin=None;self.closed=False;self.last=-1.;self.worker=None
        self.names=rospy.get_param('/cbf/robot_names')
        if len(self.names)!=1 and not (len(self.names)==2 and rospy.get_param('/cbf/two_robot_experiment',False)
                or len(self.names)==5 and rospy.get_param('/cbf/five_robot_experiment',False)):
            raise ValueError('Active monitor requires single or explicit two/five-robot experiment')
        scenario=rospy.get_param('/cbf/dynamic_scenario');specs=rospy.get_param('/cbf/scenarios/'+scenario)
        self.multi_actor=bool(rospy.get_param('/cbf/active_protocol/multi_actor',False))
        self.five_multi_actor=bool(rospy.get_param('/cbf/active_protocol/five_multi_actor',False))
        if len(specs)!=1 and not (self.multi_actor and len(specs)==2 and (len(self.names)==1 or len(self.names)==5 and self.five_multi_actor)):
            raise ValueError('Active monitor requires one actor or explicit single/five-robot two-actor protocol')
        self.actor=specs[0]['name'];self.actors=[s['name'] for s in specs]
        if len(set(self.actors))!=len(self.actors):raise ValueError('Duplicate actor identities')
        while not rospy.is_shutdown():
            run_id=rospy.get_param('/cbf/run_id','');key='/cbf/results/'+run_id+'/directory'
            if run_id and rospy.has_param(key):break
            rospy.sleep(.05)
        self.path=Path(rospy.get_param(key));self.stream=(self.path/'active_truth.csv').open('x',newline='')
        fields=['ros_time','time']+[n+'_'+axis for n in self.names+self.actors for axis in ('x','y')]
        self.writer=csv.DictWriter(self.stream,fieldnames=fields);self.writer.writeheader()
        self.subs=[rospy.Subscriber('/leader/history',LeaderHistoryData,self.leader,queue_size=1),
            rospy.Subscriber('/gazebo/model_states',ModelStates,self.models,queue_size=1),
            rospy.Subscriber('/system/shutdown',Bool,lambda m:self.close() if m.data else None,queue_size=1)]
        rospy.on_shutdown(self.close)

    def leader(self,msg):
        with self.lock:
            if self.origin is None:self.origin=msg.ros_timestamp-msg.trajectory_time

    def models(self,msg):
        with self.lock:
            if self.closed or self.origin is None:return
            now=rospy.get_time()
            if now-self.last<.045 or not all(n in msg.name for n in self.names+self.actors):return
            row=dict(ros_time=now,time=now-self.origin)
            for name in self.names+self.actors:
                pose=msg.pose[msg.name.index(name)].position;row[name+'_x']=pose.x;row[name+'_y']=pose.y
            self.writer.writerow(row);self.stream.flush();self.last=now

    def report(self):
        deadline=time.monotonic()+30.
        while time.monotonic()<deadline and not rospy.is_shutdown() and not (self.path/'RESULTS_SAVED').exists():time.sleep(.05)
        try:result=(evaluate_five_multi_run(self.path) if self.five_multi_actor else evaluate_multi_run(self.path) if self.multi_actor else evaluate_run(self.path) if len(self.names)==1 else evaluate_team_run(self.path) if len(self.names)==2 else evaluate_five_run(self.path))
        except Exception as exc:result=dict(passed=False,failed_checks=['evaluation_error'],error=str(exc))
        with (self.path/'active_motion_report.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
        rospy.loginfo('Active avoidance evaluation: passed=%s, failed=%s',result['passed'],result.get('failed_checks'))

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True;self.stream.flush();self.stream.close()
            self.worker=threading.Thread(target=self.report);self.worker.start()


if __name__=='__main__':
    rospy.init_node('cbf_active_monitor');monitor=Monitor();rospy.spin()
