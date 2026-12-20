#!/usr/bin/env python3
"""Standalone Gazebo environment playback, deliberately independent of control.

Uses the audited design reference/motion functions as a single source of truth.
This development entry runs in the research source workspace (docs required).
"""
import csv
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import threading
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'tests'))
from design_cbf_scenario_suite import reference,actor_motion as design_actor_motion,audit_case
from cbf_baseline_scene import make_case,actor_motion as baseline_actor_motion
from cbf_scene_arena import prepare_case,preview_reference


def actor_motion(actor,t):
    return baseline_actor_motion(actor,t) if actor.get('motion') in ('periodic_round_trip','single_pass') else design_actor_motion(actor,t)


def visual(name,xy,size,color,yaw=0.,z=.012):
    return f'<visual name="{name}"><pose>{xy[0]} {xy[1]} {z} 0 0 {yaw}</pose><geometry><box><size>{size[0]} {size[1]} {size[2]}</size></box></geometry><material><ambient>{color}</ambient><diffuse>{color}</diffuse></material><cast_shadows>false</cast_shadows></visual>'


def layout_sdf(case):
    """Ground markings have visuals only; they cannot block a future robot."""
    t=np.linspace(0,case['duration'],181);p,_=preview_reference(case,t);parts=[]
    def line(points,prefix,color,width):
        for i,(a,b) in enumerate(zip(points[:-1],points[1:])):
            delta=b-a
            if np.linalg.norm(delta)<1e-8:continue
            parts.append(visual(prefix+str(i),(a+b)/2,[np.linalg.norm(delta),width,.012],color,np.arctan2(delta[1],delta[0])))
    line(p,'reference_','0.05 0.65 0.8 1',.028)
    colors=['1 .45 .05 1','.15 .7 .2 1','.85 .1 .25 1']
    for i,a in enumerate(case['actors']):
        line(np.array([a['initial'],a['final']]),'route_'+str(i),colors[i],.016)
        tip=np.array(a['final']);direction=np.array(a['direction']);normal=np.array([-direction[1],direction[0]])
        line(np.array([tip-.2*direction+.08*normal,tip,tip-.2*direction-.08*normal]),'arrow_'+str(i),colors[i],.022)
        for j,point in enumerate((a['initial'],a['final'])):
            parts.append(visual(f'endpoint_{i}_{j}',point,[.16,.16,.012],colors[i]))
    return '<sdf version="1.6"><model name="scene_layout"><static>true</static><link name="markings">'+''.join(parts)+'</link></model></sdf>'


def actor_sdf(name,radius,color):
    return f'''<sdf version="1.6"><model name="{name}"><static>false</static><link name="body"><kinematic>true</kinematic><gravity>false</gravity>
    <inertial><mass>10</mass><inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz></inertia></inertial>
    <collision name="body"><geometry><cylinder><radius>{radius}</radius><length>0.8</length></cylinder></geometry></collision>
    <visual name="body"><geometry><cylinder><radius>{radius}</radius><length>0.8</length></cylinder></geometry><material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
    </link></model></sdf>'''


class ScenePreview:
    def __init__(self):
        import rospy
        from gazebo_msgs.srv import SpawnModel
        from gazebo_msgs.msg import ModelState
        from geometry_msgs.msg import Pose
        from std_msgs.msg import String
        from std_srvs.srv import Trigger,TriggerResponse
        self.ros=rospy;self.ModelState=ModelState;self.Response=TriggerResponse;self.String=String
        self.lock=threading.RLock();self.playing=False;self.elapsed=0.;self.last=0.;self.closed=False;self.run=0
        manifest=Path(rospy.get_param('~manifest'));mode=rospy.get_param('~reference_mode','baseline');kind=rospy.get_param('~scene','line');arena=rospy.get_param('~arena','auto')
        if mode=='baseline':
            self.case=make_case(kind,rospy.get_param('~scene_profile','legacy'))
            if arena not in ('auto',self.case['arena_name']):raise ValueError('Baseline world is fixed by original launch; automatic fitting is disabled')
        elif mode=='design':
            self.case=next(c for c in json.loads(manifest.read_text())['primary_cases'] if c['kind']==kind)
            audit,*_=audit_case(self.case)
            if not audit['nominal_geometry_screen_passed']:raise ValueError('Unscreened scene')
            self.case=prepare_case(self.case,'simulation' if arena=='auto' else arena)
        else:raise ValueError('Unknown reference_mode')
        self.elapsed=float(rospy.get_param('~start_time',0.))
        if not np.isfinite(self.elapsed) or self.elapsed<0 or not self.case.get('loop_playback') and self.elapsed>self.case['duration']:raise ValueError('Invalid start_time')
        requested=rospy.get_param('~output_dir','')
        self.path=Path(requested) if requested else manifest.parents[2]/'scene_preview_output'/datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d-%H-%M-%S-%f')
        self.path.mkdir(parents=True,exist_ok=False)
        (self.path/'scene.json').write_text(json.dumps(dict(scene=self.case,start_time=self.elapsed,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),scope=__doc__,robots_spawned=0,controller_started=False),indent=2))
        self.file=(self.path/'prescribed_actor_motion.csv').open('x',newline='');self.writer=csv.writer(self.file);self.writer.writerow(['playback_run','ros_time','scene_time','playing','actor','x','y','vx','vy'])
        rospy.set_param('~output_directory',str(self.path));rospy.set_param('~ready',False)
        self.pub=rospy.Publisher('/gazebo/set_model_state',ModelState,queue_size=10)
        self.status=rospy.Publisher('~status',String,queue_size=1,latch=True)
        rospy.wait_for_service('/gazebo/spawn_sdf_model',timeout=90);spawn=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel)
        pose=Pose();pose.orientation.w=1
        result=spawn('scene_layout',layout_sdf(self.case),'scene_preview',pose,'world')
        if not result.success:raise RuntimeError(result.status_message)
        colors=['1 .45 .05 1','.15 .7 .2 1','.85 .1 .25 1']
        for i,a in enumerate(self.case['actors']):
            point,_=actor_motion(a,np.array([self.elapsed]));pose=Pose();pose.orientation.w=1;pose.position.x=float(point[0,0]);pose.position.y=float(point[0,1]);pose.position.z=.4
            result=spawn(a['name'],actor_sdf(a['name'],a['radius'],colors[i]),'scene_preview',pose,'world')
            if not result.success:raise RuntimeError(result.status_message)
        self.services=[rospy.Service('~start',Trigger,self.start),rospy.Service('~pause',Trigger,self.pause),rospy.Service('~reset',Trigger,self.reset)]
        self.last=rospy.get_time();self.timer=rospy.Timer(rospy.Duration(.02),self.tick);rospy.on_shutdown(self.close)
        rospy.set_param('~ready',True)
        self.publish_status('ready');rospy.loginfo('Scene %s ready: %d actors, %.2fs. No robot/controller. Start: rosservice call /scene_preview/start',self.case['kind'],len(self.case['actors']),self.case['duration'])
        if rospy.get_param('~autoplay',False):self.start(None)

    def publish_status(self,event):
        self.status.publish(self.String(data=json.dumps(dict(event=event,scene=self.case['kind'],scene_time=self.elapsed,playing=self.playing,duration=self.case['duration'],run=self.run))))

    def start(self,_):
        with self.lock:
            if self.elapsed>=self.case['duration'] and not self.case.get('loop_playback'):return self.Response(success=False,message='Finished; reset explicitly before replay')
            self.last=self.ros.get_time();self.playing=True;self.publish_status('playing')
        return self.Response(success=True,message='Scene clock running')

    def pause(self,_):
        with self.lock:self.playing=False;self.publish_status('paused')
        return self.Response(success=True,message='Scene clock paused; actors held')

    def reset(self,_):
        value=float(self.ros.get_param('~start_time',0.))
        if not np.isfinite(value) or value<0 or not self.case.get('loop_playback') and value>self.case['duration']:return self.Response(success=False,message='Invalid start_time')
        with self.lock:self.playing=False;self.elapsed=value;self.last=self.ros.get_time();self.run+=1;self.publish_status('reset')
        return self.Response(success=True,message='Explicit reset to initial poses; paused')

    def tick(self,_):
        with self.lock:
            if self.closed:return
            now=self.ros.get_time();delta=max(0.,now-self.last);self.last=now
            if self.playing:self.elapsed=self.elapsed+delta if self.case.get('loop_playback') else min(self.case['duration'],self.elapsed+delta)
            if self.elapsed>=self.case['duration'] and self.playing and not self.case.get('loop_playback'):self.playing=False;self.publish_status('finished')
            for a in self.case['actors']:
                p,v=actor_motion(a,np.array([self.elapsed]));m=self.ModelState();m.model_name=a['name'];m.reference_frame='world'
                m.pose.position.x=float(p[0,0]);m.pose.position.y=float(p[0,1]);m.pose.position.z=.4;m.pose.orientation.w=1
                if self.playing:m.twist.linear.x=float(v[0,0]);m.twist.linear.y=float(v[0,1])
                self.pub.publish(m);self.writer.writerow([self.run,now,self.elapsed,self.playing,a['name'],*p[0],m.twist.linear.x,m.twist.linear.y])
            self.file.flush();self.ros.set_param('~scene_time',self.elapsed)

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True;self.file.flush();self.file.close()
            (self.path/'PREVIEW_CLOSED').write_text('Environment preview only; no controller performance evaluated.\n')


if __name__=='__main__':
    import rospy
    rospy.init_node('scene_preview');preview=ScenePreview();rospy.spin()
