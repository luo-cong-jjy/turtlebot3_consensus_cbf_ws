"""Exact legacy leader branches plus bounded periodic obstacle motion.

No ROS leader/controller is created. Source functions and original launch
parameters define the reference; there is no fitting, translation or slowing.
"""
import ast,copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]
SOURCE=PACKAGE/'config/baseline_scene_sources/leader_node_original.py.txt'
PROFILES={
    'eight':('multi_turtlebot3_consensus_gazebo.launch','eight_slow_slow'),
    'line':('multi_turtlebot3_consensus_gazebo_real_experiment_line.launch','real_experiment_trajectory_line'),
    's':('multi_turtlebot3_consensus_gazebo_real_experiment.launch','real_experiment_trajectory'),
    's_arc':('multi_turtlebot3_consensus_gazebo_real_experiment.launch','real_circle_s_trajectory')}


def source_branch():
    tree=ast.parse(SOURCE.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LeaderNode')
    f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='publish_leader_state')
    branch=next(n for n in f.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Attribute) and n.test.left.attr=='trajectory_type')
    return compile(ast.Module(body=[copy.deepcopy(branch)],type_ignores=[]),str(SOURCE),'exec')


CODE=source_branch()


def parameters(kind):
    filename,typ=PROFILES[kind];tree=ET.parse(PACKAGE/'launch'/filename)
    values={p.get('name'):p.get('value') for p in tree.findall('.//param')}
    args={a.get('name'):a.get('default') for a in tree.getroot().findall('arg')}
    return dict(type=typ,x0=float(values['~leader_init_x']),y0=float(values['~leader_init_y']),duration=float(args['total_time']) if kind!='s_arc' else 2*np.pi*.75/.15,
        source_launch=filename,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),lookahead=.1)


def baseline_reference(kind,t):
    cfg=parameters(kind);points=[];velocities=[]
    for value in np.asarray(t).reshape(-1):
        obj=SimpleNamespace(trajectory_type=cfg['type'],leader_x0=cfg['x0'],leader_y0=cfg['y0'],line_velocity=.15)
        scope=dict(self=obj,t_calc=float(value)+cfg['lookahead'],np=np,rospy=SimpleNamespace(logwarn=lambda _:None))
        exec(CODE,scope)
        points.append([obj.x0_next,obj.y0_next]);velocities.append([obj.u0x_next,obj.u0y_next])
    shape=np.asarray(t).shape+(2,)
    return np.asarray(points).reshape(shape),np.asarray(velocities).reshape(shape)


def loop_motion(a,t):
    """Sinusoidal round trips: bounded endpoints, continuous reversals, no teleport."""
    omega=2*np.pi/a['period'];phase=omega*(np.asarray(t)-a['event'])
    displacement=a['amplitude']*np.sin(phase);speed=a['amplitude']*omega*np.cos(phase)
    direction=np.asarray(a['direction'])
    return np.asarray(a['center'])+displacement[...,None]*direction,speed[...,None]*direction


def one_shot_motion(a,t):
    """A single C2 start/cruise/stop pass; fixed poses before/after the episode."""
    t=np.asarray(t,dtype=float)
    if not np.isfinite(t).all():raise ValueError('Nonfinite actor time')
    v=float(a['speed']);r=float(a['ramp_seconds']);length=float(a['travel_distance'])
    cruise=length/v-r
    if v<=0 or r<=0 or cruise<0:raise ValueError('Invalid one-shot motion profile')
    age=t-a['start_time'];up=np.clip(age,0.,r);flat=np.clip(age-r,0.,cruise);down=np.clip(age-r-cruise,0.,r)
    distance=.5*v*(up-r/np.pi*np.sin(np.pi*up/r))+v*flat+.5*v*(down+r/np.pi*np.sin(np.pi*down/r))
    speed=np.where((age>=0)&(age<r),.5*v*(1-np.cos(np.pi*up/r)),
        np.where((age>=r)&(age<r+cruise),v,
            np.where((age>=r+cruise)&(age<2*r+cruise),.5*v*(1+np.cos(np.pi*down/r)),0.)))
    position=np.asarray(a['initial'])+distance[...,None]*np.asarray(a['direction'])
    position=np.where((t>=a['end_time'])[...,None],np.asarray(a['final']),position)
    return position,speed[...,None]*np.asarray(a['direction'])


def actor_motion(a,t):
    if a.get('motion')=='single_pass':return one_shot_motion(a,t)
    return loop_motion(a,t)


def make_one_shot_eight_case():
    path=PACKAGE/'config/cbf_eight_scene_one_shot.json';profile=json.loads(path.read_text())
    cfg=parameters('eight');actors=[];ramp=float(profile['ramp_seconds']);R=profile['nominal_formation_radius']
    for i,spec in enumerate(profile['actors']):
        event=float(spec['event']);start_time=float(spec['trigger_time']);speed=float(spec['speed'])
        # baseline_reference carries +dt. Remove it to anchor at physical
        # logical event time, as used by the independent world evaluator.
        p,_=baseline_reference('eight',np.array([event-cfg['lookahead']]))
        slot=spec['target_slot'];cross=p[0]+R*np.array([np.cos(2*np.pi*slot/5),np.sin(2*np.pi*slot/5)])
        final=np.asarray(spec['parking'],float);direction=final-cross;after=float(np.linalg.norm(direction));direction/=after
        lead=event-start_time
        if lead<ramp or after<=speed*ramp/2:raise ValueError('Encounter must be in the cruise interval')
        initial=cross-speed*(lead-ramp/2)*direction;length=float(np.linalg.norm(final-initial))
        end_time=start_time+length/speed+ramp
        if not 0<=start_time<event<end_time<cfg['duration']:raise ValueError('One-shot episode outside mission')
        actors.append(dict(name='baseline_eight_actor_'+str(i),center=cross.tolist(),initial=initial.tolist(),final=final.tolist(),
            direction=direction.tolist(),event=event,target_slot=slot,radius=spec['radius'],speed=speed,motion='single_pass',
            start_time=start_time,end_time=end_time,ramp_seconds=ramp,travel_distance=length,
            nominal_formation_radius=R,role=spec['role']))
    return dict(kind='eight',duration=cfg['duration'],reference_mode='exact_baseline',baseline=cfg,actors=actors,
        arena_name='simulation',reference_mode_marker='baseline_trajectory_unmodified',loop_playback=False,
        scene_profile='one_shot',environment_profile=profile['version'],traversal=profile['traversal'],
        environment_profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        qualification='Environment-only one-way episodes; nominal timings/parking checked, no closed-loop success claim')



def world_name(kind):
    return 'consensus_obstacle_1.world' if kind=='eight' else 'consensus_empty.world' if kind=='s_arc' else 'consensus_obstacle_real_experiment_line.world' if kind=='line' else 'consensus_obstacle_real_experiment.world'


def static_clearance(kind,center,direction,amplitude,radius=.12):
    world=ET.parse(PACKAGE/'worlds'/world_name(kind)).getroot().find('world');points=center+np.linspace(-amplitude,amplitude,501)[:,None]*direction;minimum=float('inf')
    for m in world.findall('model'):
        if m.get('name')!='obstacles':continue
        for link in m.findall('link'):
            pose=np.array([float(v) for v in link.findtext('pose','0 0 0 0 0 0').split()]);delta=points-pose[:2];yaw=pose[5];c,s=np.cos(yaw),np.sin(yaw);local=delta@np.array([[c,-s],[s,c]])
            for collision in link.findall('collision'):
                static_radius=collision.findtext('geometry/cylinder/radius');size=collision.findtext('geometry/box/size')
                if static_radius is not None:d=np.linalg.norm(local,axis=1)-float(static_radius)-radius
                elif size is not None:d=np.linalg.norm(np.maximum(abs(local)-np.array([float(v) for v in size.split()[:2]])/2,0),axis=1)-radius
                else:continue
                minimum=min(minimum,float(d.min()))
    return minimum

def make_case(kind,scene_profile='legacy'):
    if scene_profile=='one_shot':
        if kind!='eight':raise ValueError('One-shot scene currently defined for the eight route only')
        return make_one_shot_eight_case()
    if scene_profile!='legacy':raise ValueError('Unknown baseline scene profile')
    cfg=parameters(kind);duration=cfg['duration']
    profile_path=PACKAGE/'config/cbf_eight_scene_v2.json'
    profile=json.loads(profile_path.read_text()) if kind=='eight' else None
    # Event anchors cover separate legacy route sections; no controller result
    # is used to choose a phase. Each actor crosses a nominal robot route at
    # its anchor and then continues periodic round trips indefinitely.
    anchors=[a['event'] for a in profile['actors']] if profile else {'line':[8.,19.,27.],'s':[13.,32.,51.],'s_arc':[8.,22.]}[kind]
    slots=[a['target_slot'] for a in profile['actors']] if profile else {'line':[0,2,1],'s':[0,2,4],'s_arc':[0,2]}[kind]
    formation_radius=profile['nominal_formation_radius'] if profile else .5
    actors=[];lo=np.array([-4.085,-4.015]) if kind in ('eight','s_arc') else np.array([-1.325,-.575]);hi=np.array([4.115,4.185]) if kind in ('eight','s_arc') else np.array([4.225,4.375])
    for i,(event,slot) in enumerate(zip(anchors,slots)):
        p,v=baseline_reference(kind,np.array([event]));direction=np.array([-v[0,1],v[0,0]]);direction/=np.linalg.norm(direction)
        spec=profile['actors'][i] if profile else None
        radius=spec['radius'] if spec else .12
        offset=formation_radius*np.array([np.cos(2*np.pi*slot/5),np.sin(2*np.pi*slot/5)])
        center=p[0]+offset
        # Only the obstacle sweep may be shortened to stay in the original
        # fence; the legacy reference remains byte-for-byte source-defined.
        wall_margin=radius+.08
        room=min((hi[j]-wall_margin-center[j])/abs(direction[j]) if direction[j]>0 else (center[j]-lo[j]-wall_margin)/abs(direction[j]) for j in range(2) if abs(direction[j])>1e-9)
        room=min(room,min((center[j]-lo[j]-wall_margin)/abs(direction[j]) if direction[j]>0 else (hi[j]-wall_margin-center[j])/abs(direction[j]) for j in range(2) if abs(direction[j])>1e-9))
        amplitude=spec['amplitude'] if spec else min(.65,float(room))
        if spec:
            if amplitude>room or static_clearance(kind,center,direction,amplitude,radius)<profile['minimum_static_surface_gap']:
                raise ValueError('Frozen eight-scene profile does not clear original walls/statics')
        else:
            while amplitude>.10 and static_clearance(kind,center,direction,amplitude,radius)<.025:amplitude-=.05
        if amplitude<=.10 or room<.10:raise ValueError('No physical obstacle sweep fits original world')
        peak=spec['peak_speed'] if spec else (.05,.10,.15)[i];period=2*np.pi*amplitude/peak
        actors.append(dict(name='baseline_'+kind+'_actor_'+str(i),center=center.tolist(),initial=(center-amplitude*direction).tolist(),final=(center+amplitude*direction).tolist(),
            direction=direction.tolist(),amplitude=amplitude,period=period,event=event,target_slot=slot,radius=radius,speed=peak,motion='periodic_round_trip',
            nominal_formation_radius=formation_radius,role=spec['role'] if spec else 'nominal crossing'))
    return dict(kind=kind,duration=duration,reference_mode='exact_baseline',baseline=cfg,actors=actors,arena_name='simulation' if kind in ('eight','s_arc') else 'real',
        reference_mode_marker='baseline_trajectory_unmodified',loop_playback=True,
        environment_profile=profile['version'] if profile else 'original_baseline_loops',
        environment_profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest() if profile else None,
        qualification='Environment-only preview; nominal crossings checked, no formation/avoidance qualification')
