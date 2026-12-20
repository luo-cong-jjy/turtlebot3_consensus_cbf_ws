#!/usr/bin/env python3
"""Nominal timing/parking audit only. Does not launch ROS or qualify control."""
import argparse,json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path.insert(0,str(P/'scripts'))
from cbf_baseline_scene import make_case,baseline_reference,actor_motion,static_clearance


def inside_eight_lobes(points):
    """Geometric interior of the original closed figure eight, not its hull."""
    points=np.asarray(points,float);x=points[...,0]-.3;y=points[...,1]
    half_width=2*np.abs(y)*np.sqrt(np.maximum(0.,1-(y/2.5)**2))
    return (np.abs(y)<2.5)&(np.abs(x)<half_width)


def audit(case=None):
    case=case or make_case('eight','one_shot');profile=json.loads((P/'config/cbf_eight_scene_one_shot.json').read_text())
    dt=.02;t=np.arange(0.,180.+dt/2,dt);leader,_=baseline_reference('eight',t-.1)
    np.testing.assert_allclose(leader,np.c_[.3+2.5*np.sin(t/15),2.5*np.sin(t/30)],atol=1e-12)
    R=profile['nominal_formation_radius'];body=profile['nominal_body_proxy_radius']
    offsets=R*np.c_[np.cos(2*np.pi*np.arange(5)/5),np.sin(2*np.pi*np.arange(5)/5)]
    robots=leader[None]+offsets[:,None];leader_bound=float(np.hypot(2.5/15,2.5/30));time_reserve=leader_bound*dt/2
    # Also check the full closed geometric contour, including the small part
    # not reached in 180s. This does not change/extend the actual timed target.
    phase=np.linspace(0.,2*np.pi,20001);closed=np.c_[.3+2.5*np.sin(2*phase),2.5*np.sin(phase)]
    contour_reserve=float(np.hypot(5.,2.5)*np.pi/20000)
    actors=[];motions=[];sweeps=[]
    for a in case['actors']:
        initial=np.array(a['initial']);final=np.array(a['final']);direction=np.array(a['direction']);radius=a['radius']
        assert bool(inside_eight_lobes(initial)), 'Actor must start inside an original leader lobe'
        assert np.all(inside_eight_lobes(initial-offsets)), 'Start must be inside all five translated contours'
        inner_gap=float(np.linalg.norm(closed-initial,axis=1).min()-radius-contour_reserve)
        initial_all_paths=float(min(np.linalg.norm(closed+offset-initial,axis=1).min() for offset in offsets)-radius-body-contour_reserve)
        assert initial_all_paths>=profile['minimum_initial_all_paths_surface_gap'], 'Waiting endpoint intrudes into another route segment'
        assert inner_gap>=profile['minimum_initial_inner_surface_gap'], 'Initial actor disk protrudes from lobe'
        segment=np.linspace(initial,final,1001);crossings=[]
        for offset in offsets:
            within=inside_eight_lobes(segment-offset)
            assert within[0] and not within[-1], 'Each path must be crossed from inside to outside'
            count=int(np.count_nonzero(np.diff(within.astype(int))))
            assert count==1, 'Must leave each contour once without re-entering'
            crossings.append(count)
        closed_parking=float(min(np.linalg.norm(closed+offset-final,axis=1).min() for offset in offsets)-radius-body-contour_reserve)
        assert closed_parking>=profile['minimum_parking_surface_gap'], 'Parking blocks a closed nominal contour'
        moving,velocity=actor_motion(a,t);motions.append(moving);projection=(moving-initial)@direction
        assert np.diff(projection).min()>=-1e-12 and (velocity@direction).min()>=-1e-12
        assert np.linalg.norm(velocity,axis=1).max()<=a['speed']+1e-12
        wait=t<=a['start_time'];stopped=t>=a['end_time']
        np.testing.assert_allclose(moving[wait],np.tile(initial,(wait.sum(),1)),atol=1e-12)
        np.testing.assert_allclose(moving[stopped],np.tile(final,(stopped.sum(),1)),atol=1e-12)
        np.testing.assert_array_equal(velocity[wait],np.zeros((wait.sum(),2)))
        np.testing.assert_array_equal(velocity[stopped],np.zeros((stopped.sum(),2)))
        at,_=actor_motion(a,np.array([a['event']]));target,_=baseline_reference('eight',np.array([a['event']-.1]));target=target[0]+offsets[a['target_slot']]
        np.testing.assert_allclose(at[0],target,atol=1e-12)
        waiting=float((np.linalg.norm(robots[:,wait]-initial,axis=2)-radius-body).min())
        parking=float((np.linalg.norm(robots-final,axis=2)-radius-body).min())
        mid=(initial+final)/2;half=np.linalg.norm(final-initial)/2
        static=static_clearance('eight',mid,direction,half,radius);static_reserve=half/500
        wall=float(min((np.vstack((initial,final))-[-4.085,-4.015]).min(),([4.115,4.185]-np.vstack((initial,final))).min())-radius)
        assert waiting-time_reserve>=profile['minimum_waiting_surface_gap']
        assert parking-time_reserve>=profile['minimum_parking_surface_gap']
        assert static-static_reserve>=profile['minimum_static_surface_gap']
        assert wall>=profile['minimum_wall_surface_gap']
        gaps=np.linalg.norm(robots-moving[None],axis=2)-radius-body;episodes=[]
        for i in range(5):
            cuts=np.flatnonzero(np.diff(np.r_[False,gaps[i]<0,False]));episodes.extend(dict(robot=i,start=float(t[x]),last=float(t[y-1])) for x,y in zip(cuts[::2],cuts[1::2]))
        assert episodes
        sweeps.append(np.linspace(initial,final,501))
        actors.append(dict(name=a['name'],speed=a['speed'],radius=radius,start_time=a['start_time'],event=a['event'],end_time=a['end_time'],initial=a['initial'],final=a['final'],
            waiting_surface_gap=waiting,waiting_continuous_lower_bound=waiting-time_reserve,
            parking_surface_gap=parking,parking_continuous_lower_bound=parking-time_reserve,
            static_continuous_lower_bound=static-static_reserve,wall_surface_gap=wall,
            event_center_distance=float(np.linalg.norm(at[0]-target)),event_nominal_proxy_gap=-radius-body,
            starts_inside_all_five=True,parks_outside_all_five=True,contour_crossings=crossings,
            initial_all_paths_surface_lower_bound=initial_all_paths,initial_inner_surface_lower_bound=inner_gap,closed_contour_parking_lower_bound=closed_parking,
            nominal_overlap_episodes=episodes))
    pairs=[]
    for i in range(3):
        for j in range(i+1,3):
            gap=float(np.linalg.norm(motions[i]-motions[j],axis=1).min()-case['actors'][i]['radius']-case['actors'][j]['radius'])
            reserve=(case['actors'][i]['speed']+case['actors'][j]['speed'])*dt/2
            assert gap-reserve>.08
            pairs.append(dict(actors=[i,j],time_synchronized_surface_lower_bound=gap-reserve))
    return dict(passed=True,environment_profile=case['environment_profile'],duration=180.,formation_radius=R,
        body_proxy_radius=body,original_four_statics_and_fence=True,actors=actors,actor_pairs=pairs,
        time_grid=dt,nominal_time_discretization_reserve=time_reserve,loop_playback=False,traversal='inside_to_outside',
        robot_experiments=0,limits='Nominal timing and sampled geometry with Lipschitz reserves only; no actual arrival, sensor-estimate, physical contact or closed-loop safety guarantee.')


def plot(path,case,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analyze_cbf_eight_development import static_plot
    t=np.linspace(0,180,1801);p,_=baseline_reference('eight',t-.1);fig,axes=plt.subplots(1,2,figsize=(13,6),constrained_layout=True)
    ax=axes[0];static_plot(ax);ax.plot(p[:,0],p[:,1],'k--',lw=1.2,label='Original leader')
    for i in range(5):
        offset=.4*np.array([np.cos(i*2*np.pi/5),np.sin(i*2*np.pi/5)]);ax.plot(p[:,0]+offset[0],p[:,1]+offset[1],c='.7',lw=.6)
    colors=['#ed7d31','#329b50','#d64550']
    for i,(a,c) in enumerate(zip(case['actors'],colors)):
        initial=np.array(a['initial']);final=np.array(a['final']);center=np.array(a['center'])
        ax.plot([initial[0],final[0]],[initial[1],final[1]],c=c,lw=1.6)
        ax.scatter(*initial,c=c,marker='s',s=30);ax.scatter(*final,c=c,marker='x',s=50);ax.scatter(*center,c=c,s=30)
        ax.annotate('',xy=final,xytext=(center+final)/2,arrowprops=dict(arrowstyle='->',color=c))
        ax.text(*center,'O'+str(i+1),fontsize=9,color=c)
        moving,v=actor_motion(a,t);axes[1].plot(t,np.linalg.norm(v,axis=1),c=c,lw=1.4,label='O'+str(i+1))
        axes[1].axvline(a['event'],c=c,ls=':',lw=.8)
    ax.set(xlim=(-4.3,4.3),ylim=(-4.3,4.4),xlabel='x (m)',ylabel='y (m)',title='One-way episodes: square=start, x=parking');ax.set_aspect('equal');ax.grid(alpha=.15)
    axes[1].set(xlabel='Logical mission time (s)',ylabel='Prescribed speed (m/s)',title='Three single episodes; no automatic return');axes[1].grid(alpha=.2);axes[1].legend()
    fig.savefig(path,dpi=180);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    case=make_case('eight','one_shot');result=audit(case);(args.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n');plot(args.output/'one_shot_layout_and_speed.png',case,result)
    print(json.dumps(result,indent=2))
