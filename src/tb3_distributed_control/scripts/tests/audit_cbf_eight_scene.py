#!/usr/bin/env python3
"""Nominal geometry audit and plot, not a robot avoidance experiment."""
import argparse,json,sys,subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbf_baseline_scene import make_case,baseline_reference,loop_motion,static_clearance,PACKAGE,world_name


def audit():
    case=make_case('eight');t=np.arange(0.,case['duration']+.01,.02)
    p,v=baseline_reference('eight',t)
    offsets=.4*np.c_[np.cos(2*np.pi*np.arange(5)/5),np.sin(2*np.pi*np.arange(5)/5)]
    robots=p[None]+offsets[:,None]
    actors=[];sweeps=[]
    for a in case['actors']:
        center=np.array(a['center']);direction=np.array(a['direction']);amplitude=a['amplitude']
        sweep=center+np.linspace(-amplitude,amplitude,501)[:,None]*direction;sweeps.append(sweep)
        body_gap=static_clearance('eight',center,direction,amplitude,a['radius'])
        wall_gap=float(min((sweep-[ -4.085,-4.015]).min(),([4.115,4.185]-sweep).min())-a['radius'])
        moving,_=loop_motion(a,t);dist=np.linalg.norm(robots-moving[None],axis=2)
        overlaps=dist<=a['radius']+.13
        event_index=int(round(a['event']/.02))
        windows=[]
        for i,mask in enumerate(overlaps):
            edges=np.diff(np.r_[False,mask,False].astype(int));starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)-1
            windows.extend(dict(robot=i,start=float(t[b]),end=float(t[e])) for b,e in zip(starts,ends))
        assert windows,'No nominal avoidance demand'
        assert body_gap-amplitude/500>.45 and wall_gap>.08
        actors.append(dict(name=a['name'],center=a['center'],radius=a['radius'],peak_speed=a['speed'],event=a['event'],target_slot=a['target_slot'],period=a['period'],static_surface_gap_m=body_gap,
            conservative_static_gap_m=body_gap-amplitude/500,wall_surface_gap_m=wall_gap,
            minimum_nominal_center_distance_m=float(dist.min()),event_center_distance_m=float(dist[a['target_slot'],event_index]),
            nominal_overlap_windows=windows))
    pairs=[]
    for i in range(3):
        for j in range(i+1,3):
            # Independent route phases: stronger than a synchronized time grid.
            gap=float(np.linalg.norm(sweeps[i][:,None]-sweeps[j][None],axis=2).min()-case['actors'][i]['radius']-case['actors'][j]['radius'])
            conservative=gap-(case['actors'][i]['amplitude']+case['actors'][j]['amplitude'])/500
            assert conservative>0
            pairs.append(dict(actors=[i,j],route_surface_gap_m=gap,conservative_gap_m=conservative))
    report=dict(profile=case['environment_profile'],profile_sha256=case['environment_profile_sha256'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),world=world_name('eight'),
        reference=case['baseline'],nominal_formation_radius=.4,nominal_body_proxy_radius=.13,time_grid_s=.02,
        actors=actors,independent_route_pairs=pairs,passed=True,robot_experiments=0,
        current_spatial_pass_supports_eight=False,
        limits='Nominal timing/geometry only. Does not prove actual arrival, prediction accuracy, feasible curved detours or closed-loop success. Existing timed-line guard remains.')
    return report,case,p,robots


def plot(path,case,p,robots):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle,Rectangle
    from matplotlib.transforms import Affine2D
    fig,ax=plt.subplots(figsize=(9,9),constrained_layout=True)
    ax.add_patch(Rectangle((-4.085,-4.015),8.2,8.2,fill=False,lw=2,color='black'))
    world=ET.parse(PACKAGE/'worlds'/world_name('eight')).getroot().find('world')
    for m in world.findall('model'):
        if m.get('name')!='obstacles':continue
        for link in m.findall('link'):
            pose=np.array([float(x) for x in link.findtext('pose').split()]);xy=pose[:2]
            for col in link.findall('collision'):
                radius=col.findtext('geometry/cylinder/radius');size=col.findtext('geometry/box/size')
                if radius is not None:ax.add_patch(Circle(xy,float(radius),color='.3',alpha=.8))
                elif size is not None:
                    w,h=map(float,size.split()[:2]);r=Rectangle(xy-[w/2,h/2],w,h,color='.3',alpha=.8)
                    r.set_transform(Affine2D().rotate_around(*xy,pose[5])+ax.transData);ax.add_patch(r)
    ax.plot(p[:,0],p[:,1],color='#178caf',lw=2,label='Original leader reference')
    for i,r in enumerate(robots):ax.plot(r[:,0],r[:,1],color='.65',lw=.7,alpha=.55,label='Nominal R=0.4 formation' if i==0 else None)
    colors=['#f1740c','#299c37','#d92e4b']
    for i,(a,color) in enumerate(zip(case['actors'],colors)):
        start,end=np.array(a['initial']),np.array(a['final']);center=np.array(a['center']);d=np.array(a['direction'])
        for q in np.linspace(start,end,60):ax.add_patch(Circle(q,a['radius'],color=color,alpha=.025,lw=0))
        ax.plot([start[0],end[0]],[start[1],end[1]],color=color,lw=2)
        for q in (start,end):ax.add_patch(Circle(q,a['radius'],fill=False,color=color,lw=1))
        ax.add_patch(Circle(center,a['radius'],color=color,alpha=.85))
        ax.annotate('',xy=center+.45*d,xytext=center,arrowprops=dict(arrowstyle='->',color=color,lw=2))
        label_offset=(-225,40) if i==0 else (10,14)
        ax.annotate(f"O{i+1}: r={a['radius']:.2f} m, peak={a['speed']:.2f} m/s\nt={a['event']:.0f} s nominal encounter",center,xytext=label_offset,textcoords='offset points',fontsize=9,color=color)
    ax.set(xlim=(-4.3,4.4),ylim=(-4.3,4.4),xlabel='x (m)',ylabel='y (m)',title='Eight-scene V2: nominal geometry, not executed trajectories')
    ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(loc='lower left',fontsize=8)
    fig.savefig(path,dpi=180);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    report,case,p,robots=audit();(args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n');plot(args.output/'layout.png',case,p,robots)
    print(json.dumps(dict(passed=report['passed'],profile=report['profile'],static_gaps=[a['static_surface_gap_m'] for a in report['actors']],pair_gaps=[x['conservative_gap_m'] for x in report['independent_route_pairs']]),indent=2))
