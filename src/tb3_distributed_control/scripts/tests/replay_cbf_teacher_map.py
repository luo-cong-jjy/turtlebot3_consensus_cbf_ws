#!/usr/bin/env python3
"""Offline bag/TF reconstruction of the accumulated teacher's last scan map.

No ROS node/master or simulator is initialized. Geometry matching is checked
against recorded raw axes/counts before interpreting the reconstructed map.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts/tests'),str(P/'scripts')]
from test_cbf_inline_geometry import definitions


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    parser.add_argument('--robot',type=int,default=4);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    import rosbag,rospy,tf2_py
    from tf.transformations import euler_from_quaternion
    assert not rospy.core.is_initialized()
    inline=definitions(P/'scripts/teacher_static_2026_10_20/teacher_controller.py','_teacher_map_geometry')
    leader=rows(a.directory/'live/leader_history.csv');epoch=float(leader[0]['ros_timestamp'])-float(leader[0]['trajectory_time'])
    geometry=[r for r in rows(a.directory/'geometry_estimates.csv') if r['observer']=='tb3_'+str(a.robot) and r['kind']=='static' and float(r['ros_time'])<=epoch+180]
    stamps={round(float(r['ros_time']),9) for r in geometry}
    stamps.update(round(float(r['geometry_sample_stamp']),9) for r in rows(a.directory/('tb3_'+str(a.robot)+'.csv')) if 0<float(r['geometry_sample_stamp'])<=epoch+180)
    histories={i:[] for i in range(5)};scans=[];buffer=tf2_py.BufferCore(rospy.Duration(600))
    topics=['/tf','/tf_static','/tb3_'+str(a.robot)+'/scan']+['/tb3_'+str(i)+'/odom' for i in range(5)]
    with rosbag.Bag(str(a.directory/'sensor_inputs.bag')) as bag:
        for topic,msg,stamp in bag.read_messages(topics=topics):
            if topic in ('/tf','/tf_static'):
                for transform in msg.transforms:
                    if topic=='/tf_static':buffer.set_transform_static(transform,'bag_file')
                    else:buffer.set_transform(transform,'bag_file')
            elif topic.endswith('/odom'):
                i=int(topic.split('/')[1].split('_')[1]);q=msg.pose.pose.orientation;p=msg.pose.pose.position
                state=np.array([p.x,p.y,euler_from_quaternion([q.x,q.y,q.z,q.w])[2]])
                velocity=np.array([msg.twist.twist.linear.x,msg.twist.twist.angular.z])
                histories[i].append((msg.header.stamp.to_sec(),state,velocity))
            else:
                if round(msg.header.stamp.to_sec(),9) in stamps:scans.append(msg)
    for i in histories:histories[i].sort(key=lambda q:q[0])
    scans.sort(key=lambda q:q.header.stamp.to_sec());points=np.empty((0,2));skipped=[];used=[];last_xy=None
    for scan in scans:
        stamp=scan.header.stamp.to_sec();source=scan.header.frame_id.lstrip('/')
        if '/' not in source:source='tb3_'+str(a.robot)+'/'+source
        try:t=buffer.lookup_transform_core('world',source,scan.header.stamp).transform
        except Exception as exc:skipped.append(dict(stamp=stamp,reason=str(exc)));continue
        poses={i:inline.odometry_at_stamp(h,stamp,.5) for i,h in histories.items()};poses={i:v for i,v in poses.items() if v is not None}
        if len(poses)<5:skipped.append(dict(stamp=stamp,reason='missing_peer_poses'));continue
        xy=inline.scan_points(scan.ranges,scan.angle_min,scan.angle_increment,max(.12,scan.range_min),min(3.5,scan.range_max))
        world=inline.transform_points(xy,[t.translation.x,t.translation.y,t.translation.z],[t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w])
        xy=inline.voxel_downsample(world[:,:2],.02);xy,_=inline.split_robot_returns(xy,poses,a.robot,.16)
        points=inline.voxel_downsample(np.vstack((points,xy)),.04);last_xy=xy;used.append(stamp)
    if not used:raise ValueError('No scan reconstructed')
    labels=inline.dbscan(points,.18,3);clusters=[];fits=[]
    for label in sorted(set(labels)-{-1}):
        cloud=points[labels==label];span=np.ptp(cloud,axis=0);accepted=bool(span.max()<=3.)
        row=dict(label=int(label),points=len(cloud),extent=span.tolist(),minimum=cloud.min(0).tolist(),maximum=cloud.max(0).tolist(),accepted=accepted,bottom_wall_points=int((cloud[:,1]<-3.8).sum()))
        if accepted:
            ellipse=inline.enclosing_ellipse(cloud,.025,.03,.01,300)
            fits.append(dict(a=ellipse.a,b=ellipse.b,point_count=ellipse.point_count,center=[ellipse.cx,ellipse.cy]))
        clusters.append(row)
    latest=max(float(r['ros_time']) for r in geometry);recorded=[r for r in geometry if abs(float(r['ros_time'])-latest)<1e-8]
    expected=np.array(sorted((int(float(r['point_count'])),float(r['raw_a']),float(r['raw_b'])) for r in recorded))
    actual=np.array(sorted((r['point_count'],r['a'],r['b']) for r in fits))
    matched=expected.shape==actual.shape and np.allclose(expected,actual,atol=1e-6,rtol=1e-6)
    result=dict(source=str(a.directory.resolve()),robot=a.robot,epoch=epoch,eligible_scan_stamps=len(stamps),bag_scans_found=len(scans),processed=len(used),skipped=skipped,
        final_scan_logical_time=used[-1]-epoch,last_recorded_geometry_logical_time=latest-epoch,accumulated_points=len(points),current_scan_points=len(last_xy),clusters=clusters,final_fits=fits,
        geometry_match=bool(matched),expected_raw_axes_counts=expected.tolist(),reconstructed_raw_axes_counts=actual.tolist(),
        interpretation='Only interpret as exact teacher map when scan/geometry coverage and final raw-fit matching pass. Otherwise partial bag reconstruction only; no new closed loop or physical collision certificate.',ros_node_initialized=rospy.core.is_initialized())
    (a.output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(a.output/'map_points.npz',accumulated=points,current=last_xy,labels=labels)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    axes[0].scatter(points[:,0],points[:,1],s=2,c=labels,cmap='tab20');axes[1].scatter(last_xy[:,0],last_xy[:,1],s=5)
    for ax in axes:ax.set_aspect('equal');ax.set(xlim=(-4.3,4.3),ylim=(-4.3,4.4),xlabel='x (m)',ylabel='y (m)');ax.grid(alpha=.2)
    axes[0].set_title('Reconstructed accumulated returns');axes[1].set_title('Last scan only, same recorded viewpoint')
    fig.savefig(a.output/'accumulated_and_current_scan.png',dpi=180);plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k not in ('skipped','final_fits','clusters','expected_raw_axes_counts','reconstructed_raw_axes_counts')},indent=2))


if __name__=='__main__':main()
