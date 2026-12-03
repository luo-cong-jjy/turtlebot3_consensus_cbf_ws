#!/usr/bin/env python3
"""Link selected-observer peer display layers to the exact saved MPC input.

Checks only the preregistered [4,39]s task window, not arbitrary shutdown,
continuous swept shapes, physical safety, or neighbours' future commitments.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from test_cbf_inline_geometry import inline


def audit(root):
    root=Path(root);rows={int(r['cycle_id']):r for r in csv.DictReader((root/'tb3_0.csv').open())}
    events=list(map(json.loads,(root/'tb3_0_solver_trace.jsonl').open()))
    stamps=np.array([float(rows[e['cycle_id']]['ros_time']) for e in events])
    truth=list(csv.DictReader((root/'gazebo_truth.csv').open()))
    origin=float(np.median([float(r['ros_time'])-float(r['time']) for r in truth]))
    counts={ns:0 for ns in ('peer_future','peer_path','peer_occupied_future')}
    ids=set();errors=[];maximum=0.;outside=0
    for packet in map(json.loads,(root/'peer_prediction_markers.jsonl').open()):
        for m in packet['markers']:
            if m['action']!=0 or m['ns'] not in counts:continue
            if not 4<=m['stamp']-origin<=39:outside+=1;continue
            k=int(np.argmin(abs(stamps-m['stamp'])))
            if abs(stamps[k]-m['stamp'])>1e-8:
                errors.append(dict(error='Unlinked marker',stamp=m['stamp']));continue
            snap=events[k]['manager']['input_snapshot']
            peer=next(o for o in snap['obstacles'] if o['name']=='peer_'+str(m['id']))
            ids.add(m['id']);counts[m['ns']]+=1
            if m['ns']=='peer_path':expected=np.asarray(peer['prediction_centers'])
            else:
                c=peer['prediction_centers'][-1];angle=peer.get('prediction_angles',[peer['theta']])[-1]
                scale=1+snap['config']['margin']/peer['b'] if m['ns']=='peer_future' else 1.
                expected=inline.Ellipse(float(c[0]),float(c[1]),peer['a']*scale,peer['b']*scale,angle,0).contour(count=40)
            actual=np.asarray(m['points'])[:,:2]
            difference=float(np.max(abs(actual-expected))) if actual.shape==expected.shape else float('inf')
            maximum=max(maximum,difference)
            if difference>1e-8 or m['frame']!='world' or m['type']!=4:
                errors.append(dict(error='Display/input mismatch',ns=m['ns'],id=m['id'],difference=difference))
    return dict(passed=not errors and all(v>0 for v in counts.values()) and ids=={1,2,3,4},
        counts=counts,peer_ids=sorted(ids),maximum_coordinate_difference=maximum,
        window=[4.,39.],outside_window=outside,error_count=len(errors),first_error=errors[0] if errors else None,scope=__doc__)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args()
    r=audit(args.directory);print(json.dumps(r,indent=2,allow_nan=False));raise SystemExit(0 if r['passed'] else 1)
