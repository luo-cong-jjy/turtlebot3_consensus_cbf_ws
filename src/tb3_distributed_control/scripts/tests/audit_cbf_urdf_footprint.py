#!/usr/bin/env python3
"""Bound planar collision footprint from expanded URDF (joint angles zero).

Cylinder boundary sampling is enlarged by a chord-independent arc remainder.
This is a model check, not hardware dimensions or odometry error calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml


def origin(element):
    t=np.eye(4)
    if element is None:return t
    xyz=np.fromstring(element.get('xyz','0 0 0'),sep=' ')
    r,p,y=np.fromstring(element.get('rpy','0 0 0'),sep=' ')
    cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    t[:3,:3]=[[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
             [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]]
    t[:3,3]=xyz
    return t


def footprint(xml):
    tree=ET.fromstring(xml);transforms={'base_footprint':np.eye(4)}
    pending=list(tree.findall('joint'))
    while pending:
        remaining=[]
        for j in pending:
            parent=j.find('parent').get('link');child=j.find('child').get('link')
            if parent not in transforms:remaining.append(j);continue
            transforms[child]=transforms[parent]@origin(j.find('origin'))
        if len(remaining)==len(pending):raise ValueError('URDF has unresolved links')
        pending=remaining
    result=[]
    for link in tree.findall('link'):
        for collision in link.findall('collision'):
            t=transforms[link.get('name')]@origin(collision.find('origin'))
            g=collision.find('geometry');remainder=0.
            if g.find('box') is not None:
                half=np.fromstring(g.find('box').get('size'),sep=' ')/2
                pts=np.asarray([[x,y,z] for x in [-half[0],half[0]] for y in [-half[1],half[1]] for z in [-half[2],half[2]]])
            elif g.find('cylinder') is not None:
                c=g.find('cylinder');r=float(c.get('radius'));length=float(c.get('length'));n=2048
                angles=np.arange(n)*2*np.pi/n
                pts=np.vstack([np.column_stack((r*np.cos(angles),r*np.sin(angles),np.full(n,z))) for z in [-length/2,length/2]])
                remainder=r*np.pi/n
            elif g.find('sphere') is not None:
                r=float(g.find('sphere').get('radius'));xy=t[:2,3]
                result.append(dict(link=link.get('name'),radial_upper_bound=float(np.linalg.norm(xy)+r),xy_min=(xy-r).tolist(),xy_max=(xy+r).tolist()));continue
            else:raise ValueError('Unsupported collision geometry: '+link.get('name'))
            xy=(pts@t[:3,:3].T+t[:3,3])[:,:2]
            result.append(dict(link=link.get('name'),radial_upper_bound=float(np.linalg.norm(xy,axis=1).max()+remainder),xy_min=(xy.min(axis=0)-remainder).tolist(),xy_max=(xy.max(axis=0)+remainder).tolist()))
    return dict(radial_upper_bound=max(r['radial_upper_bound'] for r in result),links=result)


def audit(parameters):
    raw=Path(parameters).read_bytes();params=yaml.safe_load(raw);robots={}
    for i in range(5):robots[str(i)]=footprint(params['/tb3_%d/robot_description'%i])
    bound=max(r['radial_upper_bound'] for r in robots.values())
    return dict(parameter_sha256=hashlib.sha256(raw).hexdigest(),robots=robots,maximum_model_radius=bound,
        model_allowance={str(r):r-bound for r in [.20,.18,.16]},body_proxy_contains_model=bound<=.13,
        scope='Expanded Gazebo URDF collision shapes at zero joints. Burger wheel rotation preserves its cylinder. Not real attachments, calibration or localisation uncertainty.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('parameters');parser.add_argument('--output',required=True);args=parser.parse_args()
    report=audit(args.parameters);Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False));print(report['maximum_model_radius'],report['model_allowance']);assert report['body_proxy_contains_model']
