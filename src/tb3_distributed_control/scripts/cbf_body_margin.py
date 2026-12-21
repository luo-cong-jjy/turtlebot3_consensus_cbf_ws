"""Ellipsoidal outer bound of measured ellipse plus circular ego footprint."""
import numpy as np


def outer_axes(axes,radius):
    a=np.asarray(axes,float);r=float(radius)
    if a.ndim<1 or a.shape[-1]!=2 or not np.isfinite(a).all() or np.any(a<=0) or not np.isfinite(r) or r<0:
        raise ValueError('Positive finite ellipse axes and nonnegative body radius required')
    if r==0:return a.copy()
    # Cauchy support bound: Qout=(1+1/beta)Q+(1+beta)r^2 I.
    # beta=b/r keeps the minor semi-axis exactly b+r. This encloses
    # E (+) disk(r); it is not the unproven shortcut axes += radius.
    beta=a[...,1]/r
    return np.sqrt((1+1/beta[...,None])*a*a+(1+beta[...,None])*r*r)


def encode_body_margin(obstacles,config):
    if config.get('body_margin_encoding','radial')=='radial':return obstacles
    if config.get('body_margin_encoding')!='outer_ellipse' or config['margin']!=0:
        raise ValueError('Encoded body margin requires zero additional scalar margin')
    radius=float(config['body_radius'])
    if radius<=0:raise ValueError('Encoded footprint must stay positive')
    result=[]
    for o in obstacles:
        if 'body_margin_encoded' in o:
            if o['body_margin_encoded']!=radius:raise ValueError('Mismatched body margin encoding')
            result.append(o);continue
        new=dict(o);a=outer_axes([o['a'],o['b']],radius);new.update(a=float(a[0]),b=float(a[1]),body_margin_encoded=radius)
        if 'prediction_axes' in o:new['prediction_axes']=outer_axes(o['prediction_axes'],radius)
        result.append(new)
    return result
