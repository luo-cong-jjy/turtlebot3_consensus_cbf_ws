#!/usr/bin/env python3
"""Verify CV/circle forecasts from logged measurements and fit decisions.

This replays the estimator/association, not raw fitting or a new closed loop.
The original sensor bag is required for independent cluster/quality checks.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from test_cbf_dynamic import inline


def make_model(metadata,parameters):
    if metadata['prediction_mode']!='cv' or metadata['geometry_observer']!='circle':
        raise ValueError('This replay supports the current CV/circle pipeline only')
    if metadata.get('known_radius',0.) or metadata.get('nominal_body_radius',0.):
        raise ValueError('Known-radius geometry needs its separate guard replay')
    d=parameters.get('dynamic',{})
    return inline.DynamicEllipseTracker(dt=metadata['control_dt'],horizon=metadata['mpc_horizon'],
        mode='cv',association_distance=d.get('association_distance',.65),timeout=d.get('track_timeout',.65),
        speed_threshold=d.get('speed_threshold',.05),reaction_time=metadata['dynamic_reaction_time'],
        extra_margin=metadata['dynamic_extra_margin'],transport_geometry=metadata['transport_geometry'],
        geometry_observer='circle',circle_prior_retention=metadata['circle_prior_retention'],
        circle_hypothesis_consistency=metadata.get('circle_hypothesis_consistency',d.get('circle_hypothesis_consistency',False)),
        circle_motion_reacquisition=d.get('circle_motion_reacquisition',False),
        circle_partial_refit=d.get('circle_partial_refit',False),
        static_dynamic_separation=d.get('static_dynamic_separation',False),
        reference_circle_envelope=d.get('reference_circle_envelope',False))


def fitted_inputs(frame):
    fits=[]
    for m in frame['measurements']:
        b=m['base_enclosure'];e=inline.Ellipse(*b['center'],b['a'],b['b'],b['theta'],b['point_count'])
        q=dict(m.get('association_circle_quality',m['circle_quality']))
        if q['accepted'] and 'center' not in q:q['center']=m['center']
        e.circle_candidate=q
        if q.get('observation_model')=='inferred_radius_partial_arc':e.partial_motion_refit=True
        if 'observed_span' in m:e.observed_span=m['observed_span']
        if 'points' in m and 'sensor_origin' in frame:
            e.motion_points=np.asarray(m['points']);e.sensor_origin=np.asarray(frame['sensor_origin'])
        fits.append(e)
    return fits


def replay(directory,output):
    metadata=json.loads((directory/'run_metadata.json').read_text());parameters=json.loads((directory/'actual_params.json').read_text())
    output.mkdir(parents=True,exist_ok=False);models={i:make_model(metadata,parameters) for i in range(5)}
    counts={i:0 for i in models};maximum={i:0. for i in models};mismatches=[]
    private={};cursor={}
    if parameters.get('dynamic',{}).get('circle_partial_refit',False):
        for i in models:
            file=directory/('tb3_'+str(i)+'_local_clusters.jsonl')
            if not file.exists():raise ValueError('Partial-fit replay requires private raw-cluster history; do not fabricate it')
            private[i]=sorted((json.loads(line) for line in file.open()),key=lambda r:r['stamp']);cursor[i]=0
    with (output/'track_states.jsonl').open('w') as states:
        for line in (directory/'obstacle_predictions.jsonl').open():
            f=json.loads(line);i=int(f['observer'].split('_')[-1]);model=models[i]
            if i in private:
                while cursor[i]<len(private[i]) and private[i][cursor[i]]['stamp']<=f['stamp']+1e-9:
                    raw=private[i][cursor[i]];model.update(fitted_inputs(raw),raw['stamp']);cursor[i]+=1
                if model.last_stamp is None or abs(model.last_stamp-f['stamp'])>1e-8:raise ValueError('Missing private frame for published forecast')
            else:model.update(fitted_inputs(f),f['stamp'])
            result={o['id']:o for o in model.obstacles(model.snapshot(f['stamp']),f['stamp'])};expected={o['id']:o for o in f['tracks']}
            if set(result)!=set(expected):mismatches.append(dict(observer=i,stamp=f['stamp'],reason='ID mismatch'));break
            for k,o in result.items():
                old=expected[k];difference=max(float(np.max(abs(o['prediction_centers']-old['centers']))),float(np.max(abs(o['prediction_axes']-old['axes']))))
                counts[i]+=1;maximum[i]=max(maximum[i],difference)
                if difference>1e-8:mismatches.append(dict(observer=i,stamp=f['stamp'],id=k,difference=difference));break
                t=model.tracks[k]
                states.write(json.dumps(dict(observer=i,stamp=f['stamp'],track=k,center=o['center'].tolist(),axes=[o['a'],o['b']],
                    velocity=o['velocity'].tolist(),observation_kind=o['observation_kind'],position_observed=o['position_observed'],
                    motion_observation_age=o['motion_observation_age'],raw_axes=[t['raw_a'],t['raw_b']],
                    filtered_axes=t['x'][2:4].tolist(),filtered_theta=float(t['x'][4]),raw_theta=t['raw_theta'],dynamic=o['dynamic']))+'\n')
            if mismatches:break
    source=Path(__file__).resolve().parents[1]/'tb3_controller_node_cbf.py'
    result=dict(passed=not mismatches and sum(counts.values())>0,checked=counts,maximum_difference=maximum,mismatches=mismatches,
        circle_hypothesis_consistency=models[0].circle_hypothesis_consistency,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),scope=__doc__)
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=replay(a.directory,a.output);print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 1)
