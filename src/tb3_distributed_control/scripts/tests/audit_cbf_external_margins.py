#!/usr/bin/env python3
"""Offline layer accounting using actual forecast return locals and saved inputs.

No controller patch, truth input, covariance change or counterfactual motion.
The additive accounting is for the minor-axis radial barrier, not an ellipse
Minkowski sum or probabilistic safety certificate. Runs single-threaded only.
"""
import argparse,csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from replay_cbf_geometry_observer import replay,inline


def audit(directory,observer):
    root=Path(directory);meta=json.loads((root/'run_metadata.json').read_text())
    assert meta['geometry_observer']=='circle' and meta['prediction_mode']=='cv'
    first=json.loads(next((root/(observer+'_solver_trace.jsonl')).open()))
    ego_margin=float(first['manager']['input_snapshot']['config']['margin'])
    actual=inline.DynamicEllipseTracker.forecast;code=actual.__code__;records=[]
    def wrapped(self,track,now):
        if self.geometry_observer!='circle':return actual(self,track,now)
        captured={}
        def capture(frame,event,arg):
            if frame.f_code is code and event=='return' and arg is not None:captured.update(frame.f_locals)
        previous=sys.getprofile()
        try:
            sys.setprofile(capture);result=actual(self,track,now)
        finally:sys.setprofile(previous)
        if result is None:return None
        guard=float(captured['shape_guard'][1]);original=float(captured['original_shape_guard'][1])
        guard=max(guard,original)
        if captured['coarse_shape_guard'] is not None:guard=min(guard,float(captured['coarse_shape_guard'][1]))
        _,p=self.propagate(track['x'],track['P'],max(0.,now-track['stamp']))
        for step in (0,self.horizon):
            # propagate over several dt has a different Q convention; reproduce
            # the production repeated recurrence exactly, not one long step.
            cov=p.copy()
            for _ in range(step):_,cov=self.propagate(np.zeros(9),cov,self.dt)
            d=np.maximum(np.diag(cov),0.);position=.95*np.sqrt(max(d[0:2]));shape=.95*np.sqrt(max(d[2:4]));reaction=float(result['prediction_execution_margins'][step])
            b=float(result['prediction_axes'][step,1]);computed=guard+position+shape+reaction
            assert abs(b-computed)<1e-10,(b,computed)
            records.append(dict(stamp=now,track_id=track['id'],step=step,raw_b=float(track['raw_b']),
                shape_completion=guard-float(track['raw_b']),position_inflation=float(position),shape_inflation=float(shape),
                reaction_margin=reaction,occupied_b=b,ego_margin=ego_margin,exclusion_b=b+ego_margin,residual=b-computed))
        return result
    inline.DynamicEllipseTracker.forecast=wrapped
    try:verified=replay(root,observer=observer,label_window=(4.,38.))
    finally:inline.DynamicEllipseTracker.forecast=actual
    assert verified['configured_replay_passed'] and verified['control_replay_passed']
    truth=list(csv.DictReader((root/'gazebo_truth.csv').open()));begin=float(np.median([float(r['ros_time'])-float(r['time']) for r in truth]))
    filtered=[dict(r,time=r['stamp']-begin) for r in records if 4<=r['stamp']-begin<=38]
    phases=[];seen=set()
    for e in map(json.loads,(root/(observer+'_solver_trace.jsonl')).open()):
        w=e['manager'].get('local_worker',{});r=w.get('record');sequence=w.get('sequence')
        if not r or sequence in seen:continue
        seen.add(sequence);sp=r.get('spatial_pass',{});it=r.get('formation_intent',{})
        if sp:phases.append(dict(time=e['trajectory_time'],mode=sp.get('mode'),offset=sp.get('target_offset'),duration=sp.get('duration'),age=sp.get('phase_age'),return_gate=sp.get('return_gate'),return_qualified=sp.get('return_full_qualified'),kept=sp.get('kept'),intent_mode=it.get('mode'),intent_sources=it.get('sources'),section=sp.get('section_geometry'),activation=sp.get('activation')))
    stats={}
    for step in [0,meta['mpc_horizon']]:
        rows=[r for r in filtered if r['step']==step];assert rows
        stats[str(step)]={key:dict(min=float(min(r[key] for r in rows)),median=float(np.median([r[key] for r in rows])),max=float(max(r[key] for r in rows))) for key in ['raw_b','shape_completion','position_inflation','shape_inflation','reaction_margin','occupied_b','exclusion_b']}
    return dict(passed=True,observer=observer,configured_replay_checks=verified['configured_replay_checks'],control_replay_checks=verified['control_replay_checks'],maximum_residual=max(abs(r['residual']) for r in filtered),summary=stats,phase_counts=dict(Counter(p['mode'] for p in phases)),rows=filtered,phases=phases,scope=__doc__)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--observer',default='tb3_0');p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    result=audit(a.directory,a.observer);out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in result.items() if k not in ['rows','phases']},indent=2))
