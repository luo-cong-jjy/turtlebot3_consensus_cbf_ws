"""Bind saved curvature hints to generated references, without changing control.

Initial reverse-chart memory is not saved in the legacy mode; try both binary
initialisations and disclose this scope instead of fabricating its value.
"""
from pathlib import Path
import json
import numpy as np


def audit(directory):
    root=Path(directory);checked=active=adopted=stale=0;max_error=0.;curves=[];errors=[]
    for file in root.glob('tb3_*_solver_trace.jsonl'):
        seen=set()
        for e in map(json.loads,file.open()):
            w=e['manager'].get('local_worker',{});r=w.get('record',{});seq=w.get('sequence')
            if not r or seq in seen:continue
            seen.add(seq)
            if r.get('spatial_timeout_carry'):continue
            s=r.get('formation_intent',{});hint=s.get('return_curvature_ff')
            if hint is None:continue
            snap=r['input_snapshot'];current=max((o.get('coordination_stamp',0.) for o in snap['obstacles'] if o.get('peer',False)),default=0.)
            if abs(current-s['stamp'])>1e-8:stale+=1;continue
            cfg=snap['config'];dt=cfg['dt'];g=np.asarray(snap['goals']);states=np.asarray(s['reference_states']);u=np.asarray(s['reference_controls'])
            v=(g[-1,:2]-g[-2,:2])/dt;speed=float(np.linalg.norm(v));f=v/speed;n=np.array([-f[1],f[0]])
            d=np.asarray(s['requested_displacement']);rate=np.asarray(s['requested_rate']);a=np.asarray(hint['angular_rates'])
            if hint['active'] and hint.get('construction')=='nominal_vector_tangent':
                seg=np.diff(g[:,:2],axis=0)/dt;vel=np.vstack((seg,seg[-1]))+rate[:,None]*n
                expected=np.diff(np.unwrap(np.arctan2(vel[:,1],vel[:,0])))/dt
            else:expected=np.diff(np.arctan2(rate,speed))/dt if hint['active'] else np.zeros(cfg['horizon'])
            err=float(np.max(abs(a-expected)));max_error=max(max_error,err)
            if err>1e-10:errors.append(dict(error='Tangent feedforward mismatch',robot=file.stem,sequence=seq))
            residuals=[]
            for initial in [False,True]:
                reverse=initial;last=np.array(snap['previous']);guess=[];bounds=snap['bounds']
                for j in range(cfg['horizon']):
                    along=(g[j+1,:2]-states[j,:2])@f;across=(states[j,:2]-g[j+1,:2])@n
                    velocity=np.clip(speed+.6*along,.10,bounds[1])*f+(rate[j+1]+1.2*(d[j+1]-across))*n
                    aim=np.arctan2(velocity[1],velocity[0]);facing=np.cos(aim-states[j,2]);reverse=bool(bounds[0]<0 and (facing<-.25 or reverse and facing<.25))
                    angle=aim-(np.pi if reverse else 0)-states[j,2];angle=np.arctan2(np.sin(angle),np.cos(angle));vmax=min(.22,-bounds[0] if reverse else bounds[1]);cap=min(.9,cfg['omega_max'])
                    command=np.array([(-1 if reverse else 1)*min(vmax,np.linalg.norm(velocity))*max(np.cos(angle),0),np.clip(a[j]+3*angle,-cap,cap)])
                    control=last+dt/(.2+dt)*(command-last);control=np.clip(control,[bounds[0],-cfg['omega_max']],[bounds[1],cfg['omega_max']])
                    if cfg['delta_limit']:control=np.clip(control,last-[cfg['delta_v'],cfg['delta_w']],last+[cfg['delta_v'],cfg['delta_w']])
                    guess.append(control);last=u[j]
                residuals.append(float(np.max(abs(np.asarray(guess)-u))))
            err=min(residuals);max_error=max(max_error,err)
            if err>1e-9:errors.append(dict(error='Control not linked to FF+feedback+unchanged filtering',robot=file.stem,sequence=seq,difference=err))
            checked+=1;active+=bool(hint['active']);adopted+=bool(hint['active'] and s.get('adopted_reference'))
            c=s.get('phase_cohort',{}).get('curve')
            if c and c['returning']:
                T=c['duration'];delta=c['target']-c['y0'];q=np.linspace(0,1,1001);v0=c['dy0'];aa=30*delta/T-18*v0;bb=-60*delta/T+32*v0;cc=30*delta/T-15*v0
                dy=v0+aa*q*q+bb*q**3+cc*q**4;ddy=(2*aa*q+3*bb*q*q+4*cc*q**3)/T
                curves.append(float(np.max(abs(speed*ddy/(speed*speed+dy*dy)))))
    enabled=json.loads((root/'run_metadata.json').read_text()).get('intent_return_curvature_ff',False)
    return dict(passed=not errors and (checked>0 if enabled else checked==0),enabled=enabled,stale_diagnostics_skipped=stale,checked_reference_sequences=checked,active_sequences=active,adopted_active_sequences=adopted,maximum_numeric_difference=max_error,nominal_curve_sampled_peak_omega_max=max(curves) if curves else None,error_count=len(errors),first_error=errors[0] if errors else None,scope=__doc__+' Nominal curve sampling is diagnostic only, not exact tracking or future safety proof.')
