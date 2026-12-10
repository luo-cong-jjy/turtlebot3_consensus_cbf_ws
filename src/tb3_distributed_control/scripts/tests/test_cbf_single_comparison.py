import argparse
import unittest
import numpy as np

from cbf_single_comparison import METHODS, configure, check_metadata, PROTOCOL_VERSION
from diagnose_cbf_single_comparison import circular_first_step_maximum


class SingleComparisonTest(unittest.TestCase):
    def args(self, method):
        return argparse.Namespace(single_comparison_profile=method, robots=1, duration=40.,
            scenario='active_head_on', nominal_mainline_profile=False,
            actuation_delta_profile=False, local_mpc_worker=False, five_motion_profile=False,
            two_motion_profile=False, leader_speed_profile=None, return_stability=False,
            return_admission=False, return_curvature_ff=False, section_clearance=False)

    def test_prediction_and_guidance_are_separately_identifiable(self):
        profiles=[]
        for name in METHODS:
            args=self.args(name);configure(args);profiles.append(vars(args))
        differences=lambda a,b:{k for k in a if a[k]!=b[k]}
        self.assertEqual(differences(profiles[0],profiles[1]),
                         {'single_comparison_profile','prediction_mode'})
        self.assertEqual(differences(profiles[1],profiles[2]),
                         {'single_comparison_profile','spatial_pass','suppress_guidance'})

    def test_missing_or_changed_parameters_cannot_pass_metadata_check(self):
        args=self.args('cv_spatial');configure(args)
        self.assertFalse(check_metadata({},args)['passed'])
        report=check_metadata({},args)
        meta={k:v['expected'] for k,v in report['mismatches'].items() if not k.startswith('protocol.')}
        meta['active_protocol']=dict(version=PROTOCOL_VERSION,reference_start=[.4,0.],
                                     reference_velocity=[.12,0.],body_radius=.13)
        self.assertTrue(check_metadata(meta,args)['passed'])
        meta['delta_limit']=False
        self.assertIn('delta_limit',check_metadata(meta,args)['mismatches'])

    def test_team_profiles_and_different_tasks_are_rejected(self):
        for key,value in [('robots',5),('duration',60),('scenario','active_overtaking'),
                          ('return_admission',True),('local_mpc_worker',True)]:
            args=self.args('cv_spatial');setattr(args,key,value)
            with self.assertRaises(ValueError):configure(args)

    def test_long_horizon_changes_only_window_and_rejects_unqualified_mode(self):
        short=self.args('cv_dcbf');long=self.args('cv_dcbf')
        long.single_comparison_horizon=25
        configure(short);configure(long)
        changed={k for k in vars(short) if vars(short)[k]!=vars(long)[k]}
        self.assertEqual(changed,{'mpc_horizon'})
        self.assertEqual(long.mpc_horizon,25)
        bad=self.args('current_position');bad.single_comparison_horizon=25
        with self.assertRaises(ValueError):configure(bad)

    def test_single_worker_changes_only_runtime_flags(self):
        sync=self.args('cv_dcbf');worker=self.args('cv_dcbf')
        worker.single_comparison_runtime='worker'
        configure(sync);configure(worker)
        differences={k for k in vars(sync) if vars(sync)[k]!=vars(worker)[k]}
        self.assertEqual(differences,{'local_mpc_worker','worker_delay_compensation'})
        self.assertTrue(worker.local_mpc_worker)

    def test_frozen_geometry_is_not_silently_used_with_worker(self):
        args=self.args('current_position');args.single_comparison_runtime='worker'
        with self.assertRaises(ValueError):configure(args)

    def test_circle_extrema_bound_independent_dense_geometry_with_signed_controls(self):
        for angle,previous in [(0.,[.17,0.]),(3.12,[-.15,2.]),(-3.12,[0.,-2.])]:
            s=dict(state=[0.,0.,angle],previous=previous,bounds=[-.22,.22],
                   config=dict(dt=.1,margin=.12,gamma=.3,omega_max=2.84,
                               delta_limit=True,delta_v=.06,delta_w=.5),
                   obstacles=[dict(center=[.45,.1],a=.2,b=.2,theta=0.,
                                   prediction_centers=[[.45,.1],[.44,.1]],
                                   prediction_axes=[[.2,.2],[.205,.205]])])
            result=circular_first_step_maximum(s)
            lo,hi=np.asarray(result['relaxed_control_lower']),np.asarray(result['relaxed_control_upper'])
            v,w=np.meshgrid(np.linspace(lo[0],hi[0],201),np.linspace(lo[1],hi[1],501))
            positions=.1*v[...,None]*np.stack((np.cos(angle+.1*w),np.sin(angle+.1*w)),axis=-1)
            h0=np.sqrt(.45**2+.1**2+.2**2*1e-12)-.2-.12
            h1=np.sqrt(np.sum((positions-[.44,.1])**2,axis=-1)+.205**2*1e-12)-.205-.12
            grid_max=float(np.max(h1-.7*h0))
            self.assertLessEqual(grid_max,result['maximum_residual']+1e-12)
            self.assertLess(result['maximum_residual']-grid_max,1e-6)

    def test_circle_certificate_rejects_even_slightly_elliptic_geometry(self):
        snapshot=dict(state=[0.,0.,0.],previous=[0.,0.],bounds=[-.22,.22],
            config=dict(dt=.1,margin=.12,gamma=.3,omega_max=2.84,delta_limit=False),
            obstacles=[dict(center=[.5,0.],a=.2,b=.2000000000001,theta=0.)])
        self.assertFalse(circular_first_step_maximum(snapshot)['applicable'])
