"""Stationary evidence, compact measurement coverage, and motion reactivation."""
import unittest
from pathlib import Path

import numpy as np

from test_cbf_circle_observer import inline, observation


def tracker(enabled=True):
    return inline.DynamicEllipseTracker(geometry_observer='circle',circle_prior_retention=True,
        circle_partial_refit=True,transport_geometry=True,static_dynamic_separation=enabled)


def circle(center):
    fit,points=observation(center)
    fit.motion_points=points;fit.sensor_origin=np.zeros(2)
    return fit,points


class StaticDynamicTests(unittest.TestCase):
    def test_stationary_circle_uses_actual_point_coverage_and_static_covariance(self):
        new=tracker();old=tracker(False)
        for k in range(21):
            t=1.+.1*k;fit,points=circle([1.,.4]);new.update([fit],t);raw,_=circle([1.,.4]);old.update([raw],t)
        a=new.obstacles(new.snapshot(t),t)[0];b=old.obstacles(old.snapshot(t),t)[0]
        self.assertEqual(a['motion_class'],'stationary');self.assertEqual(a['prediction_model'],'frozen')
        np.testing.assert_allclose(a['prediction_centers'],np.tile(a['center'],(11,1)))
        self.assertGreaterEqual(a['compact_stationary_radius'],np.linalg.norm(points-a['center'],axis=1).max()+.03-1e-9)
        self.assertLess(a['a'],b['a']);self.assertLess(a['prediction_axes'][-1,0],b['prediction_axes'][-1,0])
        self.assertGreaterEqual(a['prediction_axes'][-1,0],a['a'])
        np.testing.assert_allclose(a['prediction_velocities'],0.)

    def test_slow_constant_motion_does_not_qualify_stationary(self):
        model=tracker()
        for k in range(51):
            t=1.+.1*k;fit,_=circle([1.+.005*k,.4]);model.update([fit],t)
            if k>15:self.assertNotIn('stationary_model',model.snapshot(t)[0])
        obs=model.obstacles(model.snapshot(t),t)[0]
        self.assertEqual(obs['prediction_model'],'cv')
        self.assertGreater(np.linalg.norm(obs['prediction_centers'][-1]-obs['center']),.04)

    def test_starting_obstacle_reverts_to_live_motion_forecast(self):
        model=tracker()
        for k in range(21):
            t=1.+.1*k;model.update([circle([1.,.4])[0]],t)
        self.assertEqual(model.obstacles(model.snapshot(t),t)[0]['motion_class'],'stationary')
        for j in range(1,7):model.update([circle([1.+.01*j,.4])[0]],t+.1*j)
        result=model.obstacles(model.snapshot(t+.6),t+.6)[0]
        self.assertNotEqual(result['motion_class'],'stationary');self.assertEqual(result['prediction_model'],'cv')

    def test_missing_observation_removes_compact_forecast_immediately(self):
        model=tracker()
        for k in range(21):
            t=1.+.1*k;model.update([circle([1.,.4])[0]],t)
        model.update([],t+.1)
        result=model.obstacles(model.snapshot(t+.1),t+.1)[0]
        self.assertEqual(result['prediction_model'],'cv');self.assertNotEqual(result['motion_class'],'stationary')
        model.update([circle([1.,.4])[0]],t+.2)
        result=model.obstacles(model.snapshot(t+.2),t+.2)[0]
        self.assertEqual(result['motion_class'],'stationary')

    def test_stationary_non_circular_shape_retains_measured_ellipse(self):
        model=tracker()
        for k in range(21):
            t=1.+.1*k;fit=inline.Ellipse(1.,.4,.4,.13,.5,20);fit.circle_candidate={'accepted':False}
            model.update([fit],t)
        result=model.obstacles(model.snapshot(t),t)[0]
        self.assertEqual(result['motion_class'],'stationary');self.assertIsNone(result['compact_stationary_radius'])
        angle=np.linspace(0,2*np.pi,600);c,s=np.cos(.5),np.sin(.5)
        points=np.c_[.4*np.cos(angle),.13*np.sin(angle)]@np.array([[c,s],[-s,c]])+[1.,.4]
        c,s=np.cos(result['theta']),np.sin(result['theta']);local=(points-result['center'])@np.array([[c,-s],[s,c]])
        self.assertLessEqual(np.linalg.norm(local/[result['a'],result['b']],axis=1).max(),1.)

    def test_nonstationary_prediction_equal_when_new_feature_cannot_confirm(self):
        a,b=tracker(),tracker(False)
        for k in range(15):
            t=1.+k*.1
            for m in (a,b):m.update([circle([1+.012*k,.4])[0]],t)
            x,y=[m.obstacles(m.snapshot(t),t)[0] for m in (a,b)]
            self.assertEqual(x['prediction_model'],'cv')
            np.testing.assert_array_equal(x['prediction_axes'],y['prediction_axes'])
            np.testing.assert_array_equal(x['prediction_centers'],y['prediction_centers'])

    def test_parameters_are_distinct_and_preserve_original_hard_model(self):
        from cbf_eight_full_run import (circle_consistency_profile,one_shot_profile,outbound_update_profile,
            corridor_geometry_profile,full_window_backup_profile,peer_braking_profile,execution_window_profile,
            peer_conflict_window_profile,static_dynamic_profile,verify_parameters)
        old=peer_conflict_window_profile(execution_window_profile(peer_braking_profile(full_window_backup_profile(corridor_geometry_profile(outbound_update_profile(one_shot_profile(circle_consistency_profile())))))))
        new=static_dynamic_profile(old);params=dict(new['required_parameters']);root=Path(__file__).resolve().parents[2]
        params['/cbf/world_file']=str(root/'worlds/consensus_obstacle_1.world')
        self.assertEqual(old['effective_model'],new['effective_model'])
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])
