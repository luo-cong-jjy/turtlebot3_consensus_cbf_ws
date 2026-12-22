"""Qualified direct circle geometry preserves the live KF prediction chain."""
import unittest
from pathlib import Path
import numpy as np

from test_cbf_circle_observer import inline
from test_cbf_static_dynamic_separation import circle


def model(enabled):
    return inline.DynamicEllipseTracker(geometry_observer='circle',circle_prior_retention=True,
        circle_partial_refit=True,transport_geometry=True,static_dynamic_separation=True,
        reference_circle_envelope=enabled)


class ReferenceCircleEnvelopeTests(unittest.TestCase):
    def test_quality_guard_includes_direct_point_disk(self):
        e,points=circle([1.,.4]);q=e.circle_candidate
        guard=inline.free_circle_uncertainty_guard(points,q,.03)
        self.assertIsNotNone(guard)
        self.assertGreaterEqual(guard['radius'],np.linalg.norm(points-q['center'],axis=1).max()+.03-1e-12)
        self.assertLess(guard['radius'],q['enclosure_radius'])

    def test_inferred_radius_and_missing_points_keep_previous_geometry(self):
        e,points=circle([1.,.4]);q=dict(e.circle_candidate,observation_model='inferred_radius_partial_arc')
        self.assertIsNone(inline.free_circle_uncertainty_guard(points,q,.03))
        self.assertIsNone(inline.free_circle_uncertainty_guard([],e.circle_candidate,.03))

    def test_currents_and_covariances_are_equal_while_dynamic_axes_are_tighter(self):
        old,new=model(False),model(True)
        for j in range(25):
            stamp=1.+.1*j
            for tracker in [old,new]:tracker.update([circle([1.+.01*j,.4])[0]],stamp)
        a,b=[t.obstacles(t.snapshot(stamp),stamp)[0] for t in [old,new]]
        self.assertIsNotNone(b['reference_circle_guard']);self.assertEqual(b['prediction_model'],'cv')
        np.testing.assert_array_equal(a['prediction_centers'],b['prediction_centers'])
        np.testing.assert_array_equal(a['prediction_position_covariances'],b['prediction_position_covariances'])
        self.assertLess(b['a'],a['a']);self.assertGreater(b['prediction_axes'][-1,0],b['a'])
        self.assertEqual(b['execution_margin'],a['execution_margin'])
        e,points=circle([1.24,.4]);self.assertLessEqual(np.linalg.norm(points-b['center'],axis=1).max(),b['a'])

    def test_old_geometry_returns_when_observation_quality_is_lost(self):
        old,new=model(False),model(True)
        for j in range(25):
            stamp=1.+.1*j
            for tracker in [old,new]:tracker.update([circle([1.+.01*j,.4])[0]],stamp)
        for tracker in [old,new]:tracker.update([],stamp+.1)
        a,b=[t.obstacles(t.snapshot(stamp+.1),stamp+.1)[0] for t in [old,new]]
        self.assertIsNone(b['reference_circle_guard'])
        np.testing.assert_array_equal(a['prediction_axes'],b['prediction_axes'])

    def test_confirmed_stationary_branch_remains_identical(self):
        old,new=model(False),model(True)
        for j in range(25):
            stamp=1.+.1*j
            for tracker in [old,new]:tracker.update([circle([1.,.4])[0]],stamp)
        a,b=[t.obstacles(t.snapshot(stamp),stamp)[0] for t in [old,new]]
        self.assertEqual(b['motion_class'],'stationary');self.assertIsNone(b['reference_circle_guard'])
        np.testing.assert_array_equal(a['prediction_axes'],b['prediction_axes'])

    def test_protocol_flag_is_separate_from_previous_candidate(self):
        from cbf_eight_full_run import (circle_consistency_profile,one_shot_profile,outbound_update_profile,
            corridor_geometry_profile,full_window_backup_profile,peer_braking_profile,execution_window_profile,
            peer_conflict_window_profile,static_dynamic_profile,reference_circle_profile,verify_parameters)
        old=static_dynamic_profile(peer_conflict_window_profile(execution_window_profile(peer_braking_profile(full_window_backup_profile(corridor_geometry_profile(outbound_update_profile(one_shot_profile(circle_consistency_profile()))))))))
        new=reference_circle_profile(old);params=dict(new['required_parameters']);P=Path(__file__).resolve().parents[2]
        params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])
        self.assertEqual(old['effective_model'],new['effective_model'])
