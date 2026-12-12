"""Validate offline proposal geometry/kinematics without touching control."""
import json
import unittest
import numpy as np
from design_cbf_scenario_suite import MANIFEST,reference,actor_motion,audit_case


class SceneDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cases=json.loads(MANIFEST.read_text())['primary_cases']

    def test_eight_retains_full_shape_and_slow_speed_is_not_a_stop(self):
        c=next(c for c in self.cases if c['kind']=='eight');t=np.linspace(0,c['duration'],10001);p,v=reference('eight',t)
        np.testing.assert_allclose(p[[0,-1]],np.zeros((2,2)),atol=1e-12)
        self.assertAlmostEqual(p[:,0].max(),2.5,places=6);self.assertAlmostEqual(p[:,1].max(),2.5,places=6)
        speed=np.linalg.norm(v,axis=1);self.assertLess(speed.min(),.075);self.assertGreater(speed.min(),.02);self.assertLessEqual(speed.max(),.12+1e-12)

    def test_s_position_and_velocity_are_continuous_at_join(self):
        total=next(c['duration'] for c in self.cases if c['kind']=='s');join=total/2
        p,v=reference('s',np.array([0,join-1e-7,join+1e-7,total]))
        np.testing.assert_allclose(p[0],[0,0],atol=1e-12);np.testing.assert_allclose(p[-1],[3,0],atol=1e-12)
        np.testing.assert_allclose(p[1],p[2],atol=3e-8);np.testing.assert_allclose(v[1],v[2],atol=3e-8)

    def test_reference_velocities_match_position_derivatives(self):
        for c in self.cases:
            t=np.linspace(.2,c['duration']-.2,311);h=1e-5
            # Original S is C1 at the join, with a curvature sign jump; a
            # central position difference straddling it has O(h) error.
            # Continuity at the join is tested separately above.
            if c['kind']=='s':t=t[np.abs(t-c['duration']/2)>2*h]
            derivative=(reference(c['kind'],t+h)[0]-reference(c['kind'],t-h)[0])/(2*h)
            np.testing.assert_allclose(derivative,reference(c['kind'],t)[1],atol=1e-8)

    def test_all_primary_cases_pass_nominal_geometry_screen(self):
        for c in self.cases:
            r,*_=audit_case(c);self.assertTrue(r['nominal_geometry_screen_passed'])
            self.assertGreaterEqual(r['nominal_recovery_tail'],12.)
            self.assertTrue(all(p['lipschitz_clearance_lower_bound']>0 for p in r['actor_pairs'].values()))

    def test_actor_start_stop_has_no_pose_or_velocity_jump(self):
        for c in self.cases:
            for a in c['actors']:
                for stamp in (a['start'],a['start']+1,a['end']-1,a['end']):
                    p,v=actor_motion(a,np.array([stamp-1e-6,stamp+1e-6]))
                    self.assertLess(np.linalg.norm(p[1]-p[0]),1e-6);self.assertLess(np.linalg.norm(v[1]-v[0]),1e-6)

    def test_actor_units_and_nominal_formation_convention_are_fixed(self):
        m=json.loads(MANIFEST.read_text());self.assertEqual(m['status'],'proposal_only_not_ros_configuration')
        self.assertEqual(m['initial_formation'],'world-fixed pentagon offsets, not rotating offsets')
        for c in self.cases:
            for a in c['actors']:
                middle=(a['start']+a['end'])/2;speed=np.linalg.norm(actor_motion(a,np.array([middle]))[1][0])
                self.assertAlmostEqual(speed,a['speed']);self.assertEqual(a['radius'],.12)
