"""Bounded circle coasting followed by observed geometry, with body coverage."""
import unittest,numpy as np
from test_cbf_circle_observer import inline,observation


class MotionReacquisitionTests(unittest.TestCase):
    def seed(self):
        model=inline.DynamicEllipseTracker(geometry_observer='circle',circle_prior_retention=True,
            transport_geometry=True,circle_motion_reacquisition=True)
        for j in range(25):
            stamp=1+j*.1;e,_=observation([1+.01*j,.4]);model.update([e],stamp)
        return model,stamp,model.snapshot(stamp)[0]

    def bad(self,center):
        e,p=observation(center);e.circle_candidate=dict(accepted=False,reason='short_arc');return e

    def test_short_loss_preserves_original_circle_occupancy(self):
        m,t,old=self.seed();e=self.bad([1.25,.4]);m.update([e],t+.1);new=m.snapshot(t+.1)[0]
        self.assertEqual(new['observation_kind'],'circle');self.assertFalse(new['position_observed'])
        self.assertEqual(new['id'],old['id']);self.assertTrue(new['prior_shape_retained'])

    def test_long_loss_updates_real_geometry_instead_of_old_velocity(self):
        m,t,old=self.seed();old_cov=old['P'][5:7,5:7].copy()
        for j in range(1,9):m.update([self.bad([1.25,.4])],t+j*.1)
        new=m.snapshot(t+.8)[0];o=m.forecast(new,t+.8)
        self.assertEqual(new['observation_kind'],'mvee');self.assertTrue(new['position_observed'])
        self.assertEqual(new['motion_reacquisitions'],1);self.assertEqual(new['id'],old['id'])
        self.assertIn('nominal_body_guard',o);self.assertEqual(o['motion_measurement_basis'],'mvee')
        self.assertLess(o['motion_observation_age'],.11)

    def test_switch_retains_old_velocity_uncertainty_without_its_mean(self):
        m,t,old=self.seed();old_cov=old['P'][5:7,5:7].copy()
        # A direct gap below observation timeout is obtained with repeated
        # geometry updates; the actual motion clock remains unobserved.
        for j in range(1,8):m.update([self.bad([1.25,.4])],t+j*.1)
        new=m.snapshot(t+.7)[0]
        np.testing.assert_allclose(new['x'][5:7],0.,atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(new['P'][5:7,5:7]-old_cov).min(),-1e-12)

    def test_guard_covers_hidden_circular_body_and_current_ellipse(self):
        m,t,old=self.seed()
        for j in range(1,8):m.update([self.bad([1.25,.4])],t+j*.1)
        new=m.snapshot(t+.7)[0];g=new['nominal_body_guard'];center=np.array(g['center'])
        angle=np.linspace(0,2*np.pi,1000);body=np.array([1.25,.4])+.2*np.c_[np.cos(angle),np.sin(angle)]
        self.assertLessEqual(np.linalg.norm(body-center,axis=1).max(),g['radius']+1e-12)
        self.assertGreaterEqual(g['radius'],max(new['raw_a'],new['raw_b']))

    def test_genuine_reacquisition_can_restore_circle(self):
        m,t,old=self.seed()
        for j in range(1,8):m.update([self.bad([1.25,.4])],t+j*.1)
        e,_=observation([1.25,.4]);m.update([e],t+.8);new=m.snapshot(t+.8)[0]
        self.assertEqual(new['observation_kind'],'circle');self.assertNotIn('reacquisition_radius_bound',new)

    def test_opt_in_configuration_is_exclusive(self):
        with self.assertRaises(ValueError):inline.DynamicEllipseTracker(circle_motion_reacquisition=True)

    def test_small_spurious_circle_does_not_erase_inferred_body_bound(self):
        m,t,old=self.seed()
        for j in range(1,8):m.update([self.bad([1.25,.4])],t+j*.1)
        e=self.bad([1.25,.4]);e.circle_candidate=dict(accepted=True,center=[1.25,.4],radius=.03,enclosure_radius=.06)
        m.update([e],t+.8);new=m.snapshot(t+.8)[0]
        self.assertEqual(new['observation_kind'],'mvee');self.assertIn('nominal_body_guard',new)

    def test_profile_keeps_hard_model_and_marks_soft_trigger_separately(self):
        from cbf_eight_full_run import circle_consistency_profile,one_shot_profile,outbound_update_profile,geometry_reacquisition_profile,verify_parameters
        from pathlib import Path
        P=Path(__file__).resolve().parents[2]
        old=outbound_update_profile(one_shot_profile(circle_consistency_profile()));new=geometry_reacquisition_profile(old)
        self.assertEqual(new['scene_fingerprint'],old['scene_fingerprint']);self.assertEqual(new['effective_model']['margin'],.12)
        self.assertEqual(new['required_parameters']['/cbf/mpc/spatial_activation_threshold'],.04)
        self.assertEqual(old['required_parameters']['/cbf/mpc/spatial_activation_threshold'],.06)
        params=dict(new['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])


if __name__=='__main__':unittest.main()
