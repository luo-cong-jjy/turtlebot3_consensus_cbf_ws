"""Footprint containment, encoded-barrier consistency and partial arc updates."""
import copy,unittest,numpy as np
from test_cbf_circle_observer import inline,observation
from cbf_body_margin import outer_axes,encode_body_margin
from mpc_dcbf_cached_solver import barrier_values


class BodyMarginTests(unittest.TestCase):
    def test_outer_ellipse_contains_minkowski_boundary_over_aspect_ratios(self):
        t=np.linspace(0,2*np.pi,2048);phi=np.linspace(0,2*np.pi,63)
        disk=np.c_[np.cos(phi),np.sin(phi)]
        for a,b in [(1.,.025),(.83,.14),(.5,.4),(.16,.16)]:
            for r in [.01,.12,.3]:
                q=outer_axes([a,b],r);points=np.c_[a*np.cos(t),b*np.sin(t)][:,None]+r*disk[None]
                self.assertLessEqual(float(np.sum((points/q)**2,axis=-1).max()),1+1e-12)
                self.assertAlmostEqual(q[1],b+r)
                self.assertLessEqual(q[0],a*(1+r/b)+1e-12)

    def test_thin_ellipse_is_tighter_without_erasing_body_radius(self):
        a,b,r=.831,.141,.12;q=outer_axes([a,b],r)
        self.assertLess(q[0],a*(1+r/b));self.assertGreater(q[0],a+r)
        self.assertAlmostEqual(q[1],b+r)

    def test_circle_barrier_is_equivalent_and_encoding_is_immutable_idempotent(self):
        o=dict(name='peer',center=np.zeros(2),a=.16,b=.16,theta=.4,prediction_axes=np.tile([.16,.16],(11,1)))
        before=copy.deepcopy(o);cfg=dict(body_margin_encoding='outer_ellipse',margin=0.,body_radius=.12)
        adapted=encode_body_margin([o],cfg);states=np.c_[np.linspace(.3,1.,11),np.zeros((11,2))]
        np.testing.assert_allclose(barrier_values(states,[o],.12),barrier_values(states,adapted,0.),atol=1e-10)
        np.testing.assert_array_equal(o['prediction_axes'],before['prediction_axes'])
        self.assertIs(encode_body_margin(adapted,cfg)[0],adapted[0])

    def test_double_margin_and_invalid_shape_are_rejected(self):
        with self.assertRaises(ValueError):encode_body_margin([],dict(body_margin_encoding='outer_ellipse',margin=.12,body_radius=.12))
        with self.assertRaises(ValueError):outer_axes([1.,0.],.12)

    def test_delay_compensation_and_snapshot_preserve_single_encoding(self):
        from cbf_mpc_core import default_config
        from mpc_dcbf_cached_solver import delay_compensated_request,solver_input_snapshot
        cfg=default_config();cfg.update(body_margin_encoding='outer_ellipse',body_radius=.12,margin=0.)
        o=dict(name='x',center=np.array([1.,0.]),a=.8,b=.1,theta=0.)
        adapted=encode_body_margin([o],cfg)
        task=dict(state=np.zeros(3),goals=np.zeros((11,3)),obstacles=adapted,stamp=1.)
        shifted=delay_compensated_request(task,[0.,0.],cfg)
        self.assertEqual(shifted['obstacles'][0]['body_margin_encoded'],.12)
        snapshot=solver_input_snapshot(np.zeros(3),np.zeros((11,3)),shifted['obstacles'],[-.22,.22],[0.,0.],cfg)
        self.assertEqual(snapshot['obstacles'][0]['body_margin_encoded'],.12)
        self.assertEqual(encode_body_margin(snapshot['obstacles'],cfg)[0]['a'],shifted['obstacles'][0]['a'])

    def test_protocol_records_zero_extra_margin_but_keeps_point12_body(self):
        from cbf_eight_full_run import circle_consistency_profile,one_shot_profile,outbound_update_profile,corridor_geometry_profile,verify_parameters
        from pathlib import Path
        P=Path(__file__).resolve().parents[2];old=outbound_update_profile(one_shot_profile(circle_consistency_profile()));new=corridor_geometry_profile(old)
        params=dict(new['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])
        self.assertEqual(new['effective_model']['margin'],0.);self.assertEqual(new['effective_model']['body_radius'],.12)
        self.assertEqual(params['/cbf/velocity_bounds'],[-.22,.22])


class PartialCircleTests(unittest.TestCase):
    def seed(self):
        model=inline.DynamicEllipseTracker(geometry_observer='circle',circle_prior_retention=True,
            transport_geometry=True,circle_partial_refit=True)
        for k in range(25):
            t=1.+k*.1;e,_=observation([1+.01*k,.4]);model.update([e],t)
        return model,t

    def short(self,center):
        center=np.array(center);angle=np.arctan2(-center[1],-center[0])+np.linspace(-.3,.3,3)
        points=center+.2*np.c_[np.cos(angle),np.sin(angle)];e=inline.enclosing_ellipse(points)
        e.circle_candidate=inline.circle_observation(points,e,[0.,0.]);e.motion_points=points;e.sensor_origin=np.zeros(2)
        return e

    def test_three_point_arc_reacquires_center_without_wide_completion(self):
        m,t=self.seed()
        for k in range(1,31):
            e=self.short([1.25,.4]);self.assertFalse(e.circle_candidate['accepted']);m.update([e],t+k*.1)
        track=m.snapshot(t+3.)[0]
        self.assertEqual(track['observation_kind'],'circle');self.assertEqual(track['partial_motion_refits'],30)
        self.assertNotIn('nominal_body_guard',track);self.assertLess(m.forecast(track,t+3.)['motion_observation_age'],1e-8)
        np.testing.assert_allclose(track['x'][:2],[1.25,.4],atol=.005)
        self.assertLess(np.linalg.norm(track['x'][5:7]),.01)

    def test_failed_refit_does_not_invent_a_center_update(self):
        m,t=self.seed();e=self.short([1.25,.4]);e.motion_points=np.array([[0.,0.],[3.,0.],[6.,0.]])
        m.update([e],t+.1);track=m.snapshot(t+.1)[0]
        self.assertFalse(track['position_observed']);self.assertNotIn('partial_motion_refits',track)

    def test_partial_and_coarse_reacquisition_are_exclusive(self):
        with self.assertRaises(ValueError):inline.DynamicEllipseTracker(geometry_observer='circle',circle_prior_retention=True,circle_partial_refit=True,circle_motion_reacquisition=True)

    def test_replay_preserves_preassociation_quality_and_private_arc(self):
        from replay_cbf_logged_circle_inputs import fitted_inputs
        e=self.short([1.25,.4]);raw=dict(center=[e.cx,e.cy],a=e.a,b=e.b,theta=e.theta,point_count=e.point_count)
        frame=dict(sensor_origin=[0.,0.],measurements=[dict(base_enclosure=raw,
            center=[1.25,.4],circle_quality=dict(accepted=True,center=[1.25,.4],radius=.2,enclosure_radius=.3),
            association_circle_quality=dict(accepted=False,reason='insufficient_points'),points=e.motion_points.tolist())])
        fit=fitted_inputs(frame)[0]
        self.assertFalse(fit.circle_candidate['accepted']);np.testing.assert_array_equal(fit.motion_points,e.motion_points)
