"""Selective stopping-path occupancy, current geometry and protocol checks."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(P/'scripts'), str(P/'scripts/tests'), str(P/'纯仿真代码')]
from cbf_peer_braking import adapt_peer_predictions, stopping_tube
from mpc_dcbf_cached_solver import barrier_values, delay_compensated_request, solver_input_snapshot
from cbf_mpc_core import default_config


def setup(distance=.39, speed=.2):
    cfg = default_config()
    cfg.update(peer_braking_prediction=True, margin=0., body_radius=.12, body_margin_encoding='outer_ellipse')
    centers = np.c_[distance + .1 * speed * np.arange(11), np.zeros(11)]
    peer = dict(name='peer_1', peer=True, center=centers[0].copy(), a=.28, b=.28, theta=0.,
                prediction_centers=centers, body_margin_encoded=.12, coordination_stamp=1.)
    return cfg, peer


class PeerBrakingTests(unittest.TestCase):
    def test_prefix_containment_curved_path_and_anisotropic_ellipse(self):
        _, peer = setup()
        t = np.linspace(0., 1., 11)
        peer['prediction_centers'] = np.c_[.39+.2*t, .1*t*t]
        peer['prediction_axes'] = np.c_[.3+.02*t, .28+.01*t]
        peer['prediction_angles'] = t
        peer.update(a=.3, b=.28)
        original = copy.deepcopy(peer)
        out = stopping_tube(peer)
        angles = np.linspace(0, 2*np.pi, 721)
        for j in range(1, 11):
            for k in range(j+1):
                a, b = peer['prediction_axes'][k]
                theta = peer['prediction_angles'][k]
                c, s = np.cos(theta), np.sin(theta)
                points = np.c_[a*np.cos(angles), b*np.sin(angles)] @ np.array([[c,s],[-s,c]])
                points += peer['prediction_centers'][k]
                self.assertLessEqual(np.linalg.norm(points-out['prediction_centers'][j],axis=1).max(),
                                     out['prediction_axes'][j,0]+1e-12)
        np.testing.assert_array_equal(out['prediction_axes'][0],peer['prediction_axes'][0])
        np.testing.assert_array_equal(out['prediction_centers'][0],peer['center'])
        np.testing.assert_array_equal(peer['prediction_centers'],original['prediction_centers'])

    def test_close_following_uses_measured_speed_and_retains_current_h(self):
        cfg, peer = setup(distance=.385)
        out, report = adapt_peer_predictions(np.zeros(3), [.22,0.], [0.,0.], [peer],cfg,{})
        self.assertTrue(report[0]['active'])
        self.assertTrue(out[0]['peer_braking_tube'])
        np.testing.assert_allclose(barrier_values(np.zeros((1,3)),[peer],0.),
                                   barrier_values(np.zeros((1,3)),out,0.))
        self.assertEqual(out[0]['body_margin_encoded'],.12)

    def test_nominal_formation_distance_and_non_following_do_not_trigger(self):
        for distance,speed in [(2*.4*np.sin(np.pi/5),.22),(.39,-.2),(.39,0.),(.20,.2)]:
            cfg, peer=setup(distance,speed)
            out, report=adapt_peer_predictions(np.zeros(3),[.22,0.],[.22,0.],[peer],cfg,{})
            self.assertFalse(report[0]['active'])
            self.assertIs(out[0],peer)

    def test_reverse_following_works_without_prescribing_a_side(self):
        cfg,peer=setup(distance=-.385,speed=-.2)
        out,report=adapt_peer_predictions(np.zeros(3),[-.22,0.],[-.22,0.],[peer],cfg,{})
        self.assertTrue(report[0]['active']);self.assertTrue(out[0]['peer_braking_tube'])

    def test_hysteresis_holds_after_front_stops_then_releases(self):
        cfg,peer=setup(distance=.385);memory={}
        adapt_peer_predictions(np.zeros(3),[.22,0.],[.22,0.],[peer],cfg,memory)
        _,stopped=setup(distance=.33,speed=0.)
        _,report=adapt_peer_predictions(np.zeros(3),[0.,0.],[0.,0.],[stopped],cfg,memory)
        self.assertTrue(report[0]['active']);self.assertTrue(report[0]['held'])
        _,far=setup(distance=.6,speed=.2)
        _,report=adapt_peer_predictions(np.zeros(3),[0.,0.],[0.,0.],[far],cfg,memory)
        self.assertFalse(report[0]['active']);self.assertEqual(memory,{})

    def test_solver_snapshot_and_shift_keep_encoded_future_geometry(self):
        cfg,peer=setup(distance=.385)
        out,_=adapt_peer_predictions(np.zeros(3),[.22,0.],[.22,0.],[peer],cfg,{})
        task=dict(state=np.zeros(3),goals=np.zeros((11,3)),obstacles=out,stamp=1.)
        shifted=delay_compensated_request(task,[.1,0.],cfg)['obstacles'][0]
        np.testing.assert_allclose(shifted['center'],out[0]['prediction_centers'][1])
        self.assertEqual(shifted['body_margin_encoded'],.12)
        snap=solver_input_snapshot(np.zeros(3),np.zeros((11,3)),out,[-.22,.22],[.1,0.],cfg)
        self.assertEqual(snap['obstacles'][0]['peer_braking_source_stamp'],1.)

    def test_profile_flag_distinguishes_new_candidate(self):
        from cbf_eight_full_run import (circle_consistency_profile,one_shot_profile,outbound_update_profile,
            corridor_geometry_profile,full_window_backup_profile,peer_braking_profile,verify_parameters)
        from cbf_eight_capture import experiment_launch_command
        old=full_window_backup_profile(corridor_geometry_profile(outbound_update_profile(one_shot_profile(circle_consistency_profile()))))
        new=peer_braking_profile(old);params=dict(new['required_parameters'])
        params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=new)['passed'])
        self.assertFalse(verify_parameters(params,rule=old)['passed'])
        command=experiment_launch_command(P,'ours',180.,Path('/tmp/not_started'),733,True,True,circle_candidate=True,one_shot_scene=True,outbound_update=True,corridor_geometry=True,full_window_backup=True,peer_braking=True)
        self.assertIn('peer_braking_prediction:=true',command)
