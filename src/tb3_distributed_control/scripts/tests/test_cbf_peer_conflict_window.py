"""Extend measured-response actions to peer conflicts and braking continuation."""
import unittest
import time
from unittest.mock import patch
from pathlib import Path
import numpy as np

from test_cbf_full_window_backup import inputs
from test_cbf_peer_braking_prediction import setup
from cbf_full_window_backup import full_window_backup
from cbf_peer_braking import adapt_peer_predictions
from mpc_dcbf_cached_solver import barrier_values,safety_residuals
from cbf_execution_response import execution_rollout


class PeerConflictTests(unittest.TestCase):
    def test_peer_approach_is_now_eligible_under_original_model(self):
        c,x,g,o,p,problem=inputs()
        c.update(execution_aware_window=True,full_window_backup_ms=15.,full_window_beam_width=16)
        o[0].update(peer=True,name='peer_1')
        q,old=full_window_backup(problem,x,g,o,[-.22,.22],p,c,time.perf_counter()+1.,p)
        self.assertIsNone(q);self.assertEqual(old['reason'],'no_close_moving_external_target')
        c['peer_conflict_window']=True
        with patch('cbf_full_window_backup.time.perf_counter',return_value=1.):
            q,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,3.,p)
        self.assertIsNotNone(q);self.assertEqual(report['focus_type'],'peer')
        self.assertTrue(problem.validate(q,x,o,[-.22,.22],p))
        h=barrier_values(execution_rollout(x,p,p,q['controls'],c),o,c['margin'])
        self.assertGreaterEqual(h.min(),0.);self.assertGreaterEqual(safety_residuals(h,o,c).min(),-2e-6)

    def test_stopped_peer_is_eligible_when_ego_is_closing(self):
        c,x,g,o,p,problem=inputs();c.update(execution_aware_window=True,peer_conflict_window=True)
        o[0].update(peer=True,name='peer_1',prediction_centers=np.tile(o[0]['center'],(11,1)))
        _,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,time.perf_counter()-1.,p)
        self.assertTrue(report['attempted']);self.assertEqual(report['focus'],'peer_1')

    def test_nominal_same_velocity_does_not_trigger_peer_search(self):
        c,x,g,o,p,problem=inputs();c.update(execution_aware_window=True,peer_conflict_window=True)
        d=2*.4*np.sin(np.pi/5)
        o[0].update(peer=True,name='peer_1',a=.28,b=.28,center=np.array([d,0.]),prediction_centers=np.c_[d+.1*p[0]*np.arange(11),np.zeros(11)])
        q,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,time.perf_counter()+1.,p)
        self.assertIsNone(q);self.assertFalse(report['attempted'])

    def test_active_following_probe_is_not_released_just_because_leader_slows(self):
        c,peer=setup(distance=.385);c['peer_conflict_window']=True;mem={}
        adapt_peer_predictions(np.zeros(3),[.22,0.],[.22,0.],[peer],c,mem)
        _,slow=setup(distance=.368,speed=.01)
        _,report=adapt_peer_predictions(np.zeros(3),[.22,0.],[.22,0.],[slow],c,mem)
        self.assertTrue(report[0]['active']);self.assertLess(report[0]['stopping_probe_gap'],.04)
        _,report=adapt_peer_predictions(np.zeros(3),[0.,0.],[0.,0.],[slow],c,mem)
        self.assertFalse(report[0]['active'])

    def test_profile_separate_and_original_hard_model_unchanged(self):
        from cbf_eight_full_run import (circle_consistency_profile,one_shot_profile,outbound_update_profile,
            corridor_geometry_profile,full_window_backup_profile,peer_braking_profile,execution_window_profile,
            peer_conflict_window_profile,verify_parameters)
        old=execution_window_profile(peer_braking_profile(full_window_backup_profile(corridor_geometry_profile(outbound_update_profile(one_shot_profile(circle_consistency_profile()))))))
        new=peer_conflict_window_profile(old);params=dict(new['required_parameters'])
        root=Path(__file__).resolve().parents[2];params['/cbf/world_file']=str(root/'worlds/consensus_obstacle_1.world')
        self.assertEqual(old['effective_model'],new['effective_model'])
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])
