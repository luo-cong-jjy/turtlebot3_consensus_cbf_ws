"""Finite full-path backup: unchanged model, proper gating and acceptance."""
import sys,time,copy,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'scripts/tests'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
from cbf_body_margin import encode_body_margin
from cbf_full_window_backup import full_window_backup
from mpc_dcbf_cached_solver import CachedMPCProblem,MPCSolverManager


def inputs():
    cfg=default_config();cfg.update(delta_limit=True,execution_backup=True,realtime=True,
        body_margin_encoding='outer_ellipse',body_radius=.12,margin=0.,full_window_beam_backup=True)
    x=np.zeros(3);goals=np.zeros((11,3));goals[:,0]=.3+.015*np.arange(11)
    o=dict(name='tracked_1',center=np.array([.6,0.]),a=.26,b=.26,theta=0.,
        prediction_centers=np.c_[.6-.01*np.arange(11),np.zeros(11)])
    obs=encode_body_margin([o],cfg);previous=np.array([.15,0.])
    problem=CachedMPCProblem.__new__(CachedMPCProblem);problem.config=cfg;problem.dt=.1;problem.constraint_mode='dcbf'
    return cfg,x,goals,obs,previous,problem


class FullWindowBackupTests(unittest.TestCase):
    def test_full_witness_is_checked_under_original_bounds_and_decay(self):
        c,x,g,o,p,problem=inputs();original=copy.deepcopy(o)
        with patch('cbf_full_window_backup.time.perf_counter',return_value=1.):
            candidate,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,3.)
        self.assertIsNotNone(candidate);self.assertEqual(candidate['validated_steps'],10)
        self.assertTrue(problem.validate(candidate,x,o,[-.22,.22],p));self.assertTrue(report['unchanged_gamma'])
        np.testing.assert_array_equal(o[0]['prediction_centers'],original[0]['prediction_centers'])
        self.assertEqual(o[0]['a'],original[0]['a']);self.assertNotIn('gamma',o[0])

    def test_budget_exhaustion_never_returns_a_partial_command(self):
        c,x,g,o,p,problem=inputs()
        candidate,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,time.perf_counter()-1.)
        self.assertIsNone(candidate);self.assertEqual(report['reason'],'budget_expired')

    def test_static_peer_and_unsafe_initial_cases_abstain(self):
        for kind in ['static','peer','unsafe']:
            c,x,g,o,p,problem=inputs()
            if kind=='static':o[0]['prediction_centers']=np.tile(o[0]['center'],(11,1))
            if kind=='peer':o[0]['peer']=True
            if kind=='unsafe':x[0]=.5
            candidate,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,time.perf_counter()+1.)
            self.assertIsNone(candidate)

    def test_disabled_feature_preserves_original_path(self):
        c,x,g,o,p,problem=inputs();c['full_window_beam_backup']=False
        candidate,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,time.perf_counter()+1.)
        self.assertIsNone(candidate);self.assertFalse(report['attempted'])

    def test_invalid_goal_never_becomes_a_control_proposal(self):
        c,x,g,o,p,problem=inputs();g[2,0]=float('nan')
        candidate,report=full_window_backup(problem,x,g,o,[-.22,.22],p,c,time.perf_counter()+1.)
        self.assertIsNone(candidate);self.assertEqual(report['reason'],'invalid_input')

    def test_foreground_accepts_full_backup_before_one_step_search(self):
        c,x,g,o,p,_=inputs();manager=MPCSolverManager(c);problem=CachedMPCProblem(c,1,True);manager.problems[(1,True)]=problem
        with patch.object(manager,'_full_backup',return_value=None),patch.object(manager,'_screen_backup',side_effect=AssertionError('full witness must precede one-step search')),patch('cbf_full_window_backup.time.perf_counter',return_value=1.):
            candidate=manager.select_local(x,g,o,[-.22,.22],p,'tb3',2.,None,None,None,.3,3.,1)
        self.assertEqual(candidate['seed'],'full_window_beam_backup');self.assertEqual(candidate['validated_steps'],10)
        self.assertTrue(manager.last_records['tb3']['full_window_backup']['adopted'])

    def test_original_full_candidate_has_priority(self):
        c,x,g,o,p,problem=inputs()
        with patch('cbf_full_window_backup.time.perf_counter',return_value=1.):candidate,_=full_window_backup(problem,x,g,o,[-.22,.22],p,c,3.)
        candidate['seed']='normal_tracking';manager=MPCSolverManager(c);manager.problems[(1,True)]=CachedMPCProblem(c,1,True)
        with patch.object(manager,'_full_backup',return_value=candidate),patch('cbf_full_window_backup.full_window_backup',side_effect=AssertionError('normal full plan must keep priority')):
            result=manager.select_local(x,g,o,[-.22,.22],p,'tb3',2.,None,None,None,.3,time.perf_counter()+1.,1)
        self.assertEqual(result['seed'],'normal_tracking');self.assertFalse(manager.last_records['tb3']['full_window_backup']['attempted'])

    def test_profile_and_entry_are_separate_from_parent(self):
        from cbf_eight_full_run import circle_consistency_profile,one_shot_profile,outbound_update_profile,corridor_geometry_profile,full_window_backup_profile,verify_parameters
        from cbf_eight_capture import experiment_launch_command
        old=corridor_geometry_profile(outbound_update_profile(one_shot_profile(circle_consistency_profile())));new=full_window_backup_profile(old)
        self.assertEqual(old['effective_model'],new['effective_model']);self.assertEqual(old['scene_fingerprint'],new['scene_fingerprint'])
        params=dict(new['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])
        command=experiment_launch_command(P,'ours',180.,Path('/tmp/not_run'),733,True,True,circle_candidate=True,one_shot_scene=True,outbound_update=True,corridor_geometry=True,full_window_backup=True)
        self.assertIn('full_window_backup:=true',command)
