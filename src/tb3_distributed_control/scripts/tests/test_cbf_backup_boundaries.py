"""Boundary proposals must retain the original mask, model and scope."""
import time
import unittest
from pathlib import Path
import sys
from unittest.mock import Mock
import numpy as np
PACKAGE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PACKAGE/'scripts'),str(PACKAGE/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_cached_solver import (backup_control_choices,first_step_mask,rollout,
                                    CachedMPCProblem,MPCSolverManager)


def fixture(enabled=True):
    cfg=default_config();cfg.update(horizon=3,delta_limit=True,backup_increment_boundaries=enabled)
    previous=np.array([.20625,0.]);state=np.zeros(3);bounds=[-.22,.22]
    corner=np.array([previous[0]-cfg['delta_v'],-cfg['delta_w']])
    position=rollout(state,corner[None,:],cfg['dt'])[1,:2]
    initial=np.array([.5,.1]);radius=.2
    h0=np.linalg.norm(initial)-radius-cfg['margin']
    required=radius+cfg['margin']+(1-cfg['gamma'])*h0+1e-4
    next_center=position+[np.sqrt(required**2-.1**2),.1]
    obstacle=dict(name='synthetic',center=initial,a=radius,b=radius,theta=0.,
                  prediction_centers=np.array([initial,next_center,[0.,0.],[0.,0.]]))
    goals=np.zeros((4,3));guess=np.tile(previous,(3,1));plan=np.zeros((3,2))
    problem=CachedMPCProblem.__new__(CachedMPCProblem)
    problem.config=cfg;problem.dt=cfg['dt'];problem.constraint_mode='dcbf'
    return cfg,state,previous,bounds,[obstacle],goals,guess,plan,problem


class BackupBoundaryTests(unittest.TestCase):
    def test_successor_guard_covers_a_narrow_usable_part_of_an_increment_edge(self):
        cfg,state,previous,bounds,_,goals,guess,plan,problem=fixture()
        cfg['successor_backup_guard']=True;previous=np.array([-.0275,1.5975])
        guess=np.tile(previous,(3,1));original_validate=problem.validate
        def narrow_successor(candidate,*args,**kwargs):
            v,w=candidate['controls'][0]
            return .008<v<.009 and abs(w-2.0975)<1e-12 and original_validate(candidate,*args,**kwargs)
        problem.validate=Mock(side_effect=narrow_successor)
        result,checked,_=MPCSolverManager(cfg)._screen_backup(problem,state,goals,[],bounds,
            previous,plan,guess,(np.zeros((3,2)),0.),time.perf_counter()+1.)
        self.assertIsNotNone(result);self.assertGreater(checked,1092)
        self.assertGreater(result['controls'][0,0],.008);self.assertLess(result['controls'][0,0],.009)

    def test_edges_are_tried_when_old_first_steps_have_no_usable_successor(self):
        cfg,state,previous,bounds,_,goals,guess,plan,problem=fixture()
        # Isolate final adoption (e.g. successor rejection): first-step masks
        # are nonempty, but only the actual increment boundary is adoptable.
        original_validate=problem.validate
        target=previous[0]-cfg['delta_v']
        def final_veto(candidate,*args,**kwargs):
            return (abs(candidate['controls'][0,0]-target)<1e-12
                and original_validate(candidate,*args,**kwargs))
        problem.validate=Mock(side_effect=final_veto)
        result,checked,_=MPCSolverManager(cfg)._screen_backup(problem,state,goals,[],bounds,
            previous,plan,guess,(np.zeros((3,2)),0.),time.perf_counter()+1.)
        self.assertIsNotNone(result);self.assertGreater(checked,1092)
        self.assertAlmostEqual(result['controls'][0,0],target)

    def test_disabled_set_is_exactly_original_grid_in_original_order(self):
        cfg=default_config();previous=np.array([.2,.3]);guess=np.array([.1,.2])
        v,w=np.meshgrid(np.linspace(-.22,.22,33),np.linspace(-cfg['omega_max'],cfg['omega_max'],33))
        old=np.vstack(([guess,previous,np.zeros(2)],np.column_stack((v.ravel(),w.ravel()))))
        np.testing.assert_array_equal(backup_control_choices(guess,previous,[-.22,.22],cfg),old)
        self.assertEqual(len(old),1092)

    def test_added_edges_respect_strict_input_increment_intersection(self):
        cfg,state,previous,bounds,_,_,guess,_,_=fixture()
        choices=backup_control_choices(guess[0],previous,bounds,cfg)
        extra=choices[1092:]
        lower=np.maximum([bounds[0],-cfg['omega_max']],previous-[cfg['delta_v'],cfg['delta_w']])
        upper=np.minimum([bounds[1],cfg['omega_max']],previous+[cfg['delta_v'],cfg['delta_w']])
        self.assertTrue(np.all(extra>=lower) and np.all(extra<=upper))
        for v in (lower[0],upper[0]):
            for w in (lower[1],upper[1]):self.assertTrue(np.any(np.all(extra==[v,w],axis=1)))
        self.assertLessEqual(len(extra),132)

    def test_old_grid_miss_is_repaired_but_never_claimed_full_window(self):
        cfg,state,previous,bounds,obs,goals,guess,plan,problem=fixture()
        guide=(np.zeros((3,2)),0.)
        old=backup_control_choices(guess[0],previous,bounds,cfg,include_boundaries=False)
        self.assertFalse(first_step_mask(state,old,obs,bounds,previous,cfg)[0].any())
        result,checked,valid=MPCSolverManager(cfg)._screen_backup(problem,state,goals,obs,bounds,
            previous,plan,guess,guide,time.perf_counter()+1.)
        self.assertIsNotNone(result);self.assertGreater(checked,1092);self.assertGreater(valid,0)
        self.assertEqual(result['validated_steps'],1)
        self.assertTrue(problem.validate(result,state,obs,bounds,previous,one_step=True))
        self.assertFalse(problem.validate(result,state,obs,bounds,previous))

    def test_existing_valid_grid_is_not_reordered_or_expanded(self):
        cfg,state,previous,bounds,_,goals,guess,plan,problem=fixture()
        guide=(np.zeros((3,2)),0.)
        on=MPCSolverManager(cfg)._screen_backup(problem,state,goals,[],bounds,previous,plan,guess,guide,time.perf_counter()+1.)
        off=dict(cfg,backup_increment_boundaries=False)
        problem.config=off
        before=MPCSolverManager(off)._screen_backup(problem,state,goals,[],bounds,previous,plan,guess,guide,time.perf_counter()+1.)
        self.assertEqual(on[1:],before[1:]);self.assertEqual(on[1],1092)
        np.testing.assert_array_equal(on[0]['controls'],before[0]['controls'])

    def test_original_validator_still_has_final_veto_and_deadline_still_applies(self):
        cfg,state,previous,bounds,obs,goals,guess,plan,problem=fixture()
        problem.validate=Mock(return_value=False);manager=MPCSolverManager(cfg)
        result,_,valid=manager._screen_backup(problem,state,goals,obs,bounds,previous,plan,guess,
            (np.zeros((3,2)),0.),time.perf_counter()+1.)
        self.assertIsNone(result);self.assertGreater(valid,0);self.assertTrue(problem.validate.called)
        result,checked,valid=manager._screen_backup(problem,state,goals,obs,bounds,previous,plan,guess,
            (np.zeros((3,2)),0.),time.perf_counter()-1.)
        self.assertEqual((result,checked,valid),(None,0,0))
