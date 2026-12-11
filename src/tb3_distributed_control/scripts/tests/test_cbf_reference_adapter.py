"""Independent NLP structure, scalar cost and common physical-model checks."""
from pathlib import Path
import sys
import time
import unittest
import numpy as np
P=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_cached_solver import (make_mpc_problem,make_validation_problem,CachedMPCProblem,
                                    rollout,current_worker_candidate)
from mpc_dcbf_reference_adapter import ReferenceMPCDCBFProblem,reference_objective,physical_velocity_transport


def config(**kwargs):
    cfg=default_config();cfg.update(control_core='reference_mpc_dcbf',suppress_guidance=True,
                                   delta_limit=True,horizon=3,execution_backup=True)
    cfg.update(kwargs);return cfg


class ReferenceAdapterTests(unittest.TestCase):
    def test_factory_is_separate_and_has_only_state_and_control_variables(self):
        p=make_mpc_problem(config(horizon=10),1,True)
        self.assertIsInstance(p,ReferenceMPCDCBFProblem)
        self.assertEqual(p.opti.nx,53)
        self.assertFalse(hasattr(p,'r'));self.assertFalse(hasattr(p,'q'))
        old=make_mpc_problem(dict(config(horizon=10),control_core='integrated'),1,True)
        self.assertIsInstance(old,CachedMPCProblem);self.assertEqual(old.opti.nx,95)
        self.assertEqual(len(p.dual_shift),p.opti.ng)
        self.assertTrue(np.all((p.dual_shift>=0)&(p.dual_shift<p.opti.ng)))

    def test_symbolic_objective_matches_independent_reference_weight_formula(self):
        p=ReferenceMPCDCBFProblem(config(),0,True);rng=np.random.default_rng(4)
        x=rng.normal(size=(4,3));u=rng.normal(size=(3,2));g=rng.normal(size=(4,3))
        expected=0.
        for j in range(3):
            e=x[j+1]-g[j+1]
            expected+=.1*((1+.05*j)*(e[0]**2+e[1]**2)+(.02+.005*j)*e[2]**2)+.1*u[j,0]**2+.02*u[j,1]**2
        e=x[-1]-g[-1];expected+=5*(e[0]**2+e[1]**2)+.1*e[2]**2
        self.assertAlmostEqual(float(p.cost_function(x,u,g)),expected,places=11)
        self.assertAlmostEqual(reference_objective(x,u,g),expected,places=11)
        candidate=dict(states=x,controls=u,plan_controls=np.full((3,2),1e6))
        self.assertAlmostEqual(p.candidate_cost(candidate,g,[0,0],None,[]),expected,places=11)

    def test_common_validator_equivalence_with_derived_transport_not_optimized_plan(self):
        cfg=config();direct=make_validation_problem(cfg)
        original=make_validation_problem(dict(cfg,control_core='integrated'))
        rng=np.random.default_rng(5)
        for _ in range(25):
            u=np.cumsum(rng.uniform([-.04,-.3],[.04,.3],(3,2)),axis=0)
            x=rollout(np.zeros(3),u,.1);transport=physical_velocity_transport(x,u)
            obstacle=dict(name='far',center=np.array([1.,.2]),a=.2,b=.15,theta=.3)
            a=dict(controls=u.copy(),states=x.copy(),plan_controls=transport.copy())
            b=dict(controls=u.copy(),states=x.copy(),plan_controls=transport.copy())
            self.assertEqual(direct.validate(a,np.zeros(3),[obstacle],[-.22,.22],np.zeros(2)),
                             original.validate(b,np.zeros(3),[obstacle],[-.22,.22],np.zeros(2)))
        a=dict(controls=np.array([[.23,0.]]),states=rollout(np.zeros(3),np.array([[.23,0.]]),.1))
        self.assertFalse(direct.validate(a,np.zeros(3),[],[-.22,.22],np.zeros(2),one_step=True))

    def test_no_obstacle_solve_and_terminal_constraint_are_validated(self):
        cfg=config();p=ReferenceMPCDCBFProblem(cfg,1,True)
        goals=np.zeros((4,3));goals[:,0]=.012*np.arange(4)
        obs=[dict(name='far',center=np.array([10.,0]),a=.2,b=.2,theta=0.)]
        result=p.solve(np.zeros(3),goals,obs,[-.22,.22],np.zeros(2),np.zeros((3,2)))
        self.assertTrue(p.validate(result,np.zeros(3),obs,[-.22,.22],np.zeros(2)))
        self.assertFalse(result['has_auxiliary_plan'])
        np.testing.assert_allclose(result['plan_controls'],physical_velocity_transport(result['states'],result['controls']))
        bad=[dict(obs[0],prediction_centers=np.array([[10.,0],[10.,0],[10.,0],result['states'][-1,:2]]))]
        self.assertFalse(p.validate(result,np.zeros(3),bad,[-.22,.22],np.zeros(2)))

    def test_guidance_and_unknown_factory_modes_are_rejected(self):
        for key in ['spatial_pass','formation_intent_support','prediction_risk']:
            with self.assertRaises(ValueError):ReferenceMPCDCBFProblem(config(**{key:True}),0,True)
        with self.assertRaises(ValueError):make_mpc_problem(config(control_core='unknown'),0,True)

    def test_delayed_candidate_uses_current_state_and_original_increment_bound(self):
        cfg=config();p=make_validation_problem(cfg);u=np.tile([.1,0.],(3,1))
        msg=dict(sequence=1,stamp=1.,application_stamp=1.1,
                 solution=dict(controls=u,plan_controls=u.copy()))
        state=np.array([.1,0.,0.]);candidate,reason=current_worker_candidate(p,msg,1.1,state,[],[-.22,.22],np.array([.1,0.]),.3)
        self.assertEqual(reason,'accepted');np.testing.assert_array_equal(candidate['states'][0],state)
        candidate,reason=current_worker_candidate(p,msg,1.1,state,[],[-.22,.22],np.array([-.2,0.]),.3)
        self.assertIsNone(candidate)
