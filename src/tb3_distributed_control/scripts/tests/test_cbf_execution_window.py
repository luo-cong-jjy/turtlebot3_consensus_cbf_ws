"""Empirical response integration and conditional full-window replacement."""
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

P=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(P/'scripts'),str(P/'scripts/tests'),str(P/'纯仿真代码')]
from cbf_execution_response import wheel_transition,execution_rollout,execution_step,wheel_targets
from cbf_full_window_backup import full_window_backup
from mpc_dcbf_cached_solver import CachedMPCProblem,MPCSolverManager,barrier_values,safety_residuals
from test_cbf_full_window_backup import inputs


class ExecutionResponseTests(unittest.TestCase):
    def test_wheel_integral_matches_small_step_reference(self):
        w=np.array([[.22,.1],[-.1,.08],[.01,.2]])
        target=np.array([[-.2,.12],[.16,-.12],[.04,.23]])
        duration=.1;tau=.06;rate=.4
        actual,integral=wheel_transition(w,target,duration,tau,rate)
        reference=w.copy();distance=np.zeros_like(w);dt=1e-5
        for _ in range(round(duration/dt)):
            new=reference+np.clip((target-reference)/tau,-rate,rate)*dt
            distance+=(reference+new)*dt/2;reference=new
        np.testing.assert_allclose(actual,reference,atol=3e-6)
        np.testing.assert_allclose(integral,distance,atol=1e-6)

    def test_reverse_command_does_not_instantly_reverse_velocity(self):
        cfg=dict(dt=.1)
        p,w=execution_step(np.zeros(3),wheel_targets([.15,0.]),[.15,0.],[-.02,0.],.1,cfg)
        self.assertGreater(p[0],0.);self.assertGreater(w.mean(),0.)

    def test_constant_command_at_equilibrium_has_exact_constant_twist(self):
        config=dict(dt=.1);u=np.array([.15,.6]);state=np.array([0.,0.,.1])
        p,w=execution_step(state,wheel_targets(u),u,u,.1,config)
        expected=state.copy();half=.03;expected[:2]+=.015*np.sinc(half/np.pi)*np.array([np.cos(.1+half),np.sin(.1+half)]);expected[2]+=.06
        np.testing.assert_allclose(p,expected,atol=1e-12)


class ExecutionWindowTests(unittest.TestCase):
    def test_dual_witness_preserves_original_model_and_validates_response(self):
        cfg,x,g,o,p,problem=inputs();cfg.update(execution_aware_window=True,full_window_beam_width=16,full_window_backup_ms=15.)
        with patch('cbf_full_window_backup.time.perf_counter',return_value=1.):
            q,report=full_window_backup(problem,x,g,o,[-.22,.22],p,cfg,3.,p)
        self.assertIsNotNone(q);self.assertEqual(q['seed'],'execution_aware_window')
        self.assertTrue(problem.validate(q,x,o,[-.22,.22],p))
        h=barrier_values(execution_rollout(x,p,p,q['controls'],cfg),o,cfg['margin'])
        self.assertGreaterEqual(h.min(),0.);self.assertGreaterEqual(safety_residuals(h,o,cfg).min(),-2e-6)
        self.assertEqual(cfg['gamma'],.3)

    def test_missing_measured_velocity_cannot_be_replaced_by_command(self):
        cfg,x,g,o,p,problem=inputs();cfg['execution_aware_window']=True
        q,report=full_window_backup(problem,x,g,o,[-.22,.22],p,cfg,time.perf_counter()+1.)
        self.assertIsNone(q);self.assertEqual(report['reason'],'missing_measured_velocity')

    def test_manager_checks_normal_plan_and_preserves_it_when_no_alternative(self):
        cfg,x,g,o,p,problem=inputs();cfg['execution_aware_window']=True
        with patch('cbf_full_window_backup.time.perf_counter',return_value=1.):
            q,_=full_window_backup(problem,x,g,o,[-.22,.22],p,cfg,3.,p)
        q['seed']='normal_tracking';manager=MPCSolverManager(cfg);manager.problems[(1,True)]=CachedMPCProblem(cfg,1,True)
        with patch.object(manager,'_full_backup',return_value=q),patch('cbf_full_window_backup.full_window_backup',return_value=(None,dict(adopted=False,reason='no_full_window_witness'))) as search:
            chosen=manager.select_local(x,g,o,[-.22,.22],p,'tb3',1.,None,None,None,.3,time.perf_counter()+1.,1,measured_velocity=p)
        self.assertEqual(chosen['seed'],'normal_tracking');self.assertIs(search.call_args.kwargs['current_candidate'],q)
        self.assertEqual(manager.last_records['tb3']['full_window_backup']['reason'],'no_full_window_witness')

    def test_feature_protocol_isolated(self):
        from cbf_eight_full_run import (circle_consistency_profile,one_shot_profile,outbound_update_profile,
            corridor_geometry_profile,full_window_backup_profile,peer_braking_profile,execution_window_profile,verify_parameters)
        old=peer_braking_profile(full_window_backup_profile(corridor_geometry_profile(outbound_update_profile(one_shot_profile(circle_consistency_profile())))))
        new=execution_window_profile(old);params=dict(new['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])
        self.assertEqual(old['effective_model'],new['effective_model'])
