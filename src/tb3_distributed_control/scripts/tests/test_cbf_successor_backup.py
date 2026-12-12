from pathlib import Path
import sys
import unittest
import numpy as np
PACKAGE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PACKAGE/'scripts'),str(PACKAGE/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_cached_solver import CachedMPCProblem,rollout,successor_control_witness,first_step_mask,obstacle_batch


def setup(guard):
    cfg=default_config();cfg.update(delta_limit=True,successor_backup_guard=guard)
    problem=CachedMPCProblem.__new__(CachedMPCProblem);problem.config=cfg;problem.dt=.1;problem.constraint_mode='dcbf'
    return cfg,problem


def obstacle(centers):
    return dict(name='actor',center=centers[0],a=.2,b=.2,theta=0.,prediction_centers=centers,
        prediction_axes=np.full((len(centers),2),.2),prediction_angles=np.zeros(len(centers)))


def candidate(state,u):
    u=np.asarray(u,float);return dict(controls=u,states=rollout(state,u,.1),plan_controls=np.zeros_like(u))


class SuccessorBackupTests(unittest.TestCase):
    def test_disabled_default_preserves_first_step_acceptance(self):
        self.assertFalse(default_config()['successor_backup_guard'])
        cfg,p=setup(False);s=np.zeros(3);o=obstacle([[.42,0],[.412,0],[.38,0]])
        self.assertTrue(p.validate(candidate(s,[[.22,0]]),s,[o],[-.22,.22],np.array([.22,0]),one_step=True))

    def test_guard_rejects_a_valid_first_step_with_no_successor(self):
        cfg,p=setup(True);s=np.zeros(3);o=obstacle([[.42,0],[.412,0],[.38,0]])
        c=candidate(s,[[.22,0]])
        self.assertFalse(p.validate(c,s,[o],[-.22,.22],np.array([.22,0]),one_step=True))
        self.assertNotIn('successor_witness',c)

    def test_accepted_witness_replays_original_second_stage_and_increments(self):
        cfg,p=setup(True);s=np.zeros(3);o=obstacle([[1.,0],[1.,0],[1.,0]])
        c=candidate(s,[[.16,.1]])
        self.assertTrue(p.validate(c,s,[o],[-.22,.22],np.array([.16,.1]),one_step=True))
        w=c['successor_witness'];valid,positions,angles=first_step_mask(c['states'][1],np.array([w['control']]),[o],[-.22,.22],c['controls'][0],cfg,obstacle_batch([o],3,cfg['gamma']),1)
        self.assertTrue(valid[0]);np.testing.assert_allclose(w['state'],np.r_[positions[0],angles[0]])

    def test_reverse_commands_and_exact_input_edges_are_retained(self):
        cfg,p=setup(True);w=successor_control_witness(np.zeros(3),np.array([-.22,2.84]),[],[-.22,.22],cfg)
        self.assertIsNotNone(w);u=np.array(w['control']);self.assertTrue(np.all(np.abs(u-[-.22,2.84])<=[.06+1e-12,.5+1e-12]))
        self.assertGreaterEqual(u[0],-.22);self.assertLessEqual(abs(u[1]),2.84)

    def test_full_window_validation_does_not_change(self):
        s=np.zeros(3);o=obstacle([[1.,0],[1.,0],[1.,0]])
        a=setup(False)[1];b=setup(True)[1];c=candidate(s,[[.12,0],[.12,0]])
        self.assertEqual(a.validate(c,s,[o],[-.22,.22],np.array([.12,0])),b.validate(c,s,[o],[-.22,.22],np.array([.12,0])))

    def test_guard_never_relaxes_an_invalid_first_command(self):
        cfg,p=setup(True);s=np.zeros(3)
        self.assertFalse(p.validate(candidate(s,[[.22,0]]),s,[],[-.22,.22],np.array([0.,0.]),one_step=True))
