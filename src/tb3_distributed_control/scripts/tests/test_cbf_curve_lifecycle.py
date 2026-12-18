"""Curved task speed, stale focus, valid help requests and signed rollouts."""
import copy,sys,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_curve_lifecycle import motion_qualification,corridor_section_offsets,focus_transition
from mpc_dcbf_curve_reference import evaluate
from mpc_dcbf_cached_solver import (continuous_guidance,formation_intent_guidance,rollout,
    make_validation_problem,ellipse_section_offsets)


def fixture():
    c=default_config();c.update(curved_reference=True,curved_lifecycle=True,spatial_pass=True,
        execution_backup=True,spatial_focus_by_risk=True,spatial_predictive_return=True,
        spatial_section_candidates=True,spatial_activation_threshold=.06,
        spatial_activation_preview_seconds=2.,spatial_activation_metric='euclidean',
        spatial_prefix_retention=True,spatial_shift_durations=[2.,3.,4.],delta_limit=True,
        formation_intent_support=True,robot_id=0)
    x=np.zeros(3);g=np.zeros((11,3));g[:,0]=np.arange(11)*.015
    m=dict(progress_previous=np.array([.15,0.]),progress_bounds=[-.22,.22],intent_sequence=1)
    return c,x,g,m


class CurveLifecycleTests(unittest.TestCase):
    def test_slow_nominal_motion_qualifies_but_waiting_does_not(self):
        dt=.1;t=np.arange(81)*dt;g=np.c_[.06*t,np.zeros(len(t))]
        u=np.zeros((2,80,2));u[0,:,0]=.06
        mask,detail=motion_qualification(u,g,dt)
        np.testing.assert_array_equal(mask,[True,False])
        self.assertAlmostEqual(detail['nominal_relative_floor_min'],.045)
        self.assertFalse(motion_qualification(u[1],np.zeros_like(g),dt)[0][0])

    def test_rotating_normal_far_intersection_does_not_request_crossing_far_obstacle(self):
        p=np.array([[0.,0.]]);center=np.array([[0.,3.]]);axes=np.full((1,2),.3)
        c=np.ones(1);s=np.zeros(1);normal=np.array([0.,1.])
        self.assertAlmostEqual(ellipse_section_offsets(p,center,axes,c,s,normal)['positive'],3.3)
        self.assertEqual(corridor_section_offsets(p,center,axes,c,s,normal,.1)['positive'],0.)
        self.assertAlmostEqual(corridor_section_offsets(p,center,axes,c,s,normal,3.)['positive'],3.3)
        center[:]=0.
        self.assertAlmostEqual(corridor_section_offsets(p,center,axes,c,s,normal,0.)['negative'],.3)

    def test_cleared_focus_replaces_for_real_risk_or_enters_checked_return(self):
        old=dict(name='old');gate=dict(threshold=.06,obstacles=[dict(name='old',predicted_min_h=1.,predicted_trigger_distance=1.),dict(name='new',predicted_min_h=.01,predicted_trigger_distance=.01)])
        self.assertEqual(focus_transition(old,gate)[:2],('new',False))
        gate['obstacles'].pop();self.assertEqual(focus_transition(old,gate)[:2],(None,True))
        gate['obstacles'][0]['predicted_trigger_distance']=.08
        self.assertEqual(focus_transition(old,gate)[:2],(None,False))

    def test_reverse_curve_is_executable_under_original_dynamics_and_increment_bounds(self):
        c,x,g,m=fixture();x[2]=np.pi;previous=np.array([-.06,0.]);t=np.arange(81)*.1
        targets=np.c_[.06*t,np.zeros(81)];z=np.zeros(1)
        states,u=evaluate(x,previous,targets,np.tile([-10.,0.],(81,1)),np.zeros(81),0.,z,
            np.array([6.]),z,z,z,np.array([True]),[-.22,.22],c,80)
        self.assertTrue(np.all(u[0,:,0]<0));np.testing.assert_allclose(states[0],rollout(x,u[0],.1),atol=1e-12)
        delta=np.diff(np.vstack((previous,u[0])),axis=0)
        self.assertTrue(np.all(abs(delta)<=np.array([.06,.5])+1e-12))
        self.assertLess(np.linalg.norm(states[0,:,:2]-targets,axis=1).max(),.025)
        self.assertTrue(make_validation_problem(c).validate(dict(states=states[0,:11],controls=u[0,:10],plan_controls=np.zeros((10,2))),x,[],[-.22,.22],previous))

    def test_unsafe_external_reference_is_withdrawn_without_removing_hard_obstacles(self):
        c,x,g,m=fixture();ext=dict(name='occupied',center=np.zeros(2),a=2.,b=2.,theta=0.)
        peer=dict(name='peer_1',peer=True,center=np.array([5.,0.]),a=.16,b=.16,theta=0.,coordination_stamp=10.)
        obs=[ext,peer];before=copy.deepcopy(obs)
        m.update(spatial_selected=dict(name='occupied',start=0.,duration=4.,y0=0.,dy0=0.,target=.5,returning=False,side=1),spatial_activation_active=True)
        continuous_guidance(x,g,obs,c,m)
        self.assertFalse(m['spatial_request_valid']);self.assertNotIn('spatial_selected',m)
        self.assertEqual(m['intent_proposal'][6],0.)
        for a,b in zip(obs,before):np.testing.assert_array_equal(a['center'],b['center'])
        self.assertEqual(len(obs),2)

    def test_fresh_external_safe_request_can_seek_peer_space_without_claiming_execution(self):
        c,x,g,m=fixture()
        ext=dict(name='external',center=np.array([.5,0.]),a=.10,b=.10,theta=0.)
        peer=dict(name='peer_1',peer=True,center=x[:2].copy(),a=.16,b=.16,theta=0.,coordination_stamp=10.)
        continuous_guidance(x,g,[ext,peer],c,m)
        self.assertEqual(m['spatial_summary']['mode'],'request_peer_space')
        self.assertTrue(m['spatial_request_valid']);self.assertEqual(m['intent_proposal'][6],1.)
        self.assertFalse(m['spatial_summary']['request_qualification']['execution_promise'])
        self.assertFalse(m['intent_summary'].get('adopted_reference',False))

    def test_invalid_own_request_cannot_be_recreated_by_formation_layer(self):
        c,x,g,m=fixture();m.update(spatial_activation_active=True,spatial_request_valid=False,
            spatial_time=2.,spatial_selected=dict(returning=False,start=0.,duration=4.,y0=0.,dy0=0.,target=2.))
        obs=[dict(name='peer_1',peer=True,center=np.array([5.,0.]),a=.16,b=.16,theta=0.,coordination_stamp=10.)]
        formation_intent_guidance(x,g,obs,c,m,(np.zeros((10,2)),0.))
        self.assertEqual(m['intent_proposal'][6],0.);self.assertEqual(m['intent_proposal'][11],0.)


if __name__=='__main__':unittest.main()
