import sys,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_curve_reference import extend_targets,evaluate
from mpc_dcbf_cached_solver import progress_targets,rollout,CachedMPCProblem,continuous_guidance
from test_cbf_spatial_pass import inputs


class CurveReferenceTests(unittest.TestCase):
    def test_soft_extension_preserves_original_hard_nodes_and_curvature(self):
        t=np.arange(81)*.1;p=np.c_[2*np.sin(.06*t),2*(1-np.cos(.06*t))]
        goals=np.c_[p[:11],np.zeros(11)];before=goals.copy();actual=extend_targets(goals,t,.1)
        np.testing.assert_array_equal(actual[:11],p[:11]);np.testing.assert_array_equal(goals,before)
        np.testing.assert_allclose(actual,p,atol=2e-5)
        self.assertGreater(abs(actual[-1,1]-progress_targets(goals,t,.1)[-1,1]),.1)

    def test_straight_extension_keeps_existing_behavior(self):
        goals=np.c_[np.arange(11)*.015,np.ones(11)*.3,np.zeros(11)];times=np.arange(81)*.1
        np.testing.assert_allclose(extend_targets(goals,times,.1),progress_targets(goals,times,.1),atol=1e-12)

    def test_curved_candidate_tracks_with_original_dynamics_and_bounds(self):
        c=default_config();c.update(curved_reference=True,delta_limit=True)
        t=np.arange(81)*.1;targets=np.c_[2*np.sin(.06*t),2*(1-np.cos(.06*t))]
        initial=np.zeros(3);previous=np.array([.12,0.]);z=np.array([0.])
        xs,us=evaluate(initial,previous,targets,np.tile([-10.,0.],(81,1)),np.zeros(81),0.,z,np.array([6.]),z,z,z,np.array([True]),[-.22,.22],c,80)
        np.testing.assert_allclose(xs[0],rollout(initial,us[0],.1),atol=1e-12)
        self.assertLess(np.linalg.norm(xs[0,:,:2]-targets,axis=1).max(),.025)
        self.assertLessEqual(abs(us[:,:,0]).max(),.22);self.assertLessEqual(abs(us[:,:,1]).max(),2.84)
        delta=np.diff(np.vstack((previous,us[0])),axis=0)
        self.assertTrue(np.all(abs(delta)<np.array([.06,.5])+1e-12))

    def test_opt_in_guidance_keeps_goals_and_original_prefix_validation(self):
        c,x,g,obs,memory=inputs();c.update(curved_reference=True,spatial_compiled_rollout=True)
        t=np.arange(11)*.1;g[:,0]=.4+2*np.sin(.075*t);g[:,1]=2*(1-np.cos(.075*t));before=g.copy()
        # Place a stationary occupied envelope on the curved nominal route.
        obs[0]['center']=np.array([1.15,.1]);obs[0]['prediction_centers']=np.tile([1.15,.1],(11,1))
        obs[0]['guidance_motion']['models'][0].update(position=[1.15,.1],velocity=[0.,0.])
        continuous_guidance(x,g,obs,c,memory)
        np.testing.assert_array_equal(g,before)
        self.assertIn('progress_plan',memory)
        self.assertTrue(CachedMPCProblem(c,1,False).validate(memory['progress_plan'],x,obs,[-.22,.22],memory['progress_previous']))
