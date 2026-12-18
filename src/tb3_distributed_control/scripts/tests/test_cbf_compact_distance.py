"""Distance semantics and noninterfering peer-demand rejection, no Gazebo."""
import sys,unittest,copy
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_cached_solver import spatial_activation_measurement,barrier_values,formation_intent_guidance
from mpc_dcbf_compact_distance import ellipse_exterior_distance,intent_distance_context,intent_request_relevance


def peer(x,y):
    return dict(name='peer_0',peer=True,a=.16,b=.16,theta=0.,center=np.array([x,y]),coordination_stamp=10.,
        prediction_centers=np.tile([x,y],(11,1)))


def setup(x=0.,y=-.47,target=.03):
    c=default_config();c.update(intent_distance_gate=True,intent_support_clearance=.04,
        intent_support_release_hysteresis=.03,intent_support_preview_seconds=2.,formation_intent_support=True,robot_id=1)
    state=np.zeros(3);goals=np.zeros((11,3));goals[:,0]=.015*np.arange(11);p=peer(x,y)
    packet=np.array([1.,1.,10.,x,y,0.,1.,10.,2.,0.,0.,target]);p['formation_intent']=packet
    context=intent_distance_context(state,goals,[p],np.array([.15,0.]),10.,c)
    return c,state,goals,p,packet,context


class CompactDistanceTests(unittest.TestCase):
    def test_exterior_distance_matches_circle_axes_and_independent_projection(self):
        points=np.array([[.5,0],[0.,.5],[0.,0.]])
        np.testing.assert_allclose(ellipse_exterior_distance(points,[.2,.2]),[.3,.3,0.],atol=1e-10)
        point=np.array([2.7,.4]);axes=np.array([2.,1.])
        fit=minimize_scalar(lambda a:np.linalg.norm(point-axes*np.array([np.cos(a),np.sin(a)])),bounds=(0.,np.pi/2),method='bounded',options={'xatol':1e-12})
        self.assertAlmostEqual(float(ellipse_exterior_distance(point,axes)),fit.fun,places=9)
    def test_long_ellipse_soft_trigger_uses_true_gap_without_changing_h(self):
        c=default_config();c.update(spatial_activation_threshold=.1,spatial_activation_preview_seconds=0.)
        state=np.array([4.55,0.,0.]);goals=np.zeros((11,3));goals[:,0]=4.55+.015*np.arange(11)
        o=dict(name='long',center=np.zeros(2),a=2.,b=.1,theta=0.)
        before=barrier_values(state[None],[o],c['margin']).copy()
        old=spatial_activation_measurement(state,goals,[o],c,{})
        new=spatial_activation_measurement(state,goals,[o],dict(c,spatial_activation_metric='euclidean'),{})
        self.assertTrue(old['triggered']);self.assertFalse(new['triggered'])
        self.assertAlmostEqual(new['current_trigger_distance'],.15,places=9)
        np.testing.assert_array_equal(before,barrier_values(state[None],[o],c['margin']))
    def test_nominal_pentagon_neighbor_and_small_request_do_not_pull_receiver(self):
        c,x,g,p,packet,ctx=setup(y=-2*.4*np.sin(np.pi/5))
        r=intent_request_relevance(p,packet,g,ctx,c);self.assertFalse(r['accepted'])
        self.assertGreater(r['actual_motion_min_clearance'],.18)
    def test_same_side_but_large_along_separation_is_not_a_collision(self):
        c,x,g,p,packet,ctx=setup(x=.6,target=.7)
        r=intent_request_relevance(p,packet,g,ctx,c);self.assertFalse(r['accepted'])
        m=dict(progress_previous=np.array([.15,0.]),progress_bounds=[-.22,.22])
        base=(np.zeros((10,2)),0.)
        formation_intent_guidance(x,g,[p],c,m,base)
        self.assertEqual(m['intent_summary']['mode'],'inactive')
        self.assertFalse(m['intent_summary']['distance_gate']['checks'][0]['accepted'])
    def test_request_that_crosses_receiver_and_actual_close_peer_are_retained(self):
        c,x,g,p,packet,ctx=setup(target=.5)
        self.assertTrue(intent_request_relevance(p,packet,g,ctx,c)['accepted'])
        c,x,g,p,packet,ctx=setup(x=.6,target=.03)
        p['center']=np.array([0.,-.29]);p['prediction_centers']=np.tile(p['center'],(11,1))
        ctx=intent_distance_context(x,g,[p],np.array([.15,0.]),10.,c)
        self.assertTrue(intent_request_relevance(p,packet,g,ctx,c)['accepted'])
    def test_rejected_peer_request_does_not_remove_hard_obstacle(self):
        c,x,g,p,packet,ctx=setup(x=.6,target=.7);before=copy.deepcopy(p)
        intent_request_relevance(p,packet,g,ctx,c)
        np.testing.assert_array_equal(p['prediction_centers'],before['prediction_centers'])
        self.assertEqual(p['a'],.16);self.assertEqual(p['b'],.16)
    def test_request_proxy_encloses_anisotropic_original_hard_ellipse(self):
        c,x,g,p,packet,ctx=setup(x=.5,target=.7)
        p.update(a=.3,b=.1,center=np.array([.9,-.47]),prediction_centers=np.tile([.9,-.47],(11,1)))
        ctx=intent_distance_context(x,g,[p],np.array([.15,0.]),10.,c)
        risk=intent_request_relevance(p,packet,g,ctx,c)
        # Original expanded major radius is .3*(1+.12/.1)=.66,
        # larger than max(raw_axis)+margin=.42. Do not miss that demand.
        self.assertTrue(risk['accepted']);self.assertLess(risk['requested_path_circle_gap'],0.)
