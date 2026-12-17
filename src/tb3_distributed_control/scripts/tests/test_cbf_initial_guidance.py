"""Guard against unrelated focus and observer-transient intent amplification."""
import sys,unittest,copy
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_cached_solver import continuous_guidance


def inputs():
    c=default_config();c.update(spatial_pass=True,execution_backup=True,curved_reference=True,
        spatial_focus_by_risk=True,spatial_activation_threshold=.22,spatial_activation_preview_seconds=2.)
    x=np.array([.7,0.,0.]);g=np.zeros((11,3));g[:,0]=.7+.015*np.arange(11)
    def ellipse(name,center,a,b):
        return dict(name=name,center=np.array(center),a=a,b=b,theta=0.,dynamic=False,
            prediction_centers=np.tile(center,(11,1)),prediction_axes=np.tile([a,b],(11,1)))
    obs=[ellipse('below_rectangle',[.89,-1.11],.90,.13),ellipse('front_circle',[1.69,0.],.51,.51)]
    memory=dict(progress_previous=np.array([.15,0.]),progress_bounds=[-.22,.22])
    return c,x,g,obs,memory


class InitialGuidanceTests(unittest.TestCase):
    def test_focus_matches_trigger_not_major_axis_distance_proxy(self):
        c,x,g,obs,m=inputs()
        self.assertLess(np.linalg.norm(x[:2]-obs[0]['center'])-obs[0]['a'],np.linalg.norm(x[:2]-obs[1]['center'])-obs[1]['a'])
        continuous_guidance(x,g,obs,c,m)
        gate=m['spatial_activation_gate'];measure={q['name']:q for q in gate['obstacles']}
        self.assertGreater(measure['below_rectangle']['predicted_min_h'],.22)
        self.assertLessEqual(measure['front_circle']['predicted_min_h'],.22)
        self.assertEqual(m['spatial_focus_selection']['name'],'front_circle')

    def test_unphysical_startup_reference_has_no_active_intent_or_guidance(self):
        c,x,g,obs,m=inputs();c.update(spatial_reference_startup_guard=True,formation_intent_support=True,robot_id=0)
        obs.append(dict(name='peer_1',peer=True,coordination_stamp=10.))
        g[:,0]=.4+.04*np.arange(11);before=g.copy()
        guide,level=continuous_guidance(x,g,obs,c,m)
        self.assertEqual(level,0.);np.testing.assert_array_equal(guide,0.)
        np.testing.assert_array_equal(g,before)
        self.assertNotIn('spatial_selected',m)
        self.assertEqual(m['intent_proposal'][6],0.)
        self.assertEqual(m['intent_summary']['sources'],[])
        self.assertAlmostEqual(m['spatial_summary']['maximum_nominal_speed'],.4)
        self.assertFalse(m.get('spatial_reference_initialized',False))

    def test_startup_needs_three_credible_samples_and_then_stays_initialized(self):
        c,x,g,obs,m=inputs();c['spatial_reference_startup_guard']=True
        for j in range(2):
            continuous_guidance(x,g,obs,c,m)
            self.assertFalse(m.get('spatial_reference_initialized',False))
        bad=g.copy();bad[:,0]=.7+.03*np.arange(11)
        continuous_guidance(x,bad,obs,c,m);self.assertEqual(m['spatial_reference_credible_count'],0)
        for j in range(3):continuous_guidance(x,g,obs,c,m)
        self.assertTrue(m['spatial_reference_initialized'])
        self.assertEqual(m['spatial_focus_selection']['name'],'front_circle')

    def test_disappeared_focus_cannot_broadcast_an_old_outbound_request(self):
        c,x,g,obs,m=inputs();c.update(formation_intent_support=True,robot_id=0)
        obs[1].update(center=np.array([1.5,.52]),a=.2,b=.2,
            prediction_centers=np.tile([1.5,.52],(11,1)),prediction_axes=np.full((11,2),.2))
        peer=dict(obs[1],name='peer_1',peer=True,center=np.array([-3.,-3.]),
            prediction_centers=np.tile([-3.,-3.],(11,1)),coordination_stamp=10.)
        obs.append(peer)
        m.update(spatial_activation_active=True,spatial_selected=dict(name='lost_track',
            returning=False,start=0.,y0=.6,dy0=0.,target=.6,duration=3.,side=1))
        continuous_guidance(x,g,obs,c,m)
        self.assertEqual(m['spatial_summary']['mode'],'nominal_preview_clear')
        self.assertNotIn('spatial_selected',m)
        self.assertEqual(m['intent_proposal'][6],0.)
