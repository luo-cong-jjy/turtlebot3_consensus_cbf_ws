"""Smaller support preserves current anchoring and original hard acceptance."""
import copy,unittest,numpy as np
from test_cbf_compact_distance import setup
from mpc_dcbf_minimal_support import support_trials
from mpc_dcbf_cached_solver import formation_intent_guidance


class MinimalSupportTests(unittest.TestCase):
    def test_far_along_request_admits_zero_extra_shift(self):
        c,x,g,p,packet,_=setup(x=.9,target=.5)
        trials=support_trials(x,g,[p],[(0,packet)],np.linspace(0,.5,11),np.ones(11)*.1,np.array([.15,0.]),10.,c)
        self.assertEqual(trials[0][0],0.)
        np.testing.assert_array_equal(trials[0][1],np.zeros(11))
        self.assertEqual(trials[-1][0],1.)

    def test_future_crossing_request_cannot_be_ignored(self):
        c,x,g,p,packet,_=setup(target=.5)
        trials=support_trials(x,g,[p],[(0,packet)],np.linspace(0,.5,11),np.ones(11)*.1,np.array([.15,0.]),10.,c)
        self.assertNotIn(0.,[r[0] for r in trials])
        self.assertEqual(trials[-1][0],1.)

    def test_return_anchor_does_not_jump_from_actual_lateral_pose(self):
        c,x,g,p,packet,_=setup(x=.9,target=.5);x[1]=.1
        before=copy.deepcopy(p)
        trials=support_trials(x,g,[p],[(0,packet)],np.linspace(.1,.5,11),np.zeros(11),np.array([.15,0.]),10.,c)
        self.assertEqual(trials[0][0],0.)
        self.assertAlmostEqual(trials[0][1][0],.1)
        self.assertLess(trials[0][1][-1],.1)
        np.testing.assert_array_equal(p['prediction_centers'],before['prediction_centers'])

    def test_integration_only_adopts_reduced_support_after_original_check(self):
        c,x,g,p,packet,_=setup(x=.6,target=.5)
        c.update(intent_distance_gate=False,intent_minimal_support=True)
        m=dict(progress_previous=np.array([.15,0.]),progress_bounds=[-.22,.22])
        formation_intent_guidance(x,g,[p],c,m,(np.zeros((10,2)),0.))
        summary=m['intent_summary']
        self.assertEqual(summary['minimal_support']['selected_scale'],0.)
        self.assertTrue(summary['candidate_valid'])
        self.assertTrue(summary['adopted_reference'])
        self.assertLess(max(abs(v) for v in summary['requested_displacement']),1e-12)
