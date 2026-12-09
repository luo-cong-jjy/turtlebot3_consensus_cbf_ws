import copy,unittest
import numpy as np
from test_cbf_spatial_pass import inputs
from audit_cbf_closed_gate_returns import bank,selection,context_durations


def snapshot(center):
    cfg,x,g,obs,m=inputs();cfg.update(spatial_predictive_return=True,delta_limit=True)
    x[:]=[.4,.4,0.];g[:,0]=.4+.015*np.arange(11);old=obs[0]['center'].copy();shift=np.array(center)-old
    obs[0]['center']+=shift;obs[0]['prediction_centers']+=shift
    obs[0]['guidance_motion']['models'][0]['position']=list(center)
    return dict(config=cfg,state=x.tolist(),previous=[.15,0.],goals=g.tolist(),obstacles=obs,bounds=[-.22,.22])

class ClosedGateReturnChecks(unittest.TestCase):
    def test_original_numpy_and_native_rollout_agree_and_clear_scene_has_witness(self):
        s=snapshot([100.,100.]);a=bank(s,'actor',native=False);b=bank(s,'actor',native=True)
        np.testing.assert_allclose(a['states'],b['states'],atol=2e-12,rtol=0)
        np.testing.assert_allclose(a['controls'],b['controls'],atol=2e-12,rtol=0)
        self.assertEqual(a['model_qualified_count'],b['model_qualified_count']);self.assertGreater(b['nonnegative_witness_count'],0)
        self.assertEqual([x['duration'] for x in a['candidates']],[3.,4.5,6.])

    def test_external_preview_failure_is_separate_from_motion_failure(self):
        s=snapshot([1.2,0.]);o=s['obstacles'][0];o['a']=1.;o['b']=.3;o['prediction_axes']=np.tile([1.,.3],(11,1));o['prediction_centers']=np.tile([1.2,0.],(11,1));o['guidance_motion']['models'][0]['velocity']=[0.,0.]
        r=bank(s,'actor');self.assertEqual(r['model_qualified_count'],0)
        self.assertTrue(all(not c['screens']['external_preview'] for c in r['candidates']))
        s=snapshot([100.,100.]);s['state'][2]=np.pi;r=bank(s,'actor')
        self.assertTrue(all(not c['screens']['continuous_motion'] for c in r['candidates']))

    def test_source_time_gaps_and_unevaluated_left_edge_are_unknown(self):
        p=[dict(time=3.95,source_sequence=1,kind='closed'),dict(time=4.05,source_sequence=2,kind='closed',model_qualified_count=1),dict(time=4.15,source_sequence=3,kind='closed',model_qualified_count=0),dict(time=39.05,source_sequence=4,kind='other')]
        d=context_durations(p);self.assertAlmostEqual(sum(d.values()),35.)
        self.assertAlmostEqual(d['unresolved_window_edge'],.05);self.assertAlmostEqual(d['closed_with_witness'],.1)
        self.assertEqual(d['closed_without_witness'],0.)

    def test_subject_requires_fresh_outbound_closed_gate(self):
        r=dict(spatial_pass=dict(mode='side_shift_hold',return_gate=dict(eligible=False),return_candidates=0),intent_proposal=[1,1,10,0,0,0,1,9,3,0,0,.4],formation_intent=dict(stamp=10.))
        self.assertEqual(selection(r),'closed')
        q=copy.deepcopy(r);q['spatial_timeout_carry']={'used':True};self.assertEqual(selection(q),'budget_or_carry')
        q=copy.deepcopy(r);q['formation_intent']['stamp']=11;self.assertEqual(selection(q),'missing_or_stale_proposal')
        q=copy.deepcopy(r);q['spatial_pass']['return_gate']['eligible']=True;q['spatial_pass']['return_candidates']=3;q['intent_proposal'][6]=2
        self.assertEqual(selection(q),'open_control')

if __name__=='__main__':unittest.main()
