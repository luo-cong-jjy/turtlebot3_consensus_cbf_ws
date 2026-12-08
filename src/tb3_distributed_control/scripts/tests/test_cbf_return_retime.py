import copy,unittest
import numpy as np
from test_cbf_cohort_return import fixture
from mpc_dcbf_cached_solver import earlier_return_index,cohort_return_reference,sample_formation_intent

class ReturnRetimeChecks(unittest.TestCase):
    def test_selector_requires_qualification_score_and_completion_gain(self):
        old=dict(returning=True,start=0.,duration=6.)
        ds=[dict(returning=True,start=1.,duration=3.),dict(returning=True,start=1.,duration=5.),old]
        self.assertEqual(earlier_return_index(ds,[0,1],[.2,.1,.3],2,1.),0)
        self.assertIsNone(earlier_return_index(ds,[1],[.2,.1,.3],2,1.))
        self.assertIsNone(earlier_return_index(ds,[0],[.4,.1,.3],2,1.))
        self.assertIsNone(earlier_return_index(ds,[0],[.2,.1,.3],2,.4))

    def test_cohort_retime_is_c1_and_preserves_rate_budget(self):
        for side in [1.,-1.]:
            c,x,g,m,t,r=fixture();c['intent_return_retime']=True
            old=dict(returning=True,start=10.,duration=6.,y0=side*.15,dy0=0.,target=0.,side=side,last_outbound=9.)
            m['intent_cohort_curve']=copy.deepcopy(old)
            packet=[1,0,10,0,0,0,2,10,6,old['y0'],0,0]
            expected=sample_formation_intent(packet,np.array([10.5]));s=dict(side=side)
            y,dy=cohort_return_reference(x,g,m['progress_previous'],[],t+.5,c,m,s)
            self.assertTrue(s['phase_cohort']['return_retimed'])
            np.testing.assert_allclose([y[0],dy[0]],[expected[0][0],expected[1][0]],atol=1e-12)
            curve=s['phase_cohort']['curve'];self.assertLessEqual(curve['start']+curve['duration'],15.5)
            self.assertLessEqual(curve['peak_rate'],np.sqrt(.22**2-.12**2)+1e-10)

    def test_local_scope_keeps_cohort_timing(self):
        c,x,g,m,t,r=fixture();c.update(intent_return_retime=True,intent_return_retime_scope='local')
        old=dict(returning=True,start=10.,duration=6.,y0=.15,dy0=0.,target=0.,side=1.,last_outbound=9.)
        m['intent_cohort_curve']=copy.deepcopy(old)
        cohort_return_reference(x,g,m['progress_previous'],[],t+.5,c,m,dict(side=1.))
        self.assertEqual(m['intent_cohort_curve'],old)

    def test_disabled_or_late_return_keeps_original_curve(self):
        for enabled,age in [(False,.5),(True,4.)]:
            c,x,g,m,t,r=fixture();c['intent_return_retime']=enabled
            old=dict(returning=True,start=10.,duration=6.,y0=.15,dy0=0.,target=0.,side=1.,last_outbound=9.)
            m['intent_cohort_curve']=copy.deepcopy(old)
            cohort_return_reference(x,g,m['progress_previous'],[],t+age,c,m,dict(side=1.))
            self.assertEqual(m['intent_cohort_curve'],old)

if __name__=='__main__':unittest.main()
