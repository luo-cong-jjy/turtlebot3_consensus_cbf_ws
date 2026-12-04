import copy,unittest
import numpy as np
from test_cbf_formation_intent import inputs
from mpc_dcbf_cached_solver import (cohort_return_reference,quintic_peak_rate,
    sample_formation_intent,formation_intent_guidance,CachedMPCProblem)


def fixture():
    c,x,g,o,m,b=inputs();g[:,1]=0.;x[1]=.5;m['progress_previous']=np.array([.12,0.])
    g[:,0]=.012*np.arange(11);clock=10.+.1*np.arange(11)
    requests=[(0,np.array([1,1,10,0,0,0,2,10,4.5,.5,0,0.])),
              (3,np.array([1,1,10,0,0,0,1,10,3.,.2,0,.6]))]
    return c,x,g,m,clock,requests


class CohortReturnChecks(unittest.TestCase):
    def test_polynomial_peak_encloses_dense_samples(self):
        for displacement,rate,duration in [(0.6,0.,3.),(-.6,.04,7.),(.1,-.1,3.),(0.,0.,4.)]:
            p=[1,0,0,0,0,0,1,0,duration,0,rate,displacement]
            _,sample=sample_formation_intent(p,np.linspace(0,duration,20001))
            self.assertGreaterEqual(quintic_peak_rate(displacement,rate,duration)+1e-10,abs(sample).max())

    def test_mixed_phase_holds_before_return_and_rate_budget_is_respected(self):
        c,x,g,m,t,r=fixture();s=dict(side=1.)
        y,dy=cohort_return_reference(x,g,m['progress_previous'],r,t,c,m,s)
        curve=s['phase_cohort']['curve'];self.assertFalse(curve['returning'])
        self.assertEqual(curve['target'],.6);self.assertAlmostEqual(y[0],.5)
        self.assertAlmostEqual(dy[0],0.);self.assertLessEqual(curve['peak_rate'],np.sqrt(.22**2-.12**2)+1e-10)

    def test_release_and_new_outward_target_are_c1_at_transition(self):
        c,x,g,m,t,r=fixture();s=dict(side=1.)
        cohort_return_reference(x,g,m['progress_previous'],r,t,c,m,s)
        before=copy.deepcopy(m)
        old_curve=s['phase_cohort']['curve'];p=[1,0,10,0,0,0,1,old_curve['start'],old_curve['duration'],old_curve['y0'],old_curve['dy0'],old_curve['target']]
        expected_y,expected_dy=sample_formation_intent(p,np.array([11.]))
        for requests in ([],[(3,np.array([1,2,11,0,0,0,1,11,3.,.2,0,.8]))]):
            memory=copy.deepcopy(before);summary=dict(side=1.)
            y,dy=cohort_return_reference(x,g,m['progress_previous'],requests,t+1,c,memory,summary)
            self.assertAlmostEqual(y[0],expected_y[0]);self.assertAlmostEqual(dy[0],expected_dy[0])
            self.assertLessEqual(summary['phase_cohort']['curve']['peak_rate'],np.sqrt(.22**2-.12**2)+1e-10)

    def test_decreasing_request_contracts_c1_with_original_rate_budget_on_both_sides(self):
        for side in [1.,-1.]:
            c,x,g,m,t,r=fixture();c['intent_cohort_contraction']=True
            x[1]*=side
            for _,packet in r:packet[9:12]*=side
            summary=dict(side=side)
            cohort_return_reference(x,g,m['progress_previous'],r,t,c,m,summary)
            old=copy.deepcopy(m['intent_cohort_curve'])
            packet=[1,0,10,0,0,0,1,old['start'],old['duration'],old['y0'],old['dy0'],old['target']]
            before=sample_formation_intent(packet,np.array([11.]))
            r[1][1][11]=side*.3;r[1][1][2]=11.
            y,dy=cohort_return_reference(x,g,m['progress_previous'],r,t+1,c,m,summary)
            self.assertTrue(summary['phase_cohort']['contraction']['applied'])
            self.assertAlmostEqual(m['intent_cohort_curve']['target'],side*.3)
            np.testing.assert_allclose([y[0],dy[0]],[before[0][0],before[1][0]],atol=1e-12)
            self.assertLessEqual(m['intent_cohort_curve']['peak_rate'],np.sqrt(.22**2-.12**2)+1e-10)

    def test_contraction_is_opt_in_and_debounced_and_respects_all_outbound_requests(self):
        for enabled,age,other,expected in [(False,1.,False,.6),(True,.4,False,.6),(True,1.,True,.55)]:
            c,x,g,m,t,r=fixture();c['intent_cohort_contraction']=enabled
            cohort_return_reference(x,g,m['progress_previous'],r,t,c,m,dict(side=1.))
            r[1][1][11]=.3
            if other:r.append((4,np.array([1,1,11,0,0,0,1,11,3.,.2,0,.55])))
            cohort_return_reference(x,g,m['progress_previous'],r,t+age,c,m,dict(side=1.))
            self.assertAlmostEqual(m['intent_cohort_curve']['target'],expected)

    def test_single_outbound_without_overlap_keeps_original_reference(self):
        c,x,g,m,t,r=fixture();self.assertIsNone(cohort_return_reference(x,g,m['progress_previous'],r[1:],t,c,m,{}))
        self.assertNotIn('intent_cohort_curve',m)

    def test_coordinated_reference_still_passes_original_unicycle_validator(self):
        c,x,g,o,m,base=inputs();c.update(intent_cohort_return=True,delta_limit=True)
        x[1]+=.5;m['progress_previous']=np.array([.12,0.]);m.update(spatial_activation_active=True,spatial_time=0.,
            spatial_selected=dict(returning=True,start=0.,duration=4.5,y0=.5,dy0=0.,target=0.))
        o[0]['formation_intent']=[1.,7.,10.,0.,0.,0.,1.,10.,3.,.2,0.,.6]
        formation_intent_guidance(x,g,o,c,m,base)
        self.assertEqual(m['intent_summary']['phase_cohort']['mode'],'hold')
        self.assertTrue(m['intent_summary']['adopted_reference'])
        self.assertTrue(CachedMPCProblem(c,1,True).validate(m['progress_plan'],x,o,[-.22,.22],m['progress_previous']))

    def test_return_from_opposite_side_is_not_the_subscribed_outbound_cohort(self):
        c,x,g,o,m,base=inputs();c['intent_cohort_return']=True
        m.update(intent_members=[0],intent_member_sides={0:-1.})
        p=o[0]['formation_intent'];p[6]=2.;p[9]=.5;p[11]=0.
        self.assertIs(formation_intent_guidance(x,g,o,c,m,base),base)
        self.assertEqual(m['intent_summary']['phase_member_mismatches'],[0])
        self.assertEqual(m['intent_members'],[])


if __name__=='__main__':unittest.main()
