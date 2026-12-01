"""Only advertise an adopted, qualified own request; idle may withdraw it."""
import copy
import unittest
import numpy as np
from test_cbf_formation_intent import inputs
from mpc_dcbf_cached_solver import formation_intent_guidance,qualified_formation_intent,MPCSolverManager


def source(reverse=False):
    c,x,g,o,m,base=inputs();o[0].pop('formation_intent')
    m.update(spatial_activation_active=True,spatial_time=2.,
             spatial_selected=dict(returning=False,start=0.,duration=4.,y0=0.,dy0=0.,target=.5))
    if reverse:x[2]=-np.pi+.1;m['progress_previous']=np.array([-.15,0.])
    formation_intent_guidance(x,g,o,c,m,base)
    assert m['intent_summary']['adopted_reference']
    r=dict(intent_proposal=m['intent_proposal'],formation_intent=m['intent_summary'],
           spatial_pass=dict(mode='side_shift_hold'),input_snapshot=dict(config=c))
    return dict(decision='accepted',record=r)


class QualifiedIntentChecks(unittest.TestCase):
    def test_qualified_own_curve_keeps_original_payload(self):
        s=source();before=copy.deepcopy(s)
        self.assertEqual(qualified_formation_intent(s,1,10),(True,'qualified_own_curve'))
        self.assertEqual(s,before)

    def test_current_rejection_or_one_step_cannot_advertise_full_intent(self):
        s=source();s['decision']='current_validation_failed'
        self.assertEqual(qualified_formation_intent(s,1,10),(False,'current_worker_not_adopted'))
        s['decision']='accepted'
        self.assertEqual(qualified_formation_intent(s,1,1),(False,'short_current_validation'))

    def test_unqualified_or_overridden_reference_is_withheld(self):
        for change,reason in [('reject','unqualified_reference'),('owner','own_request_not_applied'),('curve','overridden_curve')]:
            s=source();q=s['record']['formation_intent']
            if change=='reject':q['adopted_reference']=False
            if change=='owner':q['sources']=[0]
            if change=='curve':q['requested_displacement'][1]+=.01
            self.assertEqual(qualified_formation_intent(s,1,10),(False,reason))

    def test_carried_or_invalid_spatial_request_cannot_propagate(self):
        s=source();s['record']['spatial_timeout_carry']=True
        self.assertEqual(qualified_formation_intent(s,1,10),(False,'carried_or_incomplete_preview'))
        s=source();s['record']['spatial_pass']['mode']='no_valid_spatial_reference'
        self.assertEqual(qualified_formation_intent(s,1,10),(False,'no_valid_spatial_reference'))
        c=source()['record']['input_snapshot']['config'];c.update(intent_qualified_publish=True,formation_intent_support=False)
        with self.assertRaisesRegex(ValueError,'Qualified request'):MPCSolverManager(c)

    def test_idle_withdrawal_does_not_need_an_adopted_motion(self):
        s=source();s['record']['intent_proposal'][6]=0.;s['decision']='current_validation_failed'
        self.assertEqual(qualified_formation_intent(s,1,0),(True,'idle'))

    def test_reverse_qualified_motion_is_still_advertisable(self):
        self.assertEqual(qualified_formation_intent(source(reverse=True),1,10),(True,'qualified_own_curve'))


if __name__=='__main__':unittest.main()
