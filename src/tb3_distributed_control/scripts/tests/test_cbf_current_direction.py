"""Receding-horizon branch memory must not impersonate executed motion."""
import copy
import unittest
import numpy as np
from test_cbf_formation_intent import inputs
from mpc_dcbf_cached_solver import (formation_intent_guidance, sample_formation_intent,
                                   CachedMPCProblem, MPCSolverManager, rollout)


class CurrentDirectionChecks(unittest.TestCase):
    def test_future_branch_is_not_the_qualified_first_branch(self):
        c,x,g,o,m,base=inputs();x[2]=-.8
        o[0]['formation_intent'][7:9]=[10.1,1.]
        old=copy.deepcopy(m)
        legacy=formation_intent_guidance(x,g,o,c,old,base)
        c['intent_current_direction']=True
        current=formation_intent_guidance(x,g,o,c,m,base);s=m['intent_summary']
        self.assertTrue(s['adopted_reference'])
        self.assertFalse(s['direction_first_reverse']);self.assertTrue(s['direction_terminal_reverse'])
        self.assertTrue(old['intent_reverse']);self.assertFalse(m['intent_reverse'])
        # This repair changes the next cycle's hint, not this identical-input
        # rollout's dynamics or first-step constraint acceptance.
        np.testing.assert_array_equal(current[0],legacy[0])

    def test_issued_positive_command_overrides_stale_future_hint_in_hysteresis_band(self):
        c,x,g,o,m,base=inputs();m['intent_reverse']=True
        desired,rate=sample_formation_intent(o[0]['formation_intent'],10.1+np.arange(11)*.1)
        aim=np.arctan2(rate[1]+1.2*desired[1],.15+.6*.015)
        x[2]=aim+1.5 # cos=-/+ .25 hysteresis band; legacy hint matters here.
        legacy_memory=copy.deepcopy(m)
        formation_intent_guidance(x,g,o,c,legacy_memory,base)
        c['intent_current_direction']=True
        formation_intent_guidance(x,g,o,c,m,base);s=m['intent_summary']
        self.assertEqual(s['direction_source'],'issued_command')
        self.assertFalse(s['direction_initial_reverse']);self.assertFalse(s['direction_first_reverse'])
        self.assertNotEqual(s['reference_controls'][0],legacy_memory['intent_summary']['reference_controls'][0])

    def test_rejected_reference_does_not_update_direction_hint(self):
        c,x,g,o,m,base=inputs();c['intent_current_direction']=True
        m['intent_reverse']=True;o[0]['center']=x[:2].copy()
        result=formation_intent_guidance(x,g,o,c,m,base)
        self.assertIs(result,base);self.assertTrue(m['intent_reverse'])
        self.assertFalse(m['intent_summary']['direction_hint_updated'])
        self.assertEqual(m['intent_summary']['mode'],'rejected_hard_prefix')

    def test_reverse_motion_and_increment_bounds_remain_available(self):
        c,x,g,o,m,base=inputs();c.update(intent_current_direction=True,delta_limit=True)
        x[2]=-np.pi+.1;m['progress_previous']=np.array([-.15,0.]);m['intent_reverse']=False
        formation_intent_guidance(x,g,o,c,m,base);s=m['intent_summary'];plan=m['progress_plan']
        self.assertTrue(s['direction_initial_reverse']);self.assertTrue(s['direction_first_reverse'])
        self.assertTrue((plan['controls'][:,0]<0).all())
        np.testing.assert_allclose(plan['states'],rollout(x,plan['controls'],.1),atol=1e-12)
        self.assertTrue(CachedMPCProblem(c,1,True).validate(plan,x,o,[-.22,.22],m['progress_previous']))

    def test_zero_command_uses_only_existing_first_branch_hint(self):
        c,x,g,o,m,base=inputs();c['intent_current_direction']=True
        m['progress_previous']=np.zeros(2);m['intent_reverse']=True
        formation_intent_guidance(x,g,o,c,m,base)
        self.assertEqual(m['intent_summary']['direction_source'],'qualified_first_branch')
        self.assertTrue(m['intent_summary']['direction_initial_reverse'])

    def test_configuration_cannot_enable_direction_without_intent_support(self):
        c,*_=inputs();c.update(intent_current_direction=True,formation_intent_support=False)
        with self.assertRaisesRegex(ValueError,'Current direction'):
            MPCSolverManager(c)


if __name__=='__main__':unittest.main()
