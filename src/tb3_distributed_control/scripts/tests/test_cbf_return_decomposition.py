import unittest
import numpy as np
from decompose_cbf_return_time import classify,sample_positions,dominant_outbound

class ReturnDecompositionChecks(unittest.TestCase):
    def test_unknown_context_is_never_called_obstacle_blocking(self):
        self.assertEqual(classify(True,False,None,'return',True,False),'unresolved')
        self.assertEqual(classify(False,False,None,None,False,False),'nominal_band')

    def test_cohort_hold_remains_distinct_from_local_qualification(self):
        for qualified in [False,True]:
            self.assertEqual(classify(True,True,'hold','return',qualified,False),'coordinated_hold')
        self.assertEqual(classify(True,True,None,'side_shift_hold',False,False),'local_before_qualified_return')

    def test_mixed_profile_phase_is_not_inferred_from_local_mode(self):
        self.assertEqual(classify(True,True,None,'side_shift_hold',False,False,profile_returning=True),'return_reference')
        self.assertEqual(classify(True,True,None,'return',True,False,peer_outward=True),'coordinated_outward_support')
        self.assertEqual(classify(True,True,'return','return',True,True),'return_reference')

    def test_model_reference_sampling_does_not_extrapolate(self):
        p=[[0,0],[1,2],[2,4]]
        np.testing.assert_allclose(sample_positions(p,10,.1,10.05),[.5,1.],atol=2e-14)
        for t in [9.99,10.21]:
            with self.assertRaises(ValueError):sample_positions(p,10,.1,t)

    def test_dominant_outbound_is_linked_by_size_and_can_be_local(self):
        own=[1,1,10,0,0,0,1,10,3,.2,0,.4];peer=[1,1,10,0,0,0,1,10,3,.2,0,.6]
        r=dict(input_snapshot=dict(config=dict(robot_id=1),obstacles=[dict(peer=True,name='peer_0',formation_intent=peer)]),intent_proposal=own)
        s=dict(side=1.,stamp=10.1);phase=dict(outbound_sources=[0,1])
        self.assertEqual(dominant_outbound(r,s,phase)[0],0)
        own[11]=.7;self.assertEqual(dominant_outbound(r,s,phase)[0],1)

if __name__=='__main__':unittest.main()
