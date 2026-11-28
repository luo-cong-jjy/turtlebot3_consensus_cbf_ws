"""Passing-side preference is a heuristic, never a safety constraint."""
import copy,unittest
import numpy as np
from test_cbf_spatial_pass import inputs
from mpc_dcbf_cached_solver import spatial_pass_guidance,CachedMPCProblem


class TwoSidedPolicyChecks(unittest.TestCase):
    def test_both_safe_sides_remain_available_for_bounded_robot(self):
        cfg,state,goals,obs,memory=inputs();original=goals.copy()
        obs[0]['center'][1]=.7;velocity=np.array([-.04,-.10])
        obs[0]['prediction_centers']=obs[0]['center']+np.arange(11)[:,None]*.1*velocity
        obs[0]['guidance_motion']['models'][0].update(position=obs[0]['center'].tolist(),velocity=velocity.tolist())
        sides=[]
        for preferred in (True,False):
            c=dict(cfg,spatial_rear_preference=preferred);m=copy.deepcopy(memory)
            spatial_pass_guidance(state,goals,obs,c,m);sides.append(m['spatial_summary']['side'])
            self.assertEqual(m['spatial_summary']['preview_scope'],'extended_preview_qualified')
            self.assertGreaterEqual(m['spatial_summary']['minimum_preview_speed'],.09)
            self.assertTrue(CachedMPCProblem(c,1,False).validate(m['progress_plan'],state,obs,[-.22,.22],m['progress_previous']))
        self.assertEqual(sides,[1,-1]);np.testing.assert_array_equal(goals,original)

    def test_no_transverse_motion_preserves_original_side_selection(self):
        cfg,state,goals,obs,memory=inputs();results=[]
        for preferred in (True,False):
            m=copy.deepcopy(memory);result=spatial_pass_guidance(state,goals,obs,dict(cfg,spatial_rear_preference=preferred),m)
            results.append(result)
        for a,b in zip(results[0],results[1]):np.testing.assert_array_equal(a,b)


if __name__=='__main__':unittest.main()
