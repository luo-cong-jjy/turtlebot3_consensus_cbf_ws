"""Less-disruptive side may use original hard prefix, never certify soft tail."""
import unittest,copy,numpy as np
from test_cbf_spatial_pass import inputs
from mpc_dcbf_cached_solver import spatial_pass_guidance,CachedMPCProblem,rollout


def scene():
    c,x,g,o,m=inputs();c.update(formation_intent_support=True,robot_id=4,spatial_rear_preference=False)
    o[0].update(center=np.array([1.35,.2]),a=.30,b=.30);v=np.array([-.04,-.10])
    o[0]['prediction_centers']=o[0]['center']+np.arange(11)[:,None]*.1*v;o[0]['prediction_axes']=np.full((11,2),.30)
    o[0]['guidance_motion']['models'][0].update(position=o[0]['center'].tolist(),velocity=v.tolist())
    for i,y in enumerate((.15,.38,.62,.76)):
        o.append(dict(name='peer_'+str(i),peer=True,guidance=False,center=np.array([10.+i,0.]),a=.2,b=.2,theta=0.,
            coordination_stamp=10.1,formation_intent=[1.,7.,10.,.4,y,0.,0.,10.,3.,0.,0.,0.]))
    return c,x,g,o,m


class FormationPrefixChecks(unittest.TestCase):
    def test_initial_full_preview_candidates_also_use_minimum_recipients(self):
        c,x,g,o,m=scene();o[0].update(center=np.array([1.35,-.2]),a=.2175,b=.2175)
        o[0]['prediction_centers']=o[0]['center']+np.arange(11)[:,None]*[.005,0.]
        o[0]['prediction_axes']=np.full((11,2),.2175)
        o[0]['guidance_motion']['models'][0].update(position=o[0]['center'].tolist(),velocity=[.05,0.])
        c['formation_prefix_side']=True;spatial_pass_guidance(x,g,o,c,m)
        self.assertEqual(m['spatial_summary']['side'],-1)
        self.assertEqual(m['spatial_summary']['formation_prefix_side']['selected_recipients'],0)
        self.assertTrue(CachedMPCProblem(c,len(o),False).validate(m['progress_plan'],x,o,[-.22,.22],m['progress_previous']))

    def test_hard_feasible_less_disruptive_side_does_not_claim_long_tail(self):
        c,x,g,o,m=scene();original=copy.deepcopy(m);before=g.copy()
        spatial_pass_guidance(x,g,o,c,original);self.assertEqual(original['spatial_summary']['side'],1)
        c['formation_prefix_side']=True;spatial_pass_guidance(x,g,o,c,m)
        summary=m['spatial_summary'];self.assertEqual(summary['side'],-1)
        self.assertEqual(summary['preview_scope'],'original_hard_prefix_only')
        self.assertFalse(summary['formation_prefix_side']['selected_full_soft'])
        self.assertEqual(summary['formation_prefix_side']['selected_recipients'],0)
        self.assertTrue(CachedMPCProblem(c,len(o),False).validate(m['progress_plan'],x,o,[-.22,.22],m['progress_previous']))
        np.testing.assert_array_equal(g,before)

    def test_latched_side_is_retained_only_while_original_prefix_is_feasible(self):
        c,x,g,o,m=scene();c['formation_prefix_side']=True;spatial_pass_guidance(x,g,o,c,m)
        command=m['progress_plan']['controls'][0].copy();x=rollout(x,command[None],.1)[1];g[:,0]+=.015
        o[0]['center']+=np.array([-.004,-.01]);o[0]['prediction_centers']+=np.array([-.004,-.01])
        o[0]['guidance_motion']['models'][0]['position']=o[0]['center'].tolist();m['progress_previous']=command
        for peer in o[1:]:peer['coordination_stamp']+=.1
        spatial_pass_guidance(x,g,o,c,m);self.assertEqual(m['spatial_summary']['side'],-1)
        self.assertTrue(CachedMPCProblem(c,len(o),False).validate(m['progress_plan'],x,o,[-.22,.22],command))


if __name__=='__main__':unittest.main()
