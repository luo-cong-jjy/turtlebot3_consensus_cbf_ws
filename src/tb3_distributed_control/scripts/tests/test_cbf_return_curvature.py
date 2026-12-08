import copy,unittest
import numpy as np
from test_cbf_formation_intent import inputs
from mpc_dcbf_cached_solver import return_heading_feedforward,return_tangent_feedforward,formation_intent_guidance,CachedMPCProblem

class ReturnCurvatureChecks(unittest.TestCase):
    def test_turn_rates_integrate_to_reference_tangent_change_and_mirror(self):
        d=np.array([0.,-.02,-.05,-.09,-.1]);dt=.1;v=.12
        w=return_heading_feedforward(d,v,dt)
        self.assertAlmostEqual(float(w.sum()*dt),float(np.arctan2(d[-1],v)-np.arctan2(d[0],v)),places=12)
        np.testing.assert_allclose(return_heading_feedforward(-d,v,dt),-w,atol=1e-12)
        np.testing.assert_allclose(return_heading_feedforward(np.ones(11)*.07,v,dt),np.zeros(10))

    def test_vector_tangent_handles_observer_speed_variation_and_angle_wrap(self):
        rates=np.array([0.,-.02,-.05]);v=np.array([[.12,0],[.1202,0],[.1204,0]])
        expected=np.diff(np.arctan2(rates,v[:,0]))/.1
        np.testing.assert_allclose(return_tangent_feedforward(rates,v,[0,1],.1),expected)
        angle=np.array([3.12,3.14,3.16]);v=.12*np.column_stack((np.cos(angle),np.sin(angle)))
        np.testing.assert_allclose(return_tangent_feedforward(np.zeros(3),v,[0,1],.1),np.full(2,.2),atol=1e-12)

    def test_invalid_tangent_data_rejected(self):
        for d,v,dt in [([0],.12,.1),([0,float('nan')],.12,.1),([0,1],0.,.1),([0,1],.12,0.)]:
            with self.assertRaises(ValueError):return_heading_feedforward(d,v,dt)

    def test_ff_changes_turn_reference_but_preserves_curve_and_original_constraints(self):
        c,x,g,o,m,base=inputs();c.update(intent_cohort_return=True,delta_limit=True)
        g[:,0]+=.00001*np.arange(11)**2
        x[1]+=.2;m['progress_previous']=np.array([.12,0.]);m.update(spatial_activation_active=True,spatial_time=1.,
            spatial_selected=dict(returning=True,start=0.,duration=6.,y0=.2,dy0=0.,target=0.),
            intent_members=[0],intent_member_sides={0:1.},intent_cohort_curve=dict(start=9.,duration=6.,y0=.2,dy0=0.,target=0.,returning=True,side=1.,last_outbound=8.))
        o[0]['formation_intent']=[1.,7.,10.,0.,0.,0.,2.,9.,6.,.2,0.,0.]
        off=copy.deepcopy(m);on=copy.deepcopy(m);before=g.copy()
        formation_intent_guidance(x,g,o,c,off,base);c['intent_return_curvature_ff']=True
        formation_intent_guidance(x,g,o,c,on,base)
        self.assertTrue(on['intent_summary']['return_curvature_ff']['active'])
        self.assertTrue(on['intent_summary']['adopted_reference']);self.assertTrue(off['intent_summary']['adopted_reference'])
        self.assertEqual(on['intent_cohort_curve'],off['intent_cohort_curve']);self.assertEqual(on['intent_proposal'],off['intent_proposal'])
        np.testing.assert_array_equal(g,before)
        self.assertGreater(np.max(abs(on['progress_plan']['controls'][:,1]-off['progress_plan']['controls'][:,1])),1e-6)
        self.assertTrue(CachedMPCProblem(c,1,True).validate(on['progress_plan'],x,o,[-.22,.22],m['progress_previous']))

if __name__=='__main__':unittest.main()
