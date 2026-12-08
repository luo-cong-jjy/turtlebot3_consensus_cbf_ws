import copy,unittest
from unittest.mock import patch
import numpy as np
from test_cbf_cohort_return import fixture
from test_cbf_formation_intent import inputs
from mpc_dcbf_cached_solver import (local_return_retime_allowed,cohort_return_reference,
    formation_intent_guidance,CachedMPCProblem)

class ReturnOwnerChecks(unittest.TestCase):
    def test_local_timing_blocked_only_by_live_cohort_owner(self):
        cfg=dict(intent_return_retime=True,intent_return_retime_scope='both',intent_single_return_owner=True)
        m=dict(intent_return_owner='cohort',intent_cohort_curve={})
        self.assertFalse(local_return_retime_allowed(cfg,m))
        m.pop('intent_cohort_curve');self.assertTrue(local_return_retime_allowed(cfg,m))
        m['intent_cohort_curve']={};cfg['intent_single_return_owner']=False
        self.assertTrue(local_return_retime_allowed(cfg,m))

    def test_cohort_cannot_retime_in_same_cycle_as_local(self):
        cfg,x,g,m,t,r=fixture();cfg.update(intent_return_retime=True,intent_single_return_owner=True)
        old=dict(returning=True,start=10.,duration=6.,y0=.15,dy0=0.,target=0.,side=1.,last_outbound=9.)
        m.update(intent_cohort_curve=copy.deepcopy(old),return_local_retimed_this_cycle=True)
        s=dict(side=1.);cohort_return_reference(x,g,m['progress_previous'],[],t+.5,cfg,m,s)
        self.assertEqual(m['intent_cohort_curve'],old)
        self.assertTrue(s['phase_cohort']['blocked_by_local_retime']);self.assertFalse(s['phase_cohort']['return_retimed'])

    def test_owner_changes_only_for_an_adopted_cohort_reference_and_requests_unchanged(self):
        cfg,x,g,o,m,base=inputs();cfg.update(intent_cohort_return=True,delta_limit=True,intent_single_return_owner=True)
        x[1]+=.5;m['progress_previous']=np.array([.12,0.]);m.update(spatial_activation_active=True,spatial_time=0.,
            spatial_selected=dict(returning=True,start=0.,duration=4.5,y0=.5,dy0=0.,target=0.))
        o[0]['formation_intent']=[1.,7.,10.,0.,0.,0.,1.,10.,3.,.2,0.,.6]
        before=copy.deepcopy(m);formation_intent_guidance(x,g,o,cfg,m,base)
        self.assertTrue(m['intent_summary']['adopted_reference']);self.assertEqual(m['intent_return_owner'],'cohort')
        selected=copy.deepcopy(m['spatial_selected']);packet=m['intent_proposal'].copy()
        cfg['intent_single_return_owner']=False;other=copy.deepcopy(before)
        formation_intent_guidance(x,g,o,cfg,other,base)
        self.assertEqual(packet,other['intent_proposal']);self.assertEqual(selected,other['spatial_selected'])
        cfg['intent_single_return_owner']=True;failed=copy.deepcopy(before);failed['intent_return_owner']='cohort'
        with patch.object(CachedMPCProblem,'validate',return_value=False):formation_intent_guidance(x,g,o,cfg,failed,base)
        self.assertEqual(failed['intent_return_owner'],'local');self.assertFalse(failed['intent_summary'].get('adopted_reference',False))

if __name__=='__main__':unittest.main()
