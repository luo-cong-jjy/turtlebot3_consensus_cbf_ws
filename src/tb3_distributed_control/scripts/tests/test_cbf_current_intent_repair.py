"""Current reference repair outranks a stale turn without weakening validation."""
import copy,time,unittest
from unittest.mock import Mock,patch
import numpy as np
from test_cbf_formation_intent import inputs
import mpc_dcbf_cached_solver as core


def setup(enabled=True):
    cfg,x,g,obs,_,_=inputs();cfg.update(realtime=True,local_worker=True,current_intent_repair=enabled,
        log_mpc_inputs=True,compact_solver_history=True)
    manager=core.MPCSolverManager(cfg);problem=core.CachedMPCProblem(cfg,1,False)
    problem.solve=Mock(side_effect=AssertionError('Foreground must never solve NLP'))
    manager.problems[(1,False)]=problem
    packet=[1.,7.,10.1,*g[0,:2],0.,0.,10.1,3.,0.,0.,0.]
    message=dict(stamp=10.,sequence=7,solution=dict(controls=np.full((10,2),.5),plan_controls=np.zeros((10,2))),
        record=dict(intent_proposal=packet,formation_intent=dict(peer_sources=[0])))
    last=dict(controls=np.tile([.15,-2.84],(10,1)),plan_controls=np.tile([.15,0.],(10,1)))
    return manager,problem,x,g,obs,message,last


class CurrentIntentRepairChecks(unittest.TestCase):
    def select(self,setup_case):
        manager,p,x,g,obs,message,last=setup_case
        result=manager.select_local(x,g,obs,[-.22,.22],np.array([.15,0.]),'r',10.1,message,last,10.,.3,
            time.perf_counter()+.09,8)
        p.solve.assert_not_called();return result,manager.last_records['r']

    def test_fresh_reference_precedes_safe_repeated_old_turn(self):
        case=setup();result,record=self.select(case)
        self.assertEqual(result['seed'],'current_intent_repair');self.assertEqual(result['validated_steps'],10)
        self.assertGreater(result['controls'][0,1],0.)
        self.assertTrue(record['current_intent_repair']['adopted'])
        self.assertTrue(case[1].validate(result,case[2],case[4],[-.22,.22],np.array([.15,0.])))
        np.testing.assert_array_equal(record['input_snapshot']['state'],case[2])

    def test_disabled_path_retains_previous_choice_and_accepted_worker_is_untouched(self):
        result,record=self.select(setup(False));self.assertEqual(result['seed'],'local_retained_current')
        self.assertEqual(result['controls'][0,1],-2.84);self.assertNotIn('current_intent_repair',record)
        case=setup();case[5]['solution']['controls']=np.tile([.15,0.],(10,1))
        result,record=self.select(case)
        self.assertEqual(result['seed'],'local_worker_current');self.assertFalse(record['current_intent_repair']['attempted'])

    def test_stale_malformed_or_mismatched_local_request_never_repairs(self):
        for mutation in ('stale','malformed','sequence'):
            case=setup()
            if mutation=='stale':case[5]['stamp']=9.
            elif mutation=='malformed':case[5]['record']['intent_proposal']=[]
            else:case[5]['record']['intent_proposal'][1]=6
            result,record=self.select(case)
            self.assertEqual(result['seed'],'local_retained_current');self.assertFalse(record['current_intent_repair']['adopted'])

    def test_changed_unsafe_geometry_is_not_relaxed_for_repair(self):
        case=setup();case[4][0]['center']=case[2][:2].copy()
        try:result,record=self.select(case)
        except RuntimeError:
            record=case[0].last_records['r'];result=None
        self.assertFalse(record['current_intent_repair']['adopted'])
        if result is not None:self.assertNotEqual(result['seed'],'current_intent_repair')

    def test_expired_budget_rejects_reference_before_work(self):
        m,p,x,g,o,message,last=setup()
        with patch.object(core.time,'perf_counter',return_value=100.):
            candidate,guide,report=m._current_intent_backup(p,x,g,o,[-.22,.22],np.array([.15,0.]),'r',10.1,message,.3,99.,8)
        self.assertIsNone(candidate);self.assertIsNone(guide);self.assertEqual(report['reason'],'budget_expired')

    def test_full_reference_arrays_remain_on_disk_record_not_realtime_history(self):
        case=setup();_,record=self.select(case)
        self.assertIn('reference_states',record['current_intent_repair']['reference'])
        self.assertNotIn('current_intent_repair',case[0].histories['r'][-1])


if __name__=='__main__':unittest.main()
