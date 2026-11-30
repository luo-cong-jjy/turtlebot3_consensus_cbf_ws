"""Emergency scoring retains the avoidance reference; feasibility never relaxes."""
import time,unittest,tempfile,json,csv
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from test_cbf_current_intent_repair import setup
import mpc_dcbf_cached_solver as core


def case(enabled=True,blocked=False):
    _,_,state,goals,obs,message,_=setup(False)
    from cbf_mpc_core import default_config
    cfg=default_config();cfg.update(formation_intent_support=True,robot_id=1,spatial_pass=True,
        execution_backup=True,realtime=True,local_worker=True,intent_aware_screen=enabled,log_mpc_inputs=True)
    m=core.MPCSolverManager(cfg);p=core.CachedMPCProblem(cfg,1,False);m.problems[(1,False)]=p
    state[:]=[0.,0.,0.9 if not blocked else 0.];goals[:,0]=.05;goals[:,1]=-.6
    previous=np.array([.2,-.8]);u=np.tile(previous,(10,1));x=core.rollout(state,u,.1)
    detail=dict(attempted=True,adopted=False,reason='rejected_hard_prefix',
        source_sequence=message['sequence'],source_request=message['record']['intent_proposal'],
        reference=dict(reference_controls=u.tolist(),reference_states=x.tolist()))
    m._current_intent_backup=Mock(return_value=(None,None,detail))
    # Isolate the already-one-step emergency branch: all full-window candidates
    # are unavailable. The real original stage predicate still selects controls.
    m._full_backup=Mock(return_value=None)
    if blocked:obs=[dict(name='near',center=np.array([.22,0.]),a=.15,b=.15,theta=0.)]
    return m,p,state,goals,obs,message,previous,u,x


class IntentAwareScreenTests(unittest.TestCase):
    def select(self,data):
        m,p,state,goals,obs,message,previous,_,_=data
        result=m.select_local(state,goals,obs,[-.22,.22],previous,'r',10.1,message,None,None,.3,time.perf_counter()+.1,8)
        return result,m.last_records['r']

    def test_same_feasible_set_changes_preference_from_return_to_avoidance(self):
        result,record=self.select(case(True));old,old_record=self.select(case(False))
        self.assertGreater(result['controls'][0,0],.1);self.assertLess(old['controls'][0,0],0.)
        self.assertEqual(result['validated_steps'],1)
        self.assertEqual(record['intent_aware_screen']['mode'],'unvalidated_direction_only')
        self.assertNotIn('intent_aware_screen',old_record)

    def test_reverse_remains_available_when_original_cbf_requires_it(self):
        data=case(True,blocked=True);result,record=self.select(data)
        self.assertLess(result['controls'][0,0],0.)
        short=dict(controls=result['controls'][:1],states=result['states'][:2],plan_controls=result['plan_controls'][:1])
        self.assertTrue(data[1].validate(short,data[2],data[4],[-.22,.22],data[6],one_step=True))
        self.assertEqual(result['validated_steps'],1)

    def test_valid_full_current_reference_keeps_full_scope(self):
        data=case(True);m,p,state,goals,obs,message,previous,u,x=data
        vectors=u[:,:1]*np.column_stack((np.cos(x[1:,2]),np.sin(x[1:,2])))
        candidate=dict(controls=u,states=x,plan_controls=vectors,validated_steps=10,
            status='validated_full_backup',seed='current_intent_repair',success=False)
        m._current_intent_backup=Mock(return_value=(candidate,(vectors,1.,x[1:,2]),dict(adopted=True,reason='accepted')))
        result,record=self.select(data)
        self.assertEqual(result['seed'],'current_intent_screen_full');self.assertEqual(result['validated_steps'],10)
        self.assertTrue(p.validate(result,state,obs,[-.22,.22],previous))

    def test_incompatible_repairs_cannot_be_enabled_together(self):
        from cbf_mpc_core import default_config
        cfg=default_config();cfg.update(formation_intent_support=True,robot_id=1,spatial_pass=True,execution_backup=True,
            intent_aware_screen=True,current_intent_repair=True)
        with self.assertRaises(ValueError):core.MPCSolverManager(cfg)

    def test_audit_replays_winner_and_rejects_false_full_window_scope(self):
        from audit_cbf_current_repair import audit
        _,record=self.select(case(True));command=record['current_candidate']['controls'][0]
        event=dict(cycle_id=8,status='validated_one_step',command=command,manager=record)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with (root/'tb3_1.csv').open('w') as out:
                writer=csv.DictWriter(out,fieldnames=['cycle_id','ros_time']);writer.writeheader()
                writer.writerow(dict(cycle_id=8,ros_time=10.1))
            file=root/'tb3_1_solver_trace.jsonl';file.write_text(json.dumps(event)+'\n')
            self.assertTrue(audit(root)['passed'])
            record['current_candidate']['validated_steps']=10
            file.write_text(json.dumps(event)+'\n');self.assertFalse(audit(root)['passed'])


if __name__=='__main__':unittest.main()
