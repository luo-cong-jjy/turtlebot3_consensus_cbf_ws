"""Finite-grid current trajectory correction obeys the original full validator."""
from pathlib import Path
import sys,time,unittest
from unittest.mock import Mock,patch
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
import mpc_dcbf_cached_solver as core


def config(**kw):
    c=default_config();c.update(realtime=True,local_worker=True,execution_backup=True,spatial_pass=True,
        formation_intent_support=True,robot_id=1,current_worker_projection=True,log_mpc_inputs=True)
    c.update(kw);return c


class WorkerProjectionTests(unittest.TestCase):
    def project(self,reverse=False,delta=False):
        cfg=config(delta_limit=delta);p=core.CachedMPCProblem(cfg,1,delta)
        sign=-1 if reverse else 1;x=np.zeros(3);u=np.tile([sign*.22,0.],(10,1));q=u.copy()
        obs=[dict(name='ob',center=np.array([sign*.40,.17]),a=.15,b=.15,theta=0.)]
        candidate,r=core.checked_trajectory_projection(p,x,obs,[-.22,.22],u[0],u,q,cfg,time.perf_counter()+1.)
        return cfg,p,x,u,obs,candidate,r

    def test_changed_geometry_repairs_tail_and_keeps_original_full_constraints(self):
        cfg,p,x,u,obs,c,r=self.project()
        self.assertIsNotNone(c);self.assertTrue(r['adopted']);self.assertTrue(r['changed_stages'])
        self.assertTrue(p.validate(c,x,obs,[-.22,.22],u[0]));np.testing.assert_array_equal(c['controls'][0],u[0])
        self.assertFalse(c['success']);self.assertEqual(c['validated_steps'],10)

    def test_reverse_seed_and_increment_limits_are_preserved(self):
        for reverse in (False,True):
            cfg,p,x,u,obs,c,r=self.project(reverse=reverse,delta=True)
            self.assertIsNotNone(c);self.assertTrue(p.validate(c,x,obs,[-.22,.22],u[0]))
            np.testing.assert_allclose(c['states'],core.rollout(x,c['controls'],.1),atol=1e-12)

    def test_stage_without_any_original_feasible_control_abstains(self):
        cfg=config();p=core.CachedMPCProblem(cfg,1,False);u=np.tile([.22,0.],(10,1))
        obs=[dict(name='near',center=np.array([.1,0.]),a=.15,b=.15,theta=0.)]
        c,r=core.checked_trajectory_projection(p,np.zeros(3),obs,[-.22,.22],u[0],u,u,cfg,time.perf_counter()+1.)
        self.assertIsNone(c);self.assertEqual(r['reason'],'no_stage_candidate')

    def test_foreground_uses_projection_before_a_safe_old_turn_without_nlp(self):
        cfg,p,x,u,obs,c,r=self.project();m=core.MPCSolverManager(cfg);m.problems[(1,False)]=p
        p.solve=Mock(side_effect=AssertionError('No foreground NLP'))
        goals=np.zeros((11,3));goals[:,0]=.015*np.arange(11)
        source=dict(controls=u,plan_controls=u.copy(),validated_steps=10)
        message=dict(stamp=10.,application_stamp=10.1,sequence=7,solution=source,record={})
        last=dict(controls=np.tile([-.15,-2.84],(10,1)),plan_controls=np.zeros((10,2)))
        result=m.select_local(x,goals,obs,[-.22,.22],u[0],'r',10.1,message,last,10.,.3,time.perf_counter()+.1,8)
        self.assertEqual(result['seed'],'projected_worker_current');p.solve.assert_not_called()
        self.assertTrue(m.last_records['r']['current_worker_projection']['adopted'])

    def test_stale_wall_or_expired_budget_cannot_be_repaired(self):
        cfg,p,x,u,obs,c,r=self.project();m=core.MPCSolverManager(cfg)
        msg=dict(stamp=10.,sequence=7,solution=dict(controls=u,plan_controls=u,validated_steps=10),submitted_wall=time.perf_counter()-.31)
        c,g,r=m._project_current_worker(p,x,obs,[-.22,.22],u[0],10.1,msg,.3,time.perf_counter()+.1)
        self.assertIsNone(c);self.assertEqual(r['reason'],'stale_wall')
        with patch.object(core.time,'perf_counter',return_value=100.):
            c,r=core.checked_trajectory_projection(p,x,obs,[-.22,.22],u[0],u,u,cfg,99.)
        self.assertIsNone(c);self.assertEqual(r['reason'],'budget_expired')


if __name__=='__main__':unittest.main()
