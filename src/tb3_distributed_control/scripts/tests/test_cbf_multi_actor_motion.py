from pathlib import Path
import sys
import unittest
import ast
import json
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
PACKAGE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PACKAGE/'scripts'),str(Path(__file__).resolve().parent)]
from evaluate_cbf_active_motion import evaluate_motion
from evaluate_cbf_multi_actor_motion import evaluate_multi_motion,evaluate_run
from qualify_cbf_two_dynamic_scene import qualify


class MultiActorMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=qualify();cls.t=np.asarray(cls.q['times']);cls.p=np.asarray(cls.q['witness_positions']);cls.rule=cls.q['protocol']
        cls.actors={name:dict(radius=r['specification']['radius'],positions=np.asarray(r['specification']['start'])+cls.t[:,None]*np.asarray(r['specification']['velocity'])) for name,r in cls.q['per_actor'].items()}

    def test_two_nominal_conflicts_have_bounded_continuous_witness(self):
        self.assertTrue(self.q['qualified']);self.assertTrue(self.q['input_bounds_and_increments'])
        self.assertTrue(self.q['witness_motion']['passed']);self.assertEqual(self.q['witness_motion']['actor_count'],2)

    def test_one_actor_projection_preserves_original_motion_rules(self):
        name=next(iter(self.actors));actor=self.actors[name]
        original=evaluate_motion(self.t,self.p,actor['positions'],actor['radius'],self.rule)
        multi=evaluate_multi_motion(self.t,self.p,{name:actor},self.rule)
        self.assertEqual(original['passed'],multi['passed'])
        for key in original['checks']:
            if key!='passed_actor':self.assertEqual(original['checks'][key],multi['checks'][key])

    def test_collision_with_second_actor_cannot_be_hidden_by_safe_first(self):
        actors={k:dict(v) for k,v in self.actors.items()};second=list(actors)[1]
        actors[second]=dict(radius=.12,positions=self.p.copy())
        result=evaluate_multi_motion(self.t,self.p,actors,self.rule)
        self.assertFalse(result['passed']);self.assertFalse(result['checks']['linear_swept_proxy_clearance_positive'])

    def test_unpassed_second_actor_cannot_be_ignored(self):
        actors={k:dict(v) for k,v in self.actors.items()};second=list(actors)[1]
        actors[second]=dict(radius=.12,positions=np.tile([10.,2.],(len(self.t),1)))
        result=evaluate_multi_motion(self.t,self.p,actors,self.rule)
        self.assertFalse(result['checks']['passed_all_actors']);self.assertFalse(result['passed'])

    def test_standstill_faults_and_missing_truth_remain_failures(self):
        stopped=np.tile(self.p[0],(len(self.t),1))
        self.assertFalse(evaluate_multi_motion(self.t,stopped,self.actors,self.rule)['passed'])
        self.assertFalse(evaluate_multi_motion(self.t,self.p,self.actors,self.rule,1)['checks']['no_fault_stop'])
        keep=~((self.t>10)&(self.t<11))
        actors={k:dict(radius=v['radius'],positions=v['positions'][keep]) for k,v in self.actors.items()}
        self.assertFalse(evaluate_multi_motion(self.t[keep],self.p[keep],actors,self.rule)['checks']['truth_covers_motion_window'])

    def test_empty_actor_set_does_not_vacuously_pass(self):
        with self.assertRaises(ValueError):evaluate_multi_motion(self.t,self.p,{},self.rule)

    def test_existing_detour_need_not_be_repeated_for_already_clear_actor(self):
        first=next(iter(self.actors));actors={first:self.actors[first]}
        actors['clear_late']=dict(radius=.12,positions=np.tile([4.3,1.],(len(self.t),1)))
        result=evaluate_multi_motion(self.t,self.p,actors,self.rule)
        self.assertTrue(result['checks']['passed_all_actors'])
        self.assertFalse(result['per_actor']['clear_late']['checks']['spatial_detour_observed'])
        self.assertTrue(result['passed'])

    def test_missing_second_actor_columns_fail_file_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'run_metadata.json').write_text(json.dumps(dict(robot_names=['tb3_0'],trajectory_type='line',active_protocol=self.rule)))
            specs=[r['specification'] for r in self.q['per_actor'].values()]
            (p/'dynamic_scenario.json').write_text(json.dumps(dict(specifications=specs)))
            (p/'gazebo_truth.csv').write_text('time,tb3_0_x,tb3_0_y,cbf_dynamic_0_x,cbf_dynamic_0_y\n0,.4,0,1,1\n')
            r=evaluate_run(p)
        self.assertFalse(r['passed']);self.assertIn('missing_actor_truth_columns',r['failed_checks'])

    def test_monitor_records_both_actors_and_does_not_fill_missing_model(self):
        source=PACKAGE/'scripts/cbf_active_monitor.py'
        node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Monitor')
        scope=dict(rospy=SimpleNamespace(get_time=lambda:1.))
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
        m=scope['Monitor'].__new__(scope['Monitor']);m.lock=threading.RLock();m.closed=False
        m.origin=0.;m.last=-1.;m.names=['tb3_0'];m.actors=['cbf_dynamic_0','cbf_dynamic_1']
        m.writer=Mock();m.stream=Mock()
        pose=lambda x,y:SimpleNamespace(position=SimpleNamespace(x=x,y=y))
        msg=SimpleNamespace(name=['tb3_0','cbf_dynamic_0'],pose=[pose(.4,0),pose(1,1)])
        m.models(msg);m.writer.writerow.assert_not_called()
        msg.name.append('cbf_dynamic_1');msg.pose.append(pose(2,-1))
        m.models(msg);row=m.writer.writerow.call_args[0][0]
        self.assertEqual(row['cbf_dynamic_0_x'],1);self.assertEqual(row['cbf_dynamic_1_y'],-1)
