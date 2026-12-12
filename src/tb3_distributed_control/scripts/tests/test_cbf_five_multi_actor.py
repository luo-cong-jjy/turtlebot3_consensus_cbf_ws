import copy
import ast
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import numpy as np
from qualify_cbf_five_two_actor_scene import qualify
from evaluate_cbf_five_multi_actor import evaluate_five_multi,evaluate_run,validate_scene,SCENARIO


class FiveMultiActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=qualify();cls.t=np.array(cls.q['times']);cls.p=np.array(cls.q['witness_positions']);cls.rule=cls.q['protocol']
        import yaml
        path=Path(__file__).resolve().parents[2]/'config'
        cls.specs=yaml.safe_load((path/'cbf_five_two_actor_scenarios.yaml').read_text())[SCENARIO]
        cls.actors={s['name']:dict(radius=s['radius'],positions=np.array(s['start'])+cls.t[:,None]*s['velocity']) for s in cls.specs}

    def test_bounded_witness_covers_ten_external_and_ten_peer_pairs(self):
        self.assertTrue(self.q['qualified']);r=self.q['witness_motion'];self.assertTrue(r['passed'])
        self.assertEqual(r['robot_actor_pairs'],10);self.assertEqual(len(r['pairs']),10)
        self.assertAlmostEqual(r['peer_proxy_clearance_min'],.8*np.sin(np.pi/5)-.26)

    def test_collision_with_unthreatening_second_actor_is_not_ignored(self):
        a=copy.deepcopy(self.actors);a['cbf_dynamic_1']['positions']=self.p[4].copy()
        self.assertFalse(evaluate_five_multi(self.t,self.p,a,self.rule)['passed'])

    def test_nonadjacent_inter_sample_peer_collision_is_rejected(self):
        p=self.p.copy();p[0,200]=[2,.5];p[2,200]=[3,.5];p[0,201]=[3,.5];p[2,201]=[2,.5]
        r=evaluate_five_multi(self.t,p,self.actors,self.rule)
        self.assertLess(r['pairs']['0_2']['linear_swept_proxy_clearance_min'],0)
        self.assertFalse(r['passed'])

    def test_fifth_robot_fault_and_relative_recovery_not_hidden(self):
        self.assertFalse(evaluate_five_multi(self.t,self.p,self.actors,self.rule,[0,0,0,0,1])['passed'])
        p=self.p.copy();p[4,-1,0]+=.15;r=evaluate_five_multi(self.t,p,self.actors,self.rule)
        self.assertFalse(r['checks']['relative_formation_recovered'])

    def test_unthreatened_actor_need_not_be_overtaken(self):
        a=copy.deepcopy(self.actors);a['cbf_dynamic_1']['positions']=np.tile([10.,5.],(len(self.t),1))
        rule=copy.deepcopy(self.rule);rule['actor_spatial_required']['cbf_dynamic_1']=[False]*5
        r=evaluate_five_multi(self.t,self.p,a,rule)
        self.assertTrue(r['passed']);self.assertFalse(r['robots']['tb3_0']['actors']['cbf_dynamic_1']['motion']['checks']['passed_actor'])

    def test_geometry_roles_cannot_be_changed_after_trials(self):
        r=copy.deepcopy(self.rule);r['actor_spatial_required']['cbf_dynamic_0'][1]=True
        with self.assertRaises(ValueError):validate_scene(r,self.specs,SCENARIO)

    def test_missing_actor_or_nan_truth_cannot_pass(self):
        self.assertFalse(evaluate_five_multi(self.t,self.p,{'cbf_dynamic_0':self.actors['cbf_dynamic_0']},self.rule)['passed'])
        a=copy.deepcopy(self.actors);a['cbf_dynamic_1']['positions'][20,0]=np.nan
        self.assertFalse(evaluate_five_multi(self.t,self.p,a,self.rule)['passed'])

    def test_missing_seventh_model_truth_columns_fail_file_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);meta=dict(robot_names=['tb3_'+str(i) for i in range(5)],five_robot_experiment=True,trajectory_type='line',formation_radius=.4,active_protocol=self.rule,dynamic_scenario=SCENARIO)
            (p/'run_metadata.json').write_text(json.dumps(meta));(p/'dynamic_scenario.json').write_text(json.dumps(dict(specifications=self.specs)))
            (p/'gazebo_truth.csv').write_text('time,tb3_0_x,tb3_0_y\n0,.4,0\n')
            r=evaluate_run(p)
        self.assertFalse(r['passed']);self.assertIn('missing_robot_or_actor_truth_columns',r['failed_checks'])

    def test_monitor_waits_for_all_five_robots_and_both_actors(self):
        file=Path(__file__).resolve().parents[2]/'scripts/cbf_active_monitor.py'
        node=next(n for n in ast.parse(file.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Monitor')
        scope=dict(rospy=SimpleNamespace(get_time=lambda:1.))
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),scope)
        m=scope['Monitor'].__new__(scope['Monitor']);m.lock=threading.RLock();m.closed=False;m.origin=0.;m.last=-1.
        m.names=['tb3_'+str(i) for i in range(5)];m.actors=['cbf_dynamic_0','cbf_dynamic_1'];m.writer=Mock();m.stream=Mock()
        names=m.names[:4]+m.actors
        pose=lambda k:SimpleNamespace(position=SimpleNamespace(x=float(k),y=-float(k)))
        msg=SimpleNamespace(name=names.copy(),pose=[pose(i) for i in range(6)])
        m.models(msg);m.writer.writerow.assert_not_called()
        msg.name.append('tb3_4');msg.pose.append(pose(6));m.models(msg)
        row=m.writer.writerow.call_args[0][0]
        self.assertEqual(row['tb3_4_x'],6.);self.assertEqual(row['cbf_dynamic_1_y'],-5.)
        self.assertEqual(len(row),16)
