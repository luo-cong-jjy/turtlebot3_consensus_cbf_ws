import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from diagnose_cbf_baseline_transition import diagnose


class BaselineTransitionTest(unittest.TestCase):
    def fixture(self,p,gap=.1):
        cfg=dict(dt=.1,horizon=2,gamma=.3,margin=.12,omega_max=2.84,
                 delta_limit=True,delta_v=.06,delta_w=.5)
        old=dict(state=[0.,0.,0.],previous=[.1,0.],bounds=[-.22,.22],config=cfg,
                 obstacles=[dict(name='actor',center=[.5,0.],a=.2,b=.2,theta=0.,
                     prediction_centers=[[.5,0.],[.49,0.],[.48,0.]],
                     prediction_axes=[[.2,.2],[.205,.205],[.21,.21]])])
        new=copy.deepcopy(old);new['state']=[.01,0.,0.]
        for k in ['prediction_centers','prediction_axes']:
            new['obstacles'][0][k]=old['obstacles'][0][k][1:]
        new['obstacles'][0].update(center=[.49,0.],a=.205,b=.205)
        records=[dict(cycle_id=1,status='ok',command=[.1,0.],command_wall_ms=0.,
                      manager=dict(input_snapshot=old,accepted_validated_steps=2)),
                 dict(cycle_id=2,status='solver_failed_stop',command=[0.,0.],manager=dict(input_snapshot=new))]
        with (p/'tb3_0_solver_trace.jsonl').open('w') as f:
            for r in records:f.write(json.dumps(r)+'\n')
        with (p/'tb3_0.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['cycle_id','ros_time','evaluation_ros_time','evaluation_time'])
            w.writeheader()
            for cycle,t in [(1,0.),(2,gap)]:
                w.writerow(dict(cycle_id=cycle,ros_time=1.+t,evaluation_ros_time=1.+t,evaluation_time=t))

    def test_exact_execution_and_exact_prior_forecast_have_identical_residuals(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.fixture(p);r=diagnose(p)
        self.assertTrue(r['applicable'])
        np.testing.assert_allclose(r['next_pose_minus_zero_delay_model'],0.,atol=1e-15)
        values=[v['maximum_residual'] for v in r['counterfactuals'].values()]
        self.assertLess(max(values)-min(values),1e-12)

    def test_time_gap_is_not_silently_shifted_by_one_node(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.fixture(p,gap=.2);r=diagnose(p)
        self.assertFalse(r['applicable'])
