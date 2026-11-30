"""Enable existing input-increment constraints inside the unchanged NLP."""
from pathlib import Path
import sys,unittest,xml.etree.ElementTree as ET
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_cached_solver import CachedMPCProblem


class ActuationDeltaChecks(unittest.TestCase):
    def test_body_box_matches_nominal_wheel_command_increment_scale(self):
        model=P.parent/'turtlebot3-noetic-devel/turtlebot3_description/urdf/turtlebot3_burger.gazebo.xacro'
        tree=ET.parse(model);length=float(tree.find('.//wheelSeparation').text);acceleration=float(tree.find('.//wheelAcceleration').text)
        c=default_config();self.assertAlmostEqual(length,.16)
        for dv in (-c['delta_v'],c['delta_v']):
            for dw in (-c['delta_w'],c['delta_w']):
                self.assertLessEqual(max(abs(dv-length/2*dw),abs(dv+length/2*dw)),acceleration*c['dt']+1e-12)

    def test_constraints_add_rows_without_changing_optimization_variables(self):
        c=default_config();plain=CachedMPCProblem(c,0,False);limited=CachedMPCProblem(dict(c,delta_limit=True),0,True)
        self.assertEqual(plain.opti.nx,limited.opti.nx);self.assertEqual(limited.opti.ng-plain.opti.ng,2*c['horizon'])

    def test_solver_honours_first_increment_and_still_can_reverse(self):
        c=default_config();c.update(delta_limit=True,execution_backup=True)
        p=CachedMPCProblem(c,0,True);x=np.zeros(3);previous=np.array([.18,0.]);goals=np.zeros((11,3));goals[:,0]=-.015*np.arange(11)
        u=np.tile(previous,(10,1));q=np.tile([-.15,0.],(10,1))
        result=p.solve(x,goals,[],[-.22,.22],previous,u,q)
        self.assertTrue(p.validate(result,x,[],[-.22,.22],previous))
        self.assertGreaterEqual(result['controls'][0,0],.18-.06-2e-6)
        self.assertLess(result['controls'][-1,0],0.)
        increments=np.diff(np.vstack((previous,result['controls'])),axis=0)
        wheels=np.column_stack((increments[:,0]-.08*increments[:,1],increments[:,0]+.08*increments[:,1]))
        self.assertLessEqual(np.abs(wheels).max(),.1+2.16e-6)
        self.assertLessEqual(np.abs(result['controls'][:,0]).max(),.22+2e-6)


if __name__=='__main__':unittest.main()
