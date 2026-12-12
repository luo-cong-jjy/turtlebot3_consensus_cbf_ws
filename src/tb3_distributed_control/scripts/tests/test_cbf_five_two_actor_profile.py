"""Check the CLI/launch boundary that previously disabled checked worker backup."""
import ast
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
import run_cbf_dynamic_gazebo as runner
from cbf_five_two_actor_profile import configure


class FiveTwoActorProfileTests(unittest.TestCase):
    def test_resolved_shared_args_match_the_actual_five_robot_launch(self):
        path=Path(runner.__file__);main=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        nodes=[]
        for node in main.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='args' for t in node.targets):break
            nodes.append(node)
        scope=dict(vars(runner));exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
        args=scope['parser'].parse_args(['--five-two-actor-profile','--robots','5','--scenario','active_five_double_crossing_v1','--duration','40','--output','/tmp/unused-profile-unit-test'])
        configure(args);file=path.parents[2]/'launch/five_turtlebot3_cbf_two_dynamic.launch';differences=[]
        for arg in ET.parse(file).getroot().findall('arg'):
            name=arg.get('name');value=arg.get('default');key={'local_worker':'local_mpc_worker','speed_case':'leader_speed_profile'}.get(name,name)
            if name in ('gui','open_rviz','scenario','output_dir','gazebo_seed') or not hasattr(args,key) or value is None or '$' in value:continue
            actual=getattr(args,key);actual=str(actual).lower() if isinstance(actual,bool) else str(actual)
            try:equal=float(actual)==float(value)
            except ValueError:equal=actual==value
            if not equal:differences.append((name,value,actual))
        self.assertEqual(differences,[])
        self.assertEqual(args.execution_backup,'true');self.assertEqual(args.transport_geometry,'true')
