"""Historical imports, identity, common scene and explicit per-scan variant."""
import json,subprocess,sys,unittest,tempfile,shutil
from pathlib import Path
import xml.etree.ElementTree as ET
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'scripts/tests')]
from cbf_teacher_static_snapshot import verify_snapshot,identity
from cbf_eight_capture import experiment_launch_command


class TeacherStaticChecks(unittest.TestCase):
    def test_historical_raw_error_columns_are_not_labelled_as_modern_schema(self):
        from cbf_experiment_results import recording_metric_metadata
        from cbf_mpc_core import metric_definitions
        old=recording_metric_metadata('teacher_static');new=recording_metric_metadata('ours')
        self.assertEqual(old['metrics_schema_version'],1)
        self.assertIn('robot heading - leader heading',old['metric_definitions']['heading_error'])
        self.assertEqual(new['metrics_schema_version'],2)
        self.assertEqual(new['metric_definitions'],metric_definitions())

    def test_modified_historical_source_or_math_config_is_rejected(self):
        source=verify_snapshot(P)
        with tempfile.TemporaryDirectory() as directory:
            q=Path(directory)
            for relative in ['config/cbf_teacher_static_source.json','config/cbf_teacher_static_mpc.yaml']+[r['local'] for r in source['files']]:
                target=q/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(P/relative,target)
            file=q/'config/cbf_teacher_static_mpc.yaml';original=file.read_bytes();file.write_bytes(original+b'\n# changed\n')
            with self.assertRaisesRegex(ValueError,'defaults SHA'):verify_snapshot(q)
            file.write_bytes(original);file=q/source['files'][1]['local'];file.write_bytes(file.read_bytes()+b'\n# changed\n')
            with self.assertRaisesRegex(ValueError,'snapshot SHA'):verify_snapshot(q)

    def test_frozen_files_match_original_archive_and_have_explicit_identity(self):
        s=verify_snapshot(P)
        self.assertEqual(s['tag'],'teacher/static-2026-10-20-r04')
        self.assertTrue(all(r['original_oct20_archive_matches'] for r in s['files']))
        a=identity(P);self.assertFalse(a['published_first_paper_baseline'])
        self.assertFalse(a['external_motion_prediction']);self.assertTrue(a['static_accumulation'])
        self.assertFalse(identity(P,True)['static_accumulation'])

    def test_current_original_paper_and_teacher_entries_stay_distinct(self):
        for method,name in [('ours','eight_dynamic_development.launch'),('baseline','eight_dynamic_development.launch'),('teacher_static','eight_teacher_static.launch')]:
            a=experiment_launch_command(P,method,180.,Path('/tmp/unused_teacher_test'),733,True,True)
            self.assertEqual(Path(a[1]).name,name)
        a=experiment_launch_command(P,'teacher_static',180.,Path('/tmp/unused_teacher_test'),733,True,True,teacher_per_scan=True)
        self.assertIn('static_accumulation:=false',a)
        with self.assertRaises(ValueError):experiment_launch_command(P,'ours',180.,Path('/tmp/unused_teacher_test'),733,True,True,teacher_per_scan=True)

    def test_teacher_launch_cannot_start_current_or_published_controller(self):
        root=ET.parse(P/'launch/eight_teacher_static.launch').getroot();nodes=list(root.iter('node'))
        self.assertEqual(sum(n.get('type')=='tb3_controller_teacher_static.py' for n in nodes),5)
        self.assertFalse(any(n.get('type')=='tb3_controller_node_cbf.py' or n.get('args')=='--role baseline' for n in nodes))
        self.assertTrue(any(n.get('type')=='cbf_experiment_results.py' for n in nodes))
        self.assertTrue(any(n.get('args')=='--role actors' for n in nodes))
        self.assertFalse(any(e.get('name','').startswith('/cbf/mpc/') for e in root.iter('param')))

    def test_old_dependencies_really_load_in_separate_process(self):
        code="""import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from cbf_teacher_static_snapshot import load_snapshot
m=load_snapshot(controller=False)
c=m['cbf_mpc_core'].default_config()
m['mpc_dcbf_cached_solver'].MPCSolverManager(c)
m['mpc_dcbf_cached_solver'].CachedMPCProblem(c,12,False)
print(json.dumps({'paths':[Path(v.__file__).name for v in m.values()], 'delta':c['delta_limit'], 'guide':c['guide_velocity_weight']}))
"""
        x=json.loads(subprocess.check_output([sys.executable,'-c',code,str(P/'scripts')],text=True))
        self.assertEqual(x['paths'],['teacher_geometry.py','teacher_solver.py','teacher_core.py'])
        self.assertFalse(x['delta']);self.assertEqual(x['guide'],600.)


if __name__=='__main__':unittest.main()
