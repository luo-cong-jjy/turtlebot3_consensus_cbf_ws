"""Offline regression: archived source must not collide with live launch files."""
import sys,unittest,tempfile,tarfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cbf_eight_capture import source_archive,experiment_launch_command


class LaunchSnapshotTests(unittest.TestCase):
    def test_guard_handoff_changes_only_the_explicit_diagnostic_argument(self):
        with tempfile.TemporaryDirectory() as d:
            package=Path(d);(package/'launch').mkdir()
            (package/'launch/eight_static_tracking_diagnostic.launch').write_text('<launch/>')
            off=experiment_launch_command(package,'ours',15.,package/'out',733,True,True,True)
            on=experiment_launch_command(package,'ours',15.,package/'out',733,True,True,True,True)
            self.assertEqual(on[:-1],off);self.assertEqual(on[-1],'successor_backup_guard:=true')
            (package/'launch/eight_dynamic_development.launch').write_text('<launch/>')
            full=experiment_launch_command(package,'ours',180.,package/'out',733,True,True,False,True)
            self.assertTrue(full[1].endswith('eight_dynamic_development.launch'));self.assertIn('successor_backup_guard:=true',full)
            with self.assertRaises(ValueError):experiment_launch_command(package,'baseline',180.,package/'out',733,True,True,False,True)

    def test_snapshot_keeps_exact_bytes_without_new_loose_launch_resources(self):
        with tempfile.TemporaryDirectory() as d:
            package=Path(d)/'pkg';(package/'launch').mkdir(parents=True);(package/'scripts').mkdir()
            original=package/'launch/eight_static_tracking_diagnostic.launch';original.write_text('<launch/>')
            script=package/'scripts/node.py';script.write_text('#!/usr/bin/python3\n');script.chmod(0o755)
            output=package/'data_collect/run';output.mkdir(parents=True)
            hashes=source_archive(package,output)
            self.assertFalse((output/'source_snapshot').exists())
            self.assertEqual(list(package.rglob('eight_static_tracking_diagnostic.launch')),[original])
            with tarfile.open(output/'source_snapshot.tar') as t:
                data=t.extractfile('launch/eight_static_tracking_diagnostic.launch').read()
                self.assertEqual(data,original.read_bytes());self.assertEqual(hashlib.sha256(data).hexdigest(),hashes['launch/eight_static_tracking_diagnostic.launch'])
                self.assertEqual(t.getmember('scripts/node.py').mode,0o755)

    def test_command_uses_live_absolute_path_despite_existing_source_copies(self):
        with tempfile.TemporaryDirectory() as d:
            package=Path(d)/'pkg';(package/'launch').mkdir(parents=True)
            for name in ('eight_dynamic_development.launch','eight_static_tracking_diagnostic.launch'):
                (package/'launch'/name).write_text('<launch/>')
                old=package/'data_collect/old/source_snapshot/launch'/name;old.parent.mkdir(parents=True,exist_ok=True);old.write_text('<launch/>')
            for diagnostic in (False,True):
                cmd=experiment_launch_command(package,'ours',15.,package/'data_collect/new',733,True,True,diagnostic)
                wanted='eight_static_tracking_diagnostic.launch' if diagnostic else 'eight_dynamic_development.launch'
                self.assertEqual(cmd[:2],['roslaunch',str((package/'launch'/wanted).resolve())])
                self.assertNotIn('tb3_distributed_control',cmd)
                self.assertTrue((package/'data_collect/old/source_snapshot/launch'/wanted).exists())
