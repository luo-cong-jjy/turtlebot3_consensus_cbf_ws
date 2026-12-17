"""Filesystem/signal tests only: never start ROS or Gazebo."""
import csv,json,os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cbf_eight_capture import LiveJournal,StopRequest,atomic_json,finalize_capture
from run_cbf_eight_development import summarize


def metadata():
    return dict(exit_reason='user_interrupt',planned_duration=180.,evaluation_duration=2.,
        interrupted=True,method='ours',static_tracking_diagnostic=True,save_errors=[],
        experiment_completed=False,raw_bag_enabled=False)


class UserCaptureTests(unittest.TestCase):
    def test_last_buffered_rows_survive_close_and_late_callback_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);journal=LiveJournal(p/'live')
            for i in range(8):journal.append('command_0',dict(time=i,v=.1,w=0.))
            self.assertEqual(journal.close(),[]);self.assertFalse(journal.append('command_0',dict(time=9,v=.1,w=0.)))
            with (p/'live/command_0.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),8);self.assertEqual(rows[-1]['time'],'7')

    def test_analysis_failure_preserves_raw_and_reports_missing_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);journal=LiveJournal(p/'live');journal.append('world_truth',dict(ros_time=1.,x0=.7));journal.close()
            def broken():raise ValueError('synthetic offline analysis error')
            result=finalize_capture(p,broken,(),metadata(),lambda *_:[])
            self.assertTrue(result['raw_data_saved']);self.assertFalse(result['evaluation_available'])
            self.assertTrue(result['analysis_errors']);self.assertTrue((p/'RUN_SAVED').exists())
            self.assertTrue((p/'live/world_truth.csv').exists())

    def test_raw_write_error_is_not_reported_as_fully_saved(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=metadata();m['save_errors']=['synthetic disk error']
            def summary():atomic_json(p/'evaluation.json',dict(metrics_available=False))
            result=finalize_capture(p,summary,(),m,lambda *_:[])
            self.assertFalse(result['raw_data_saved']);self.assertFalse((p/'RUN_SAVED').exists())

    def test_partial_exit_is_not_promoted_to_completed_experiment(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);cmd={i:[dict(ros_time=10.,v=0.,w=0.)] for i in range(5)};hist={i:[] for i in range(5)}
            m=metadata()
            result=finalize_capture(p,summarize,(p,[],None,cmd,hist,2.,False,None,None),m,lambda *_:[])
            self.assertFalse(result['experiment_completed']);self.assertTrue(result['raw_data_saved'])
            self.assertFalse(result['trajectory_available']);self.assertEqual(result['data_scope'],'startup_logs_only')
            e=json.loads((p/'evaluation.json').read_text());self.assertTrue(e['interrupted']);self.assertFalse(e['completed'])
            self.assertEqual(e['planned_duration'],180.);self.assertEqual(e['evaluation_duration'],2.)

    def test_sigint_and_sigterm_finalize_real_csv_in_child_process(self):
        module_dir=str(Path(__file__).resolve().parent)
        source=r'''
import sys,time,json
from pathlib import Path
sys.path.insert(0,sys.argv[2])
from cbf_eight_capture import LiveJournal,StopRequest,atomic_json,finalize_capture
p=Path(sys.argv[1]);journal=LiveJournal(p/'live');stop=StopRequest();stop.install()
for i in range(3):journal.append('command_0',dict(time=i,v=.1,w=0.))
(p/'ready').write_text('ready')
while not stop.event.wait(.01):journal.append('command_0',dict(time=3,v=.1,w=0.))
errors=journal.close()
def summary():atomic_json(p/'evaluation.json',dict(completed=False,metrics_available=False))
m=dict(exit_reason='user_interrupt',method='ours',static_tracking_diagnostic=True,
 planned_duration=180.,evaluation_duration=2.,interrupted=True,save_errors=errors,
 experiment_completed=False,raw_bag_enabled=False,signal_number=stop.signal_number)
finalize_capture(p,summary,(),m,lambda *_:[]);stop.restore()
'''
        for sig in (signal.SIGINT,signal.SIGTERM):
            with self.subTest(signal=sig),tempfile.TemporaryDirectory() as d:
                p=Path(d);child=subprocess.Popen([sys.executable,'-c',source,d,module_dir],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                try:
                    end=time.monotonic()+5
                    while not (p/'ready').exists() and time.monotonic()<end and child.poll() is None:time.sleep(.01)
                    self.assertTrue((p/'ready').exists());child.send_signal(sig);stdout,stderr=child.communicate(timeout=5)
                    self.assertEqual(child.returncode,0,stderr.decode());self.assertTrue((p/'RUN_SAVED').exists())
                    status=json.loads((p/'exit_status.json').read_text());self.assertEqual(status['signal_number'],sig)
                    self.assertFalse(status['experiment_completed']);self.assertTrue(status['raw_data_saved'])
                    with (p/'live/command_0.csv').open() as f:self.assertGreaterEqual(len(list(csv.DictReader(f))),3)
                finally:
                    if child.poll() is None:child.kill();child.communicate()

    def test_help_is_available_without_ros_or_gazebo(self):
        script=Path(__file__).with_name('run_cbf_eight_development.py')
        result=subprocess.run([sys.executable,str(script),'--help'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5)
        self.assertEqual(result.returncode,0,result.stderr.decode());self.assertIn('--gui',result.stdout.decode());self.assertIn('--output',result.stdout.decode())
