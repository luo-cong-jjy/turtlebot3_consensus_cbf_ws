"""ROS-free durable CSV capture and cooperative signal handling."""
import csv,json,os,signal,threading,time,tarfile,hashlib,io
from pathlib import Path


def source_archive(package,output):
    """Keep exact source bytes without exposing duplicate ROS resources."""
    package=Path(package);output=Path(output);manifest={}
    with tarfile.open(output/'source_snapshot.tar','x') as archive:
        for folder in ('scripts','纯仿真代码','launch','config','worlds','urdf','rviz'):
            for f in sorted((package/folder).rglob('*')):
                if not f.is_file() or f.suffix not in ('.py','.sh','.launch','.json','.yaml','.world','.xacro','.rviz'):continue
                relative=f.relative_to(package);content=f.read_bytes();stat=f.stat()
                entry=tarfile.TarInfo(str(relative));entry.size=len(content);entry.mode=stat.st_mode & 0o777;entry.mtime=int(stat.st_mtime)
                archive.addfile(entry,io.BytesIO(content));manifest[str(relative)]=hashlib.sha256(content).hexdigest()
    return manifest


def experiment_launch_command(package,method,duration,output,seed,gui,rviz,diagnostic=False,successor_guard=False,teacher_per_scan=False,delta_diagnostic=False,circle_candidate=False,one_shot_scene=False,outbound_update=False,geometry_reacquisition=False,corridor_geometry=False,full_window_backup=False,peer_braking=False,execution_window=False,peer_conflict_window=False,static_dynamic=False,reference_circle=False):
    if reference_circle and not static_dynamic:raise ValueError('Reference circle requires static/dynamic candidate')
    if static_dynamic and not peer_conflict_window:raise ValueError('Static/dynamic candidate requires current peer-conflict controller')
    if peer_conflict_window and not execution_window:raise ValueError('Peer-conflict full-window candidate requires execution response')
    if execution_window and not peer_braking:raise ValueError('Execution-aware window uses the separate peer-braking candidate')
    if peer_braking and not full_window_backup:raise ValueError('Peer braking requires the separate full-window candidate')
    if full_window_backup and not corridor_geometry:raise ValueError('Full-window backup uses the separate corridor candidate')
    if corridor_geometry and (not outbound_update or geometry_reacquisition):raise ValueError('Corridor geometry excludes coarse reacquisition and requires the update candidate')
    if geometry_reacquisition and not outbound_update:raise ValueError('Geometry reacquisition uses the separate full update candidate')
    if outbound_update and not (circle_candidate and one_shot_scene):raise ValueError('Update preference requires the circle candidate and preserved arrow scene')
    if one_shot_scene and diagnostic:raise ValueError('One-shot scene is separate from static tracking diagnosis')
    if circle_candidate and (method!='ours' or diagnostic or teacher_per_scan or delta_diagnostic):
        raise ValueError('Circle consistency needs its separate delta-enabled ours entry')
    if delta_diagnostic and (method!='ours' or diagnostic or teacher_per_scan):
        raise ValueError('Delta diagnosis requires the separate complete ours entry')
    if teacher_per_scan and method!='teacher_static':raise ValueError('Teacher per-scan override requires teacher_static')
    if successor_guard and method!='ours':
        raise ValueError('Successor guard is an ours control option, not an original-baseline change')
    entry='eight_static_tracking_diagnostic.launch' if diagnostic else 'eight_dynamic_development.launch'
    if method=='teacher_static':entry='eight_teacher_static.launch'
    if delta_diagnostic:entry='eight_delta_diagnostic.launch'
    if circle_candidate:entry='eight_circle_consistency.launch'
    path=(Path(package)/'launch'/entry).resolve()
    if not path.is_file():raise FileNotFoundError(path)
    command=['roslaunch',str(path),'method:='+method,'total_time:='+str(duration),
        'output_dir:='+str(output),'gazebo_seed:='+str(seed),'gui:='+str(gui).lower(),
        'open_rviz:='+str(rviz).lower()]
    if successor_guard:command.append('successor_backup_guard:=true')
    if teacher_per_scan:command.append('static_accumulation:=false')
    if one_shot_scene:command.append('scene_profile:=one_shot')
    if outbound_update:command.append('outbound_update_preference:=true')
    if geometry_reacquisition:command.extend(['geometry_reacquisition:=true','soft_trigger:=0.04'])
    if corridor_geometry:command.extend(['corridor_geometry:=true','soft_trigger:=0.04'])
    if full_window_backup:command.append('full_window_backup:=true')
    if peer_braking:command.append('peer_braking_prediction:=true')
    if execution_window:command.append('execution_aware_window:=true')
    if peer_conflict_window:command.append('peer_conflict_window:=true')
    if static_dynamic:command.append('static_dynamic_separation:=true')
    if reference_circle:command.append('reference_circle_envelope:=true')
    return command


class LiveJournal:
    def __init__(self,path):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=False)
        self.lock=threading.RLock();self.files={};self.writers={};self.flush_time={};self.closed=False;self.error=None
    def append(self,channel,row):
        with self.lock:
            if self.closed:return False
            try:
                fresh=channel not in self.files
                if fresh:
                    f=(self.path/(channel+'.csv')).open('x',newline='');self.files[channel]=f
                    self.writers[channel]=csv.DictWriter(f,fieldnames=list(row));self.writers[channel].writeheader()
                    self.flush_time[channel]=0.
                self.writers[channel].writerow(row);now=time.monotonic()
                if fresh or now-self.flush_time[channel]>=1.:
                    self.files[channel].flush();self.flush_time[channel]=now
                return True
            except Exception as exc:self.error=repr(exc);raise
    def close(self):
        with self.lock:
            if self.closed:return []
            self.closed=True;errors=[]
            for name,f in self.files.items():
                try:f.flush();os.fsync(f.fileno())
                except OSError as exc:errors.append(dict(channel=name,error=repr(exc)))
                finally:f.close()
            return errors


class StopRequest:
    def __init__(self):
        self.event=threading.Event();self.signal_number=None;self.count=0;self.previous={}
    def receive(self,number,_frame):
        self.count+=1
        if self.signal_number is None:self.signal_number=number
        self.event.set()
    def install(self):
        for number in (signal.SIGINT,signal.SIGTERM):
            self.previous[number]=signal.getsignal(number);signal.signal(number,self.receive)
    def restore(self):
        for number,handler in self.previous.items():signal.signal(number,handler)


def atomic_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    temporary.replace(path)


def finalize_capture(path,summarizer,arguments,metadata,plotter):
    """Always leave raw-save status, even if optional offline analysis fails."""
    path=Path(path);status=dict(metadata);status['analysis_errors']=[];status['figures']=[];evaluation_valid=False
    try:
        summarizer(*arguments)
        e=json.loads((path/'evaluation.json').read_text())
        e.update(exit_reason=status['exit_reason'],planned_duration=status['planned_duration'],
            evaluation_duration=status['evaluation_duration'],interrupted=status['interrupted'],
            static_tracking_diagnostic=status['static_tracking_diagnostic'],
            successor_backup_guard=status.get('successor_backup_guard',False))
        atomic_json(path/'evaluation.json',e)
        evaluation_valid=True
        if status.get('full_standard',False):
            from cbf_eight_full_run import write_report
            write_report(path)
            status['full_run_report']='full_run_report.json'
    except Exception as exc:status['analysis_errors'].append('Offline summary: '+repr(exc))
    if not status['analysis_errors']:
        try:status['figures']=plotter(path,status['method'],status['static_tracking_diagnostic'])
        except Exception as exc:status['analysis_errors'].append('Figures: '+repr(exc))
    status.update(evaluation_available=evaluation_valid,raw_bag_closed=(path/'sensor_inputs.bag').exists(),
        raw_bag_active_preserved=(path/'sensor_inputs.bag.active').exists(),raw_data_saved=not status['save_errors'],
        trajectory_available=status.get('truth_samples',0)>0,
        data_scope='trajectory_and_logs' if status.get('truth_samples',0)>0 else 'startup_logs_only')
    atomic_json(path/'exit_status.json',status)
    if status['raw_data_saved']:
        (path/'RUN_SAVED').write_text('Raw capture finalized. Read exit_status.json for completion/analysis status; saved does not mean task success.\n')
    return status


def plot_capture(path,method,diagnostic=False):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analyze_cbf_eight_development import static_plot
    path=Path(path);file=path/'comparison_arrays.npz'
    if not file.exists():return []
    data=np.load(file);colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd'];saved=[]
    fig,ax=plt.subplots(figsize=(7,7),constrained_layout=True);static_plot(ax)
    leader=data['targets'][0]-[.4,0];ax.plot(leader[:,0],leader[:,1],'k--',lw=1,label='Original leader')
    for i in range(5):
        q=data['positions'][i];ax.plot(q[:,0],q[:,1],lw=1.1,color=colors[i],label='Robot '+str(i+1))
    title='Static-tracking diagnostic' if diagnostic else method+' (development)'
    manifest=path/'run_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()).get('full_standard'):
        title='Latest full eight candidate (captured %.1fs)'%float(data['time'][-1])
    if diagnostic and manifest.exists() and json.loads(manifest.read_text()).get('successor_backup_guard'):
        title+=' + successor guard'
    ax.set(title=title,xlabel='x (m)',ylabel='y (m)',xlim=(-4.3,4.4),ylim=(-4.3,4.4));ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=8)
    name='capture_trajectory.png';fig.savefig(path/name,dpi=180);plt.close(fig);saved.append(name)
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    for i in range(5):ax.plot(data['time'],data['error'][i],lw=1.1,color=colors[i],label='Robot '+str(i+1))
    ax.set(xlabel='Logical time (s)',ylabel='Nominal position error (m)',title=title);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=5)
    name='capture_position_error.png';fig.savefig(path/name,dpi=180);plt.close(fig);saved.append(name)
    return saved
