"""Single-pass timing, safe waiting/parking and consistent scene selection."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'scripts/tests')]
from cbf_baseline_scene import make_case,actor_motion,baseline_reference
from cbf_eight_full_run import circle_consistency_profile,one_shot_profile,verify_parameters
from cbf_eight_capture import experiment_launch_command
from audit_cbf_eight_one_shot import audit
from run_cbf_eight_development import summarize


class OneShotSceneTests(unittest.TestCase):
    def test_each_episode_hits_the_original_physical_time_route_once(self):
        case=make_case('eight','one_shot');self.assertFalse(case['loop_playback'])
        self.assertEqual([a['start_time'] for a in case['actors']],[10.,73.,140.])
        self.assertEqual([a['event'] for a in case['actors']],[40.,85.,150.])
        for a in case['actors']:
            p,v=actor_motion(a,np.array([a['event']]))
            leader,_=baseline_reference('eight',np.array([a['event']-.1]));i=a['target_slot']
            offset=.4*np.array([np.cos(i*2*np.pi/5),np.sin(i*2*np.pi/5)])
            np.testing.assert_allclose(p[0],leader[0]+offset,atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(v[0]),a['speed'])

    def test_motion_never_reverses_or_restarts_and_parks_exactly(self):
        for a in make_case('eight','one_shot')['actors']:
            t=np.arange(-2.,300.,.02);p,v=actor_motion(a,t);d=np.array(a['direction'])
            self.assertGreaterEqual(np.diff(p@d).min(),-1e-12)
            self.assertGreaterEqual((v@d).min(),-1e-12)
            parked=t>=a['end_time'];waiting=t<=a['start_time']
            np.testing.assert_array_equal(v[parked],np.zeros((parked.sum(),2)))
            np.testing.assert_array_equal(v[waiting],np.zeros((waiting.sum(),2)))
            np.testing.assert_allclose(p[parked],np.tile(a['final'],(parked.sum(),1)),atol=1e-12)

    def test_twist_matches_smooth_position_prescription(self):
        for a in make_case('eight','one_shot')['actors']:
            t=np.array([a['start_time']-.01,a['start_time']+.01,a['start_time']+.5,a['start_time']+1.,a['event'],a['end_time']-.5,a['end_time'],a['end_time']+.01])
            h=1e-4;p1,_=actor_motion(a,t+h);p0,_=actor_motion(a,t-h);_,v=actor_motion(a,t)
            np.testing.assert_allclose((p1-p0)/(2*h),v,atol=1e-7)

    def test_complete_corridor_checks_include_all_five_paths(self):
        r=audit();self.assertTrue(r['passed'])
        for a in r['actors']:
            self.assertGreater(a['parking_continuous_lower_bound'],.30)
            self.assertGreater(a['waiting_continuous_lower_bound'],.15)
            self.assertGreater(a['static_continuous_lower_bound'],.45)
            self.assertGreater(a['wall_surface_gap'],.08)
            self.assertLess(a['event_nominal_proxy_gap'],0.)
            self.assertTrue(a['starts_inside_all_five'] and a['parks_outside_all_five'])
            self.assertEqual(a['contour_crossings'],[1]*5)
            self.assertGreater(a['initial_inner_surface_lower_bound'],.05)
            self.assertGreater(a['closed_contour_parking_lower_bound'],.30)
            self.assertGreater(a['initial_all_paths_surface_lower_bound'],.15)

    def test_previous_clear_but_inward_parking_design_is_rejected(self):
        case=copy.deepcopy(make_case('eight','one_shot'));a=case['actors'][0]
        cross,_=baseline_reference('eight',np.array([30.-.1]));cross=cross[0]+np.array([.4,0.])
        final=np.array([.3,1.25]);direction=final-cross;direction/=np.linalg.norm(direction)
        initial=cross-a['speed']*(30.-20.-.5)*direction;length=float(np.linalg.norm(final-initial))
        a.update(event=30.,target_slot=0,center=cross.tolist(),initial=initial.tolist(),final=final.tolist(),
            direction=direction.tolist(),travel_distance=length,end_time=20.+length/a['speed']+1.)
        # The old endpoint had positive parking clearance but was inside the
        # upper lobe. The new requirement must reject this geometrically.
        with self.assertRaisesRegex(AssertionError,'start inside'):
            audit(case)

    def test_new_protocol_cannot_be_labelled_as_old_loop_scene(self):
        base=circle_consistency_profile();rule=one_shot_profile(base)
        self.assertEqual(base['effective_model'],rule['effective_model'])
        self.assertNotEqual(base['scene_fingerprint'],rule['scene_fingerprint'])
        self.assertNotIn('scene_profile',base)
        self.assertTrue(rule['id'].endswith('_arrow_minimal_support'))
        params=dict(rule['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=rule)['passed'])
        self.assertFalse(verify_parameters(params,rule=base)['passed'])
        command=experiment_launch_command(P,'ours',180.,Path('/tmp/unused_one_shot_test'),733,True,True,circle_candidate=True,one_shot_scene=True)
        self.assertIn('scene_profile:=one_shot',command)

    def test_evaluator_uses_the_selected_scene_not_hidden_legacy_actor_definitions(self):
        case=copy.deepcopy(make_case('eight','one_shot'));case['actors'][0]['name']='custom_selected_actor'
        t=np.array([0.,40.,85.,150.,179.9]);leader,_=baseline_reference('eight',t-.1);truth=[]
        for k,value in enumerate(t):
            row=dict(ros_time=10.+float(value))
            for i in range(5):
                offset=.4*np.array([np.cos(i*2*np.pi/5),np.sin(i*2*np.pi/5)])
                row['x'+str(i)],row['y'+str(i)]=leader[k]+offset
            for i,a in enumerate(case['actors']):
                position,_=actor_motion(a,np.array([value]));row['ax'+str(i)],row['ay'+str(i)]=position[0]
            truth.append(row)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);summarize(path,truth,10.,{i:[] for i in range(5)},{i:[] for i in range(5)},180.,True,None,None,case)
            r=json.loads((path/'evaluation.json').read_text())
            self.assertIn('custom_selected_actor',r['robots']['0']['actors'])
            self.assertAlmostEqual(r['robots']['1']['actors']['custom_selected_actor']['minimum_proxy_surface_gap'],-.31)


if __name__=='__main__':unittest.main()
