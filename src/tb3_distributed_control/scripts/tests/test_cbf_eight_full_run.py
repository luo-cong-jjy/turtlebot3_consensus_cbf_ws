"""Offline full-version protocol and whole-run reporting checks."""
import unittest,sys,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts/tests'),str(P/'scripts')]
from cbf_eight_full_run import profile,validate_cli,verify_parameters,write_report,delta_diagnostic_profile,circle_consistency_profile


class FullEightTests(unittest.TestCase):
    def test_circle_candidate_preserves_hard_increments_and_cannot_masquerade_as_V3(self):
        base=profile();candidate=circle_consistency_profile()
        self.assertEqual(base['effective_model'],candidate['effective_model'])
        self.assertTrue(candidate['effective_model']['delta_limit'])
        self.assertEqual({k for k in set(base['required_parameters'])|set(candidate['required_parameters']) if base['required_parameters'].get(k)!=candidate['required_parameters'].get(k)},
            {'/cbf/dynamic/circle_hypothesis_consistency','/cbf/research_protection_mode'})
        params=dict(candidate['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=candidate)['passed'])
        self.assertFalse(verify_parameters(params,rule=base)['passed'])
        params['/cbf/mpc/delta_limit']=False;self.assertFalse(verify_parameters(params,rule=candidate)['passed'])
    def test_delta_diagnostic_changes_only_increment_setting_and_records_its_scope(self):
        base=profile();alternate=delta_diagnostic_profile()
        differences={k for k in set(base['required_parameters'])|set(alternate['required_parameters']) if base['required_parameters'].get(k)!=alternate['required_parameters'].get(k)}
        self.assertEqual(differences,{'/cbf/mpc/delta_limit','/cbf/research_protection_mode'})
        self.assertEqual({k for k in base['effective_model'] if base['effective_model'][k]!=alternate['effective_model'][k]},{'delta_limit'})
        self.assertTrue(alternate['diagnostic_only']);self.assertTrue(profile()['effective_model']['delta_limit'])
        params=dict(alternate['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=alternate)['passed'])
        self.assertFalse(verify_parameters(params,rule=base)['passed'])
        params['/cbf/dynamic_prediction']=False;self.assertFalse(verify_parameters(params,rule=alternate)['passed'])

    def parameters(self):
        d=dict(profile()['required_parameters']);d['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world');return d
    def test_cannot_label_short_diagnostic_old_method_or_missing_prediction_as_full(self):
        valid=SimpleNamespace(method='ours',duration=180.,seed=733,static_tracking_diagnostic=False,successor_backup_guard=True,no_rosbag=False)
        self.assertEqual(validate_cli(valid,profile()),{})
        for key,value in (('method','baseline'),('duration',15.),('static_tracking_diagnostic',True),('successor_backup_guard',False),('no_rosbag',True)):
            args=SimpleNamespace(**vars(valid));setattr(args,key,value);self.assertIn(key,validate_cli(args,profile()))
        params=self.parameters();self.assertTrue(verify_parameters(params)['passed'])
        params['/cbf/dynamic_prediction']=False;self.assertFalse(verify_parameters(params)['passed'])
    def test_scene_and_full_features_are_fixed(self):
        for key,value in (('/cbf/mpc/formation_intent_support',False),('/cbf/mpc/spatial_pass',False),('/cbf/mpc/successor_backup_guard',False),('/cbf/formation_radius',.5),('/tb3_virtual_leader/leader_node/total_time',15.)):
            p=self.parameters();p[key]=value;self.assertIn(key,verify_parameters(p)['differences'])
        p=self.parameters();p['/cbf/world_file']=str(P/'worlds/consensus_empty.world');self.assertFalse(verify_parameters(p)['passed'])
    def test_incomplete_run_is_not_scored_as_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'run_manifest.json').write_text(json.dumps(dict(method='ours',duration=180.,source_commit='test',full_standard=True)))
            (p/'evaluation.json').write_text(json.dumps(dict(completed=False,metrics_available=False)))
            r=write_report(p);self.assertFalse(r['valid_complete_full_run']);self.assertNotIn('whole_run_error',r)
    def test_whole_run_and_phase_summaries_include_the_entire_run(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);t=np.array([0.,30.,85.,150.,180.]);target=np.zeros((5,len(t),2));pos=target.copy();pos[:,:,0]=t[None,:]/1800.
            error=np.linalg.norm(pos-target,axis=2);np.savez_compressed(p/'comparison_arrays.npz',time=t,positions=pos,targets=target,error=error)
            m=dict(method='ours',duration=180.,source_commit='test',full_standard=True,scene_profile=dict(actors=[dict(event=v) for v in (30,85,150)]))
            (p/'run_manifest.json').write_text(json.dumps(m));robots={str(i):dict(actors={'actor':dict(minimum_proxy_surface_gap=.1)},minimum_static_proxy_gap=.1,minimum_wall_proxy_gap=.1) for i in range(5)}
            (p/'evaluation.json').write_text(json.dumps(dict(completed=True,metrics_available=True,robots=robots,minimum_peer_proxy_gap=-.1,maximum_final_relative_error=.1)))
            (p/'live').mkdir();(p/'live/leader_history.csv').write_text('ros_timestamp,trajectory_time\n10,0\n')
            for i in range(5):
                (p/('command_'+str(i)+'.csv')).write_text('ros_time,v,w\n10,0,0\n11,0.1,0\n190,0,0\n')
                (p/('tb3_'+str(i)+'.csv')).write_text('evaluation_time,status,command_wall_ms,ipopt_wall_ms\n0,feasible_iterate,1,3\n180,solver_failed_stop,2,nan\n')
            r=write_report(p);self.assertTrue(r['valid_complete_full_run']);self.assertFalse(r['comparisons_performed'])
            self.assertAlmostEqual(r['whole_run_error']['time_weighted_mean'],.05)
            self.assertEqual(sum(a['samples'] for a in r['phases']),len(t))
            self.assertEqual(r['safety_proxy']['minimum_peer_gap'],-.1)
            self.assertAlmostEqual(r['robots']['0']['command_motion']['near_stop_seconds'],1.)
            self.assertTrue((p/'full_run_overview.png').exists())
            self.assertTrue(r['mainline_complete_full_run'])
            m['delta_limit_diagnostic']=True;(p/'run_manifest.json').write_text(json.dumps(m))
            diagnosed=write_report(p)
            self.assertTrue(diagnosed['valid_complete_full_run'])
            self.assertFalse(diagnosed['mainline_complete_full_run'])
            self.assertIn('no hard control-increment',diagnosed['limitations'])
            m['delta_limit_diagnostic']=False;m['circle_consistency_candidate']=True
            (p/'run_manifest.json').write_text(json.dumps(m));candidate=write_report(p)
            self.assertTrue(candidate['valid_complete_full_run']);self.assertFalse(candidate['mainline_complete_full_run'])
