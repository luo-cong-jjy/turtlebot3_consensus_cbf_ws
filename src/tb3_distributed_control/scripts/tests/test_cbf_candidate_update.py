"""Candidate preference preserves original safety qualification and autonomy."""
import sys,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts/tests'),str(P/'纯仿真代码')]
from mpc_dcbf_candidate_update import prefer_update_reserve
from cbf_eight_full_run import circle_consistency_profile,one_shot_profile,outbound_update_profile,verify_parameters
from cbf_eight_capture import experiment_launch_command


class CandidateUpdateTests(unittest.TestCase):
    def test_thin_old_reference_yields_to_existing_qualified_alternative(self):
        mask,detail=prefer_update_reserve([True,True,False],[False]*3,dict(assessed=True,reserved_min_h=[.0026,.0207,.9]))
        np.testing.assert_array_equal(mask,[False,True,False]);self.assertTrue(detail['applied'])

    def test_unqualified_reference_never_becomes_a_new_option(self):
        mask,detail=prefer_update_reserve([True,False],[False,False],dict(assessed=True,reserved_min_h=[.002,.9]))
        np.testing.assert_array_equal(mask,[True,False]);self.assertFalse(detail['applied'])

    def test_missing_assessment_preserves_original_policy(self):
        mask,detail=prefer_update_reserve([True,False,True],[False]*3,dict(assessed=False,reason='external_track_set_changed'))
        np.testing.assert_array_equal(mask,[True,False,True]);self.assertFalse(detail['applied'])

    def test_returns_and_both_sides_with_sufficient_reserve_are_preserved(self):
        mask,_=prefer_update_reserve([True]*3,[False,False,True],dict(assessed=True,reserved_min_h=[.02,.03,-.1]))
        np.testing.assert_array_equal(mask,[True]*3)

    def test_no_qualified_reference_does_not_manufacture_a_solution(self):
        mask,_=prefer_update_reserve([False,False],[False,False],dict(assessed=True,reserved_min_h=[.2,.3]))
        self.assertFalse(mask.any())

    def test_nominal_candidate_is_preserved_even_when_an_outbound_alternative_is_preferred(self):
        mask,_=prefer_update_reserve([True,True,True],[True,False,False],dict(assessed=True,reserved_min_h=[.001,.002,.03]))
        np.testing.assert_array_equal(mask,[True,False,True])

    def test_invalid_assessment_is_rejected(self):
        with self.assertRaises(ValueError):prefer_update_reserve([True],[False],dict(assessed=True,reserved_min_h=[float('nan')]))

    def test_separate_entry_and_protocol_cannot_be_labelled_as_old_candidate(self):
        old=one_shot_profile(circle_consistency_profile());new=outbound_update_profile(old)
        self.assertNotEqual(new['id'],old['id']);self.assertEqual(new['scene_fingerprint'],old['scene_fingerprint'])
        self.assertEqual(new['effective_model'],old['effective_model'])
        params=dict(new['required_parameters']);params['/cbf/world_file']=str(P/'worlds/consensus_obstacle_1.world')
        self.assertTrue(verify_parameters(params,rule=new)['passed']);self.assertFalse(verify_parameters(params,rule=old)['passed'])
        command=experiment_launch_command(P,'ours',180.,Path('/tmp/no_launch'),733,True,True,circle_candidate=True,one_shot_scene=True,outbound_update=True)
        self.assertIn('outbound_update_preference:=true',command)


if __name__=='__main__':unittest.main()
