import copy
import unittest
from cbf_three_group_protocol import (GROUPS,COMMON_META,development_plan,formal_plan,
                                     profile_checks,config_digest,aggregate_cases)
from cbf_single_comparison import effective_spatial_prefix_retention


class ThreeGroupProtocolTests(unittest.TestCase):
    def test_development_and_formal_data_have_disjoint_ids_and_fixed_complete_cells(self):
        development=development_plan();formal=formal_plan()
        self.assertEqual(len(development),6);self.assertEqual(len(formal),30)
        self.assertEqual(len({c['case'] for c in development+formal}),36)
        for group in GROUPS:
            for scene in ('active_head_on','active_oblique_crossing'):
                self.assertEqual(sum(c['group']==group and c['scenario']==scene for c in formal),5)
        self.assertFalse(set(c['seed'] for c in development)&set(c['seed'] for c in formal))

    def test_changed_or_missing_common_constraints_are_not_accepted_as_fair(self):
        meta=dict(COMMON_META,control_core='integrated',auxiliary_plan_available=True,
                  spatial_pass=True,suppress_guidance=False)
        self.assertTrue(profile_checks(meta,'O')['passed'])
        for key,value in [('delta_limit',False),('leader_line_velocity',.15),('nlp_budget_ms',100)]:
            changed=dict(meta);changed[key]=value
            self.assertFalse(profile_checks(changed,'O')['passed'])
        missing=dict(meta);missing.pop('delta_w')
        self.assertFalse(profile_checks(missing,'O')['passed'])

    def test_auxiliary_ablation_cannot_be_relabelled_as_independent_reference(self):
        meta=dict(COMMON_META,control_core='integrated',auxiliary_plan_available=True,
                  spatial_pass=False,suppress_guidance=True)
        self.assertTrue(profile_checks(meta,'A')['passed'])
        self.assertFalse(profile_checks(meta,'B')['passed'])

    def test_digest_is_order_independent_and_changes_with_protocol(self):
        a=dict(scene='head_on',limit=.22)
        self.assertEqual(config_digest(a),config_digest(dict(limit=.22,scene='head_on')))
        b=copy.deepcopy(a);b['limit']=.23
        self.assertNotEqual(config_digest(a),config_digest(b))

    def test_failed_runs_stay_in_statistics_and_missing_is_not_zero(self):
        rows=[dict(scenario='active_head_on',group='B',completed=True,passed=True,final_position_error=.1),
              dict(scenario='active_head_on',group='B',completed=True,passed=False,final_position_error=5.),
              dict(scenario='active_head_on',group='B',completed=True,passed=False,final_position_error=None)]
        r=aggregate_cases(rows)['groups'][0]
        self.assertEqual(r['completed'],3);self.assertEqual(r['task_passed'],1)
        self.assertEqual(r['metrics']['final_position_error']['samples'],2)
        self.assertEqual(r['metrics']['final_position_error']['missing_in_completed'],1)
        self.assertEqual(r['metrics']['final_position_error']['mean'],2.55)

    def test_requested_retention_is_inactive_when_continuous_guidance_is_removed(self):
        self.assertFalse(effective_spatial_prefix_retention(False,True,1))
        self.assertFalse(effective_spatial_prefix_retention(False,True,2))
        self.assertTrue(effective_spatial_prefix_retention(True,True,1))
        self.assertTrue(effective_spatial_prefix_retention(True,False,2))

    def test_missing_request_does_not_enable_single_robot_retention(self):
        self.assertFalse(effective_spatial_prefix_retention(True,False,1))
