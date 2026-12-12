import argparse
from pathlib import Path
import unittest
import yaml
from cbf_single_comparison import configure

PACKAGE=Path(__file__).resolve().parents[2]


def args():
    return argparse.Namespace(single_comparison_profile='cv_spatial',single_comparison_runtime='worker',
        single_comparison_horizon=10,robots=1,duration=40.,scenario='active_head_on',
        two_actor_isolation=None,two_dynamic_actor_scene=False,nominal_mainline_profile=False,
        actuation_delta_profile=False,local_mpc_worker=False,five_motion_profile=False,
        two_motion_profile=False,leader_speed_profile=None,return_stability=False,
        return_admission=False,return_curvature_ff=False,section_clearance=False)


class ActorIsolationTests(unittest.TestCase):
    def test_scenes_are_exact_single_actor_projections_including_names(self):
        original=yaml.safe_load((PACKAGE/'config/cbf_two_dynamic_actor_scenarios.yaml').read_text())['active_double_crossing_v1']
        isolated=yaml.safe_load((PACKAGE/'config/cbf_two_actor_isolation_scenarios.yaml').read_text())
        self.assertEqual(len(isolated),2)
        for i,name in enumerate(('first','second')):
            self.assertEqual(isolated['active_isolated_'+name+'_v1'],[original[i]])

    def test_control_configuration_equal_to_existing_complete_worker(self):
        base=args();configure(base)
        for name in ('first','second'):
            a=args();a.two_actor_isolation=name;a.scenario='active_isolated_'+name+'_v1';configure(a)
            differences={key for key in vars(base) if getattr(base,key)!=getattr(a,key)}
            self.assertEqual(differences,{'scenario','two_actor_isolation'})

    def test_invalid_combinations_are_rejected(self):
        for key,value in (('two_dynamic_actor_scene',True),('single_comparison_horizon',25),
                          ('single_comparison_profile','cv_dcbf'),('scenario','active_head_on')):
            a=args();a.two_actor_isolation='second';a.scenario='active_isolated_second_v1';setattr(a,key,value)
            with self.assertRaises(ValueError):configure(a)

    def test_all_shared_numeric_acceptance_rules_equal_double_actor_protocol(self):
        single=yaml.safe_load((PACKAGE/'config/cbf_single_matched_protocol.yaml').read_text())
        double=yaml.safe_load((PACKAGE/'config/cbf_two_dynamic_actor_protocol.yaml').read_text())
        for key in single:
            if key!='version':self.assertEqual(single[key],double[key],key)
