import argparse
import unittest

from cbf_single_comparison import METHODS, configure, check_metadata, PROTOCOL_VERSION


class SingleComparisonTest(unittest.TestCase):
    def args(self, method):
        return argparse.Namespace(single_comparison_profile=method, robots=1, duration=40.,
            scenario='active_head_on', nominal_mainline_profile=False,
            actuation_delta_profile=False, local_mpc_worker=False, five_motion_profile=False,
            two_motion_profile=False, leader_speed_profile=None, return_stability=False,
            return_admission=False, return_curvature_ff=False, section_clearance=False)

    def test_prediction_and_guidance_are_separately_identifiable(self):
        profiles=[]
        for name in METHODS:
            args=self.args(name);configure(args);profiles.append(vars(args))
        differences=lambda a,b:{k for k in a if a[k]!=b[k]}
        self.assertEqual(differences(profiles[0],profiles[1]),
                         {'single_comparison_profile','prediction_mode'})
        self.assertEqual(differences(profiles[1],profiles[2]),
                         {'single_comparison_profile','spatial_pass','suppress_guidance'})

    def test_missing_or_changed_parameters_cannot_pass_metadata_check(self):
        args=self.args('cv_spatial');configure(args)
        self.assertFalse(check_metadata({},args)['passed'])
        report=check_metadata({},args)
        meta={k:v['expected'] for k,v in report['mismatches'].items() if not k.startswith('protocol.')}
        meta['active_protocol']=dict(version=PROTOCOL_VERSION,reference_start=[.4,0.],
                                     reference_velocity=[.12,0.],body_radius=.13)
        self.assertTrue(check_metadata(meta,args)['passed'])
        meta['delta_limit']=False
        self.assertIn('delta_limit',check_metadata(meta,args)['mismatches'])

    def test_team_profiles_and_different_tasks_are_rejected(self):
        for key,value in [('robots',5),('duration',60),('scenario','active_overtaking'),
                          ('return_admission',True),('local_mpc_worker',True)]:
            args=self.args('cv_spatial');setattr(args,key,value)
            with self.assertRaises(ValueError):configure(args)
