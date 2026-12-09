import copy
import unittest
from unittest.mock import patch

from test_cbf_closed_gate_returns import snapshot
from mpc_dcbf_cached_solver import (
    CachedMPCProblem, persistent_return_durations, spatial_pass_guidance,
)
import numpy as np


class ReturnAdmissionChecks(unittest.TestCase):
    def test_only_common_duration_from_consecutive_fresh_same_side_inputs(self):
        old = dict(key=['actor', 1], sequence=10, stamp=1., qualified=[3., 6.])
        new = dict(key=['actor', 1], sequence=11, stamp=1.1, qualified=[4.5, 6.])
        self.assertEqual(persistent_return_durations(old, new, .1), [6.])
        for changes in [dict(stamp=1.), dict(stamp=1.2), dict(sequence=12),
                        dict(key=['actor', -1]), dict(key=['new', 1]), dict(qualified=[4.5])]:
            self.assertEqual(persistent_return_durations(old, dict(new, **changes), .1), [])

    def test_validated_candidate_enters_original_selector_after_second_input(self):
        case = snapshot([100., 100.])
        cfg = case['config']
        cfg['spatial_return_admission'] = True
        x, g = np.asarray(case['state']), np.asarray(case['goals'])
        obs = case['obstacles']
        memory = dict(progress_previous=np.asarray(case['previous']), progress_bounds=case['bounds'],
                      spatial_selected=dict(name='actor', start=0., y0=.4, dy0=0.,
                                            target=.4, duration=3., returning=False, side=1),
                      spatial_time=1., intent_sequence=10)
        obs[0]['guidance_motion']['stamp'] = 1.
        spatial_pass_guidance(x, g, obs, cfg, memory)
        first = memory['spatial_summary']['return_admission']
        self.assertTrue(first['current']['qualified'])
        self.assertFalse(first['admitted'])
        self.assertFalse(memory['spatial_selected']['returning'])
        obs[0]['guidance_motion']['stamp'] = 1.1
        memory['intent_sequence'] = 11
        rejected_memory = copy.deepcopy(memory)
        with patch.object(CachedMPCProblem, 'validate', return_value=False):
            spatial_pass_guidance(x, g, obs, cfg, rejected_memory)
        self.assertFalse(rejected_memory['spatial_summary']['return_admission']['admitted'])
        spatial_pass_guidance(x, g, obs, cfg, memory)
        second = memory['spatial_summary']['return_admission']
        self.assertIn(second['selected_duration'], second['admitted'])
        self.assertTrue(memory['spatial_selected']['returning'])
        self.assertFalse(memory['spatial_summary']['return_gate']['eligible'])


if __name__ == '__main__':
    unittest.main()
