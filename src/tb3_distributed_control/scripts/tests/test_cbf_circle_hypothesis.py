"""Measured shape contradictions must not refresh an incompatible circle ID."""
import unittest,numpy as np
from test_cbf_dynamic import inline


def measurement(a=.2,b=.1,span=.4,accepted=True):
    e=inline.Ellipse(0.,0.,a,b,0.,20);e.observed_span=span
    e.circle_candidate=dict(accepted=accepted,center=[0.,0.],radius=.22,enclosure_radius=.30)
    return e


def tracker(enabled=True):
    return inline.DynamicEllipseTracker(geometry_observer='circle',circle_prior_retention=True,
        circle_hypothesis_consistency=enabled,transport_geometry=True)


class CircleHypothesisTests(unittest.TestCase):
    def test_incompatible_span_starts_new_geometry_without_deleting_old_occupancy(self):
        t=tracker();first=measurement();t.update([first],0.);self.assertEqual(first.track_id,1)
        wide=measurement(.55,.055,1.,False);t.update([wide],.1)
        self.assertEqual(wide.track_id,2);self.assertEqual(wide.incompatible_circle_ids,[1])
        self.assertEqual(t.tracks[1]['seen'],0.);self.assertEqual(t.tracks[1]['missed'],1)
        self.assertEqual(t.tracks[2]['observation_kind'],'mvee')
        self.assertEqual({r['id'] for r in t.snapshot(.1)},{1,2})
        for stamp in np.arange(.2,.81,.1):t.update([measurement(.55,.055,1.,False)],float(stamp))
        self.assertEqual(set(t.tracks),{2});self.assertEqual(t.next_id,3)

    def test_degraded_true_circle_keeps_its_prior_and_original_coverage(self):
        t=tracker();t.update([measurement()],0.)
        for stamp in np.arange(.1,1.01,.1):t.update([measurement(.12,.055,.24,False)],float(stamp))
        self.assertEqual(set(t.tracks),{1});self.assertEqual(t.tracks[1]['observation_kind'],'circle')
        self.assertEqual(t.circle_incompatible_pairs,0)
        self.assertGreaterEqual(t.obstacles(t.snapshot(1.),1.)[0]['a'],.30)

    def test_default_path_preserves_the_original_retention_behavior(self):
        t=tracker(False);t.update([measurement()],0.);wide=measurement(.55,.055,1.,False)
        t.update([wide],.1);self.assertEqual(wide.track_id,1)
        self.assertEqual(t.tracks[1]['observation_kind'],'circle')

    def test_opt_in_rejects_unknown_span_or_forced_identity(self):
        t=tracker();e=measurement();del e.observed_span
        with self.assertRaisesRegex(ValueError,'raw-cluster span'):t.update([e],0.)
        t=tracker()
        with self.assertRaisesRegex(ValueError,'forced IDs'):t.update([measurement()],0.,[1])
        with self.assertRaisesRegex(ValueError,'retained circle'):inline.DynamicEllipseTracker(circle_hypothesis_consistency=True)


if __name__=='__main__':unittest.main()
