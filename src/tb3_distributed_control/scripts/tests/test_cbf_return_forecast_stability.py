import unittest
import numpy as np
from test_cbf_closed_gate_returns import snapshot
from audit_cbf_closed_gate_returns import bank, values
from mpc_dcbf_cached_solver import return_forecast_stability, progress_obstacles, obstacle_batch


class ReturnForecastStabilityChecks(unittest.TestCase):
    def test_equal_absolute_time_constant_model_keeps_current_clearance(self):
        snap = snapshot([100.,100.])
        result = bank(snap, 'actor')
        dt = snap['config']['dt']
        obs = snap['obstacles']
        times = np.arange(result['soft_steps']+1)*dt
        h = values(result['states'], obstacle_batch(progress_obstacles(obs,times,snap['config']),len(times)), snap['config']['margin'])
        # Move the preceding model origin back by exactly one nominal step.
        import copy
        old = copy.deepcopy(obs)
        velocity = np.asarray(old[0]['guidance_motion']['models'][0]['velocity'])
        old[0]['guidance_motion']['models'][0]['position'] = (np.asarray(old[0]['center'])-dt*velocity).tolist()
        old[0]['prediction_centers'] = np.asarray(old[0]['prediction_centers'])-dt*velocity
        x = return_forecast_stability(result['states'],h,obs,dict(stamp=1.,obstacles=old),1.1,snap['config'])
        np.testing.assert_allclose(x['reserved_min_h'],h.min(axis=(0,2)),atol=1e-12)
        self.assertLessEqual(x['overlap_end']+x['elapsed'],times[-1]+1e-8)

    def test_tracking_identity_and_new_or_stale_model_require_observation(self):
        snap = snapshot([100.,100.])
        result = bank(snap, 'actor')
        obs=snap['obstacles']; cfg=snap['config']; times=np.arange(result['soft_steps']+1)*cfg['dt']
        h=values(result['states'],obstacle_batch(progress_obstacles(obs,times,cfg),len(times)),cfg['margin'])
        short=return_forecast_stability(result['states'][:,:2],h[:,:,:2],obs,dict(stamp=1.,obstacles=obs),1.15,cfg)
        self.assertEqual(short['reason'],'no_common_preview_nodes')
        self.assertFalse(return_forecast_stability(result['states'],h,obs,None,1.,cfg)['assessed'])
        self.assertFalse(return_forecast_stability(result['states'],h,obs,dict(stamp=1.,obstacles=[]),1.1,cfg)['assessed'])
        self.assertFalse(return_forecast_stability(result['states'],h,obs,dict(stamp=1.,obstacles=obs),1.3,cfg)['assessed'])


if __name__ == '__main__':
    unittest.main()
