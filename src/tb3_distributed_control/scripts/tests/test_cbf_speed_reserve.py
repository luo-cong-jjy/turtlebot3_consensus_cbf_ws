"""Freeze a lower-speed experiment without quietly removing the encounter."""
import copy
from pathlib import Path
import sys,unittest
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_cbf_five_motion import validate_scene

C=Path(__file__).resolve().parents[2]/'config'
def read(name):return yaml.safe_load((C/name).read_text())


class SpeedReserveChecks(unittest.TestCase):
    def test_original_acceptance_and_geometry_are_preserved_except_declared_task(self):
        base=read('cbf_five_bin012_protocol.yaml')
        for mode in ('original','aligned'):
            p=read('cbf_speed012_'+mode+'_protocol.yaml')
            self.assertEqual(set(p),set(base))
            for k in set(base)-{'version','reference_velocity','spatial_required','role_basis'}:
                self.assertEqual(p[k],base[k],k)
            self.assertEqual(p['reference_velocity'],[.12,0.])

    def test_phase_alignment_retains_same_path_and_crossing_gap(self):
        old=read('cbf_bin012_scenarios.yaml');new=read('cbf_speed012_aligned_scenarios.yaml')
        a=old['active_oblique_crossing'][0];b=new['active_oblique_crossing'][0]
        old_time=.85/.1;new_time=old_time*.15/.12;delay=new_time-old_time
        np.testing.assert_allclose(np.asarray(b['start']),np.asarray(a['start'])-delay*np.asarray(a['velocity']))
        old_point=np.asarray(a['start'])+old_time*np.asarray(a['velocity'])
        new_point=np.asarray(b['start'])+new_time*np.asarray(b['velocity'])
        np.testing.assert_allclose(old_point,new_point,atol=1e-12)
        self.assertAlmostEqual(old_point[0]-(.4+.15*old_time),new_point[0]-(.4+.12*new_time))
        self.assertEqual(a['velocity'],b['velocity']);self.assertEqual(a['radius'],b['radius'])
        for scenario in ('active_head_on','active_overtaking'):self.assertEqual(old[scenario],new[scenario])

    def test_roles_follow_pretrial_geometry_and_aligned_retains_two_conflicts(self):
        for mode in ('original','aligned'):
            p=read('cbf_speed012_'+mode+'_protocol.yaml')
            scenes=read('cbf_speed012_aligned_scenarios.yaml' if mode=='aligned' else 'cbf_bin012_scenarios.yaml')
            for name,spec in scenes.items():validate_scene(p,spec[0],name)
            self.assertEqual(np.flatnonzero(p['spatial_required']['active_oblique_crossing']).tolist(),[0,4] if mode=='aligned' else [4])

    def test_trial_cannot_relax_threshold_or_change_actor_after_freeze(self):
        p=read('cbf_speed012_aligned_protocol.yaml');spec=read('cbf_speed012_aligned_scenarios.yaml')['active_oblique_crossing'][0]
        for key,value in [('minimum_rolling_speed',.06),('maximum_final_pair_error',.3),('reference_velocity',[.15,0.])]:
            altered=copy.deepcopy(p);altered[key]=value
            with self.assertRaises(ValueError):validate_scene(altered,spec,'active_oblique_crossing')
        altered=copy.deepcopy(spec);altered['start'][0]+=.1
        with self.assertRaises(ValueError):validate_scene(p,altered,'active_oblique_crossing')


if __name__=='__main__':unittest.main()
