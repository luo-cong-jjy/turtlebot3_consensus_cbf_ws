import copy,json,sys,unittest
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbf_scene_arena import prepare_case,occupied,ARENAS,preview_reference
from design_cbf_scenario_suite import MANIFEST,actor_motion


class SceneArenaTests(unittest.TestCase):
    def test_fence_models_are_exact_copies_of_original_worlds(self):
        path=Path(__file__).resolve().parents[2]/'worlds'
        for key,c in ARENAS.items():
            def wall(file):return next(m for m in ET.parse(file).getroot().find('world').findall('model') if m.get('name')==c['wall_model'])
            self.assertEqual(ET.tostring(wall(path/c['source'])),ET.tostring(wall(path/('scene_preview_'+key+'.world'))))

    def test_original_simulation_eight_geometry_does_not_move_or_shrink(self):
        c=next(c for c in json.loads(MANIFEST.read_text())['primary_cases'] if c['kind']=='eight');r=prepare_case(c)
        self.assertEqual(r['preview_transform']['scale'],1.);self.assertEqual(r['preview_transform']['translation'],[0.,0.])

    def test_all_layouts_fit_both_fences_without_scaling_physical_obstacles(self):
        for arena in ARENAS:
            for case in json.loads(MANIFEST.read_text())['primary_cases']:
                before=copy.deepcopy(case);r=prepare_case(case,arena);lo,hi,pair=occupied(r)
                self.assertTrue(np.all(lo>=np.array(ARENAS[arena]['inner_min'])+.35-1e-9));self.assertTrue(np.all(hi<=np.array(ARENAS[arena]['inner_max'])-.35+1e-9));self.assertGreater(pair,0.)
                for old,a in zip(case['actors'],r['actors']):self.assertEqual(a['radius'],old['radius']);self.assertEqual(a['speed'],old['speed']);self.assertNotIn('roles',a)
                self.assertEqual(before,case)

    def test_reference_and_actor_positions_keep_physical_speed_units(self):
        c=next(c for c in json.loads(MANIFEST.read_text())['primary_cases'] if c['kind']=='eight');r=prepare_case(c,'real');self.assertLess(r['preview_transform']['scale'],1.)
        t=np.linspace(1,r['duration']-1,101);h=1e-5
        np.testing.assert_allclose((preview_reference(r,t+h)[0]-preview_reference(r,t-h)[0])/(2*h),preview_reference(r,t)[1],atol=1e-8)
        for a in r['actors']:
            t=np.array([a['event']]);derivative=(actor_motion(a,t+h)[0]-actor_motion(a,t-h)[0])/(2*h)
            self.assertAlmostEqual(np.linalg.norm(derivative[0]),a['speed'],places=8)
