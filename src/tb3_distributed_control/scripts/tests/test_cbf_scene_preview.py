import json,sys,unittest
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbf_scene_preview import layout_sdf,actor_sdf
from design_cbf_scenario_suite import MANIFEST


class ScenePreviewTests(unittest.TestCase):
    def test_ground_markings_never_create_collision_geometry(self):
        for case in json.loads(MANIFEST.read_text())['primary_cases']:
            root=ET.fromstring(layout_sdf(case));self.assertGreater(len(root.findall('.//visual')),100);self.assertEqual(root.findall('.//collision'),[])

    def test_actor_has_actual_fixed_radius_collision_and_no_gravity(self):
        for radius in (.12,.18,.22,.24):
            root=ET.fromstring(actor_sdf('preview_actor',radius,'1 0 0 1'))
            self.assertEqual(float(root.findtext('.//collision/geometry/cylinder/radius')),radius)
            self.assertEqual(float(root.findtext('.//visual/geometry/cylinder/radius')),radius)
            self.assertEqual(root.findtext('.//gravity'),'false');self.assertEqual(root.findtext('.//kinematic'),'true')
