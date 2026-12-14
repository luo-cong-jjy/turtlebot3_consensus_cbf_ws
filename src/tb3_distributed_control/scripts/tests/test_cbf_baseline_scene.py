import json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbf_baseline_scene import baseline_reference,make_case,loop_motion,static_clearance,world_name,PACKAGE


class BaselineSceneTests(unittest.TestCase):
    def test_eight_original_origin_speed_and_180_seconds(self):
        c=make_case('eight');self.assertEqual(c['duration'],180.)
        t=np.array([0.,30.,90.,179.9]);p,v=baseline_reference('eight',t);z=t+.1
        np.testing.assert_allclose(p,np.c_[.3+2.5*np.sin(z/15),2.5*np.sin(z/30)])
        np.testing.assert_allclose(v,np.c_[2.5/15*np.cos(z/15),2.5/30*np.cos(z/30)])

    def test_line_is_original_diagonal_not_scaled_horizontal(self):
        c=make_case('line');self.assertEqual(c['duration'],32.)
        t=np.array([0,10,30]);p,v=baseline_reference('line',t)
        np.testing.assert_allclose(p,[-.3,0]+((t+.1)*.15)[:,None]*np.array([1,1])/np.sqrt(2))
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),.15)

    def test_s_keeps_original_full_path_and_arc_option_separate(self):
        self.assertEqual(make_case('s')['duration'],68.)
        p,_=baseline_reference('s',np.array([0.,10.]));np.testing.assert_allclose(p,[[0,.015],[0,1.515]])
        self.assertAlmostEqual(make_case('s_arc')['duration'],2*np.pi*.75/.15)

    def test_periodic_motion_has_both_directions_and_hits_reference(self):
        for k in ('line','s','eight'):
            for a in make_case(k)['actors']:
                t=np.array([a['event'],a['event']+a['period']/2,a['event']+a['period']]);p,v=loop_motion(a,t)
                np.testing.assert_allclose(p,np.tile(a['center'],(3,1)),atol=1e-12)
                self.assertGreater(v[0]@a['direction'],0);self.assertLess(v[1]@a['direction'],0)
                q,_=baseline_reference(k,np.array([a['event']]));i=a['target_slot'];offset=a['nominal_formation_radius']*np.array([np.cos(2*np.pi*i/5),np.sin(2*np.pi*i/5)])
                np.testing.assert_allclose(p[0],q[0]+offset)

    def test_entire_actor_sweeps_clear_original_static_obstacles(self):
        for k in ('line','s','eight'):
            for a in make_case(k)['actors']:
                self.assertGreater(static_clearance(k,np.array(a['center']),np.array(a['direction']),a['amplitude'],a['radius']),.025)

    def test_eight_larger_bodies_have_room_and_reach_current_formation(self):
        actors=make_case('eight')['actors']
        self.assertEqual([a['radius'] for a in actors],[.18,.22,.24])
        for a in actors:
            self.assertEqual(a['nominal_formation_radius'],.4)
            center=np.array(a['center']);direction=np.array(a['direction'])
            # Subtract a grid-resolution bound, rather than ignoring between-sample distances.
            gap=static_clearance('eight',center,direction,a['amplitude'],a['radius'])-a['amplitude']/500
            self.assertGreater(gap,.45)
            points=center+np.array([-1,1])[:,None]*a['amplitude']*direction
            self.assertTrue(np.all(points-a['radius']>[-4.085,-4.015]))
            self.assertTrue(np.all(points+a['radius']<[4.115,4.185]))
            p,_=baseline_reference('eight',np.array([a['event']]))
            self.assertLess(np.linalg.norm(np.array(a['center'])-p[0]),.41)
        lower=actors[2]
        self.assertLess(lower['center'][0],-.8)
        self.assertGreater(static_clearance('eight',np.array(lower['center']),np.array(lower['direction']),lower['amplitude'],lower['radius']),1.)

    def test_eight_uses_original_four_static_obstacles(self):
        import xml.etree.ElementTree as ET
        self.assertEqual(world_name('eight'),'consensus_obstacle_1.world')
        root=ET.parse(PACKAGE/'worlds'/world_name('eight')).getroot()
        obstacles=next(m for m in root.find('world').findall('model') if m.get('name')=='obstacles')
        self.assertEqual(len(obstacles.findall('link')),4)

    def test_each_scene_uses_three_distinct_physical_peak_speeds(self):
        for k in ('eight','line','s'):
            actors=make_case(k)['actors'];self.assertEqual([a['speed'] for a in actors],[.05,.10,.15])
            for a in actors:
                _,v=loop_motion(a,np.array([a['event'],a['event']+a['period']/2]))
                np.testing.assert_allclose(np.linalg.norm(v,axis=1),a['speed'])
