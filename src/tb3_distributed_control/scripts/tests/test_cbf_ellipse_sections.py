"""Soft candidate cross-sections of the unchanged inflated safety geometry."""
import unittest
import numpy as np
from test_cbf_cohort_return import inputs # installs the existing pure-module path
from mpc_dcbf_cached_solver import ellipse_section_offsets


class EllipseSectionChecks(unittest.TestCase):
    def test_moving_circle_lateral_offset_is_included(self):
        targets=np.array([[-2.,0.],[0.,0.],[2.,0.]])
        r=ellipse_section_offsets(targets,np.tile([0.,-.2],(3,1)),np.full((3,2),.5),np.ones(3),np.zeros(3),[0.,1.])
        self.assertAlmostEqual(r['positive'],.3);self.assertAlmostEqual(r['negative'],.7)
        self.assertEqual(r['contact_steps'],1)

    def test_longitudinally_disjoint_ellipse_does_not_force_lateral_shift(self):
        r=ellipse_section_offsets(np.array([[2.,0.]]),np.array([[0.,0.]]),np.array([[.5,.5]]),[1.],[0.],[0.,1.])
        self.assertEqual(r,dict(positive=0.,negative=0.,contact_steps=0))

    def test_rotated_ellipse_roots_are_on_original_boundary(self):
        co=np.sqrt(.5);r=ellipse_section_offsets(np.array([[0.,0.]]),np.array([[0.,0.]]),np.array([[1.,.4]]),[co],[co],[0.,1.])
        expected=1/np.sqrt(.5/1.**2+.5/.4**2)
        self.assertAlmostEqual(r['positive'],expected);self.assertAlmostEqual(r['negative'],expected)
        for y in (r['positive'],-r['negative']):
            local=np.array([co*y,co*y]);self.assertAlmostEqual(np.sum((local/[1.,.4])**2),1.)


if __name__=='__main__':unittest.main()
