"""Signed hinge motion, first infeasible interval, and a common two-shoulder bound."""
import math
import unittest

import numpy as np

from ..common import Budget, Decline
from ..reach import RevoluteReach, closest_point, horizontal_bound


def make(start, pivot, rad, length, shoulder=(0.,0.,0.)):
    return RevoluteReach(shoulder_m=shoulder, wrist_m=start, axis=[0.,0.,1.],
                         pivot_m=pivot, signed_rad=rad, reach_m=length)


class Reach(unittest.TestCase):
    def test_middle_of_arc_fails_although_both_ends_pass(self):
        for sign in (1.,-1.):
            arc = make([0.,0.,0.], [1.,0.,0.], sign*2*math.pi, 1.)
            r = arc.current()
            self.assertAlmostEqual(r["maximum_distance_m"], 2.)
            self.assertAlmostEqual(r["maximum_at_rad"], sign*math.pi)
            self.assertAlmostEqual(r["first_unreachable_rad"], sign*math.pi/3)
            limit = horizontal_bound([arc], Budget(200))
            self.assertAlmostEqual(limit["lower_bound_m"], 1., places=5)
            self.assertFalse(limit["motion_authorized"])

    def test_vertical_and_counterposed_infeasibility(self):
        a = make([1.,0.,0.], [1.,0.,0.], 1., .6)
        b = make([-1.,0.,0.], [-1.,0.,0.], 1., .6)
        c = make([0.,0.,1.], [0.,0.,0.], 1., .5)
        self.assertEqual(horizontal_bound([a,b], Budget(200))["reason"], "incompatible_reach_discs")
        self.assertEqual(horizontal_bound([c], Budget(200))["reason"], "height_shortfall")
        self.assertEqual(a.current()["first_unreachable_rad"], 0.)

    def test_analytic_extrema_against_dense_path(self):
        rng = np.random.default_rng(1205)
        for i in range(40):
            arc = make(rng.normal(size=3).tolist(), rng.normal(size=3).tolist(),
                       float(rng.uniform(-12., 12.)), float(rng.uniform(.2,2.)))
            grid = np.linspace(0, arc.span, 10001)
            distances = np.linalg.norm(arc.offset + np.cos(grid)[:,None]*arc.arm +
                                       np.sin(grid)[:,None]*arc.cross, axis=1)
            r = arc.current()
            self.assertGreaterEqual(r["maximum_distance_m"]+1e-10, float(distances.max()))
            self.assertLess(r["maximum_distance_m"]-float(distances.max()), 1e-5)
            limit = r["first_unreachable_rad"]
            if limit is not None and limit != 0:
                self.assertAlmostEqual(np.linalg.norm(arc.relative(abs(limit))), arc.length)
            if np.max(distances) > arc.length:
                self.assertIsNotNone(limit)

    def test_bound_in_public_evaluation_without_moving(self):
        from .test_planning import door_case
        from .fixtures import T
        from ..service import Service
        s, r = door_case(limit=True)
        s.publish("arm_geometry", "left", dict(side="left", profile_ref="left", frame_id=s.binding.frame,
                  source="measured_fk", shoulder_m=[-.3,0.,0.], wrist_T_palm=T(), upper_m=.2, fore_m=.21))
        out = Service(s).compute(r, remaining_ms=200)
        self.assertLess(out["reach_hints"][0]["fixed_shoulder"]["margin_m"], 0)
        self.assertEqual(out["suggestions"][0], "review_measured_stance")
        self.assertEqual(out["feasibility"]["first_failure"]["reason"], "wrist_limit")
        self.assertFalse(out["motion_authorized"])

    def test_closest_common_boundary(self):
        r = closest_point([(np.array([1.,1.]),1.1),(np.array([1.,-1.]),1.1)])
        self.assertAlmostEqual(r[0], 1.-math.sqrt(.21))
        self.assertAlmostEqual(r[1], 0.)
