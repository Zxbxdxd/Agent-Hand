"""Continuous revolute reach bounds using the measured shoulder and a known rigid wrist point.

A translation here is an optimistic geometric lower bound. It is not a gait request or an IK verdict.
"""
from __future__ import annotations

from math import acos, atan2, ceil, cos, floor, pi, sin, sqrt, tau
import numpy as np

from .common import check, number, unit, vec


def _roots(start, span):
    for k in range(ceil(-start/tau), floor((span-start)/tau)+1):
        yield start+k*tau


class RevoluteReach:
    def __init__(self, *, shoulder_m, wrist_m, axis, pivot_m, signed_rad, reach_m):
        self.shoulder = vec(shoulder_m)
        self.length = number(reach_m, 1e-6, 10.)
        self.span = abs(number(signed_rad, -8*pi, 8*pi))
        check(self.span > 0, "zero_rotation")
        self.sign = 1. if signed_rad > 0 else -1.
        u = unit(axis)*self.sign
        p = vec(pivot_m)
        d = vec(wrist_m) - p
        self.offset = p+u*(u@d)-self.shoulder
        self.arm = d-u*(u@d)
        self.cross = np.cross(u, self.arm)

    def relative(self, theta):
        return self.offset+self.arm*cos(theta)+self.cross*sin(theta)

    def worst(self, shift):
        """Extrema of squared distance along the *entire* signed arc, including both endpoints."""
        d = self.offset-shift
        a, b = float(d@self.arm), float(d@self.cross)
        phi = atan2(b, a)
        choices = (0., self.span, *_roots(phi, self.span))
        theta = max(choices, key=lambda t: a*cos(t)+b*sin(t))
        length = float(np.linalg.norm(self.relative(theta)-shift))
        return theta, length

    def current(self):
        t, d = self.worst(np.zeros(3))
        a, b = float(self.offset@self.arm), float(self.offset@self.cross)
        r = sqrt(a*a+b*b)
        start = float(np.linalg.norm(self.relative(0.)))
        first = None
        if start > self.length+1e-9:
            first = 0.
        elif d > self.length+1e-9 and r > 1e-14:
            value = (self.length**2-self.offset@self.offset-self.arm@self.arm)/(2*r)
            entry = atan2(b, a)-acos(max(-1., min(1., value)))
            first = min(_roots(entry, self.span), default=0.)*self.sign
        return dict(scope="fixed_shoulder_reach_necessary_condition", measured_start_m=start,
                    maximum_distance_m=d, maximum_at_rad=self.sign*t, reach_m=self.length,
                    margin_m=self.length-d, first_unreachable_rad=first, motion_authorized=False,
                    arm_ik_checked=False, minimum_3d_shift_m=max(0., d-self.length))


def closest_point(discs):
    """Exact minimum norm over a finite intersection of closed 2-D discs."""
    points = [np.zeros(2)]
    for i, (a, ra) in enumerate(discs):
        d = float(np.linalg.norm(a))
        if d > ra:
            points.append(a*(1.-ra/d))
        for b, rb in discs[:i]:
            u = b-a
            dist = float(np.linalg.norm(u))
            if dist <= 1e-13 or dist > ra+rb+1e-10 or dist < abs(ra-rb)-1e-10:
                continue
            u /= dist
            length = (ra*ra-rb*rb+dist*dist)/(2*dist)
            offset = np.array([-u[1], u[0]])*sqrt(max(0., ra*ra-length*length))
            points.extend([a+length*u+offset, a+length*u-offset])
    return min((p for p in points if all(np.linalg.norm(p-c) <= r+1e-9 for c, r in discs)),
               key=lambda p: p@p, default=None)


def horizontal_bound(arcs, budget, *, tolerance_m=1e-5, max_checks=18):
    """Common displacement for one or both shoulders. Solve separating discs and certify all arcs."""
    check(arcs and 1 <= max_checks <= 32 and 0 < tolerance_m <= .001, "reach_solver_limits")
    x = np.zeros(3)
    discs = []
    info = dict(scope="translation_only_lower_bound", no_yaw_or_height_change=True,
                tolerance_m=tolerance_m, motion_authorized=False,
                unchecked=["IK", "body", "environment", "other_objects", "visibility", "footprint", "motion"])
    for _ in range(max_checks):
        budget.require()
        worst = None
        for arc in arcs:
            theta, distance = arc.worst(x)
            deficit = distance-arc.length
            if worst is None or deficit > worst[0]:
                worst = (deficit, arc, theta)
        deficit, arc, theta = worst
        if deficit <= tolerance_m:
            return dict(info, status="bound_only", shift_world_xy_m=x[:2].tolist(),
                        lower_bound_m=float(np.linalg.norm(x)), worst_residual_m=deficit, constraints=len(discs))
        point = arc.relative(theta)
        square = arc.length**2 - point[2]**2
        if square < 0:
            return dict(info, status="infeasible", reason="height_shortfall", constraints=len(discs))
        discs.append((point[:2], sqrt(square)))
        next_xy = closest_point(discs)
        if next_xy is None:
            return dict(info, status="infeasible", reason="incompatible_reach_discs", constraints=len(discs))
        x[:2] = next_xy
    return dict(info, status="unknown", reason="refinement_limit", constraints=len(discs))
