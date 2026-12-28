"""Measured-geometry reference hypotheses; no side selection, solver fallback, or pose edits."""
import math
import numpy as np

from .common import check, pose, unit, vec


def wrist_references(shoulder_m, world_T_object, side, *, center_object_m, up_world, headings, rolls):
    """Blend axial reach with grip opening, then offer alternate rolls about the reach vector.

    Headings are offsets from the measured shoulder-to-target ray (radians).
    Both axes are returned in the public B74 world frame, not joint targets.
    """
    check(side in ("left","right") and 0 < len(headings)*len(rolls) <= 24, "reference_count")
    t = pose(world_T_object)
    ray = t[:3, :3] @ vec(center_object_m)+t[:3, 3]-vec(shoulder_m)
    check(np.linalg.norm(ray) > 1e-6, "undefined_approach")
    ray /= np.linalg.norm(ray)
    lateral = np.cross(unit(up_world), ray)
    check(np.linalg.norm(lateral) > 1e-5, "undefined_heading")
    lateral *= (1. if side == "right" else -1.)/np.linalg.norm(lateral)
    transverse = np.cross(ray, lateral)
    result = []
    for roll in rolls:
        normal = math.cos(roll)*lateral + math.sin(roll)*transverse
        for heading in headings:
            z = math.cos(heading)*ray-math.sin(heading)*normal
            x = math.sin(heading)*ray+math.cos(heading)*normal
            result.append(dict(frame="world", palm_normal=x.tolist(), wrist_to_knuckles=z.tolist()))
    return result
