"""Estimate remaining travel for an upright cylinder above a registered horizontal support.

Only geometric clearance is observable. Neither alignment nor the absence
of a gap can certify weight transfer, contact, detachment or task completion.
"""

import numpy as np

from .common import Rejection, require, scalar
from .landing import in_air


def clearance(samples, now_s, *, plane_z_m, radius_m, height_m, limit_m, error_m):
    """A one-shot downward adjustment, bounded by the least recent clearance.

    error_m must include the registered plane, marker and object geometry
    errors projected along the surface normal. The caller must reobserve
    before any next segment.
    """
    plane = scalar(plane_z_m, "plane_z_m")
    r = scalar(radius_m, "radius_m", 0.001, 1.0)
    h = scalar(height_m, "height_m", 0.002, 2.0)
    cap = scalar(limit_m, "limit_m", 0.0, 0.003)
    epsilon = scalar(error_m, "error_m", 0.0, 0.05)
    now = scalar(now_s, "now_s", 0.0)
    require(
        len(samples) == 5 and all(type(row) is dict for row in samples),
        "need_five_frames",
        "stale_observation",
    )
    try:
        poses = np.asarray([x.get("world_T_body") for x in samples], float)
    except (TypeError, ValueError) as exc:
        raise Rejection("invalid_request", "invalid_pose_matrix") from exc
    require(
        poses.shape == (5, 4, 4)
        and np.isfinite(poses).all()
        and np.allclose(poses[:, 3], [0, 0, 0, 1], rtol=0.0, atol=1.0e-8),
        "invalid_pose_matrix",
    )
    rot = poses[:, :3, :3]
    require(
        np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), rtol=0.0, atol=1.0e-6)
        and (np.linalg.det(rot) > 0.0).all(),
        "invalid_pose_rotation",
    )
    rows = [
        dict(s, xy_m=t[:2, 3].tolist()) for s, t in zip(samples, poses, strict=True)
    ]
    in_air(rows, poses[-1, :2, 3], now, limit_m=0.0, speed_bound_m_s=0.008)
    require(
        float(np.min(rot[:, 2, 2])) >= np.cos(np.deg2rad(8.0)),
        "tilted_payload",
        "insufficient_observation",
    )
    gaps = (
        poses[:, 2, 3]
        - plane
        - 0.5 * h * rot[:, 2, 2]
        - r * np.linalg.norm(rot[:, 2, :2], axis=1)
    )
    times = np.asarray([s["time_s"] for s in samples])
    rates = np.abs(np.diff(gaps) / np.diff(times))
    require(
        float(np.max(rates)) <= 0.008 and np.ptp(gaps) <= 0.001,
        "height_not_settled",
        "stale_observation",
    )
    available = float(np.min(gaps)) - epsilon - 0.008 * (now - times[-1])
    correction = min(cap, max(0.0, available))
    return correction, {
        "source": rows[-1]["source"],
        "instance": rows[-1]["instance"],
        "time_s": times[-1],
        "projected_gap_m": gaps.tolist(),
        "min_after_error_m": available,
        "max_m": cap,
        "error_m": epsilon,
        "descent_m": correction,
        "contact": None,
        "support": None,
        "release": None,
    }
