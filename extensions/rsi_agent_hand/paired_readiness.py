"""Explain the measured support prerequisite for a refused rigid translation.

Supplemental data only. The native per-foot, speed, IK and corridor checks are
still authoritative. No command, motor mutation, attempted correction or retry.
"""

import math

import numpy as np

SIDES = ("left", "right")


def classify(points, forces, weight, corridor, speed, normal_z, height_gap, torso_z):
    loads = np.asarray(forces, float)
    z = np.asarray(normal_z, float)
    if (
        len(points) != 2
        or loads.shape != (2,)
        or z.shape != (2,)
        or not np.isfinite([weight, corridor, speed, height_gap, torso_z]).all()
        or not np.isfinite(loads).all()
        or not np.isfinite(z).all()
        or weight <= 0
        or speed < 0
        or height_gap < 0
        or np.any(loads < 0)
    ):
        raise ValueError("paired_support_measurement_invalid")
    feet = {}
    for name, pts, load, up in zip(SIDES, points, loads, z, strict=True):
        xyz = np.asarray(pts, float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("invalid_sole_contacts")
        rank = (
            int(np.linalg.matrix_rank(xyz[:, :2] - xyz[0, :2], tol=0.001))
            if len(xyz)
            else 0
        )
        feet[name] = {
            "points": len(xyz),
            "rank_xy": rank,
            "vertical_N": float(load),
            "plane_spanned": bool(len(xyz) >= 3 and rank == 2),
            "sole_up": float(up),
        }
    reasons = []
    if speed > 0.08:
        reasons.append("base_moving")
    if min(loads) < 0.12 * weight:
        reasons.append("low_sole_load")
    if not all(f["plane_spanned"] for f in feet.values()):
        reasons.append("sole_patch_incomplete")
    if min(z) < 0.995 or height_gap > 0.004:
        reasons.append("sole_not_level")
    if min(loads) <= 0 or 4 * min(loads) < sum(loads):
        reasons.append("unequal_support")
    if torso_z < math.cos(math.radians(15)):
        reasons.append("torso_inclined")
    if corridor < 0.1:
        reasons.append("narrow_corridor")
    advice = "review_stance_or_submit_shorter_rigid_step"
    if reasons:
        advice = (
            "review_requested_corridor"
            if "narrow_corridor" in reasons
            else (
                "review_stance_before_replanning"
                if "torso_inclined" in reasons
                else "settle_with_grip_then_remeasure_soles"
            )
        )
    return {
        "scope": "measured_sole_prerequisites",
        "feet": feet,
        "base_speed_m_s": float(speed),
        "contact_span_tol_m": 0.001,
        "height_gap_m": float(height_gap),
        "torso_up": float(torso_z),
        "weight_N": float(weight),
        "requested_corridor_m": float(corridor),
        "concerns": reasons,
        "recovery_action": advice,
        "path_verified": False,
        "automatic_retry": False,
    }


def measurement(session, args):
    from rsi_metatron.precision_step import FEET, stance

    m = session.model
    d = session.data
    r = session.robot
    loads = stance(session)
    floor = m.geom("ground").id
    feet = [m.body("robot_1/" + name).id for name in FEET]
    pts = []
    for body in feet:
        R = d.xmat[body].reshape(3, 3)
        local = [
            R.T @ (c.pos - d.xpos[body])
            for c in d.contact
            if floor in c.geom and body in m.geom_bodyid[c.geom]
        ]
        pts.append(np.asarray(local).reshape(-1, 3))
    root = m.body("robot_1/pelvis").id
    weight = m.body_subtreemass[root] * abs(m.opt.gravity[2])
    return classify(
        pts,
        [loads[k] for k in SIDES],
        weight,
        float(args.get("max_path_deviation_m", 0.1)),
        np.linalg.norm(d.qvel[r.root_v : r.root_v + 3]),
        d.xmat[feet, 8],
        abs(d.xpos[feet[0], 2] - d.xpos[feet[1], 2]),
        d.xmat[m.body("robot_1/torso_link").id, 8],
    )


def explain(report, session, args):
    if (
        not report
        or report.get("clear")
        or report.get("reason") != "paired_support_path_unavailable"
    ):
        return report
    m = measurement(session, args)
    return {**report, "support": m, "recovery_action": m["recovery_action"]}
