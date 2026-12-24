"""Check the two implied wrist tracks and shoulder sweep before committing a rigid step."""

import copy

import numpy as np

from .paired_step import applicable, offset


def examine(m, scratch, plan):
    """Sample each command reference; no integration. No scene-object pose query."""
    import mujoco as mj

    p = plan["paired_servo"]
    tors = m.body("robot_1/torso_link").id
    shoulders = {
        m.body(f"robot_1/{s}_shoulder_{axis}_link").id
        for s in ("left", "right")
        for axis in ("pitch", "roll", "yaw")
    }
    wrists = p["body"]
    rows = plan["rows"]
    w = np.zeros((len(rows), 2))
    a = np.zeros_like(w)
    overlap = 0.0
    hit = None
    for i, q in enumerate(rows):
        scratch.qpos[:] = q
        mj.mj_fwdPosition(m, scratch)
        dp = offset(p["delta"], i / (len(rows) - 1))
        w[i] = np.linalg.norm(scratch.xpos[wrists] - p["start_p"] - dp, axis=1)
        rot = scratch.xmat[wrists].reshape(2, 3, 3)
        a[i] = np.arccos(
            np.clip((np.einsum("ijk,ijk->i", rot, p["start_r"]) - 1.0) * 0.5, -1.0, 1.0)
        )
        for pair in scratch.contact:
            if pair.dist >= 0.0 or pair.efc_address < 0:
                continue
            x, y = m.geom_bodyid[pair.geom]
            if (x == tors and y in shoulders) or (y == tors and x in shoulders):
                if hit is None:
                    hit = i
                overlap = max(overlap, -float(pair.dist))
    if not np.isfinite(w).all() or not np.isfinite(a).all():
        raise ValueError("nonfinite_paired_preview")
    peak = np.maximum(w / 0.020, a / 0.10)
    t, side = np.unravel_index(peak.argmax(), peak.shape)
    reason = (
        "paired_shoulder_collision"
        if hit is not None
        else "paired_wrist_unreachable"
        if peak[t, side] > 1.0
        else None
    )
    return {
        "scope": "paired_wrist_and_shoulder_fk",
        "samples": len(rows),
        "clear": reason is None,
        "reason": reason,
        "peak_wrist_error_m": w.max(0).tolist(),
        "peak_wrist_error_rad": a.max(0).tolist(),
        "worst_side": ("left", "right")[side],
        "worst_time_s": float(t) * 0.02,
        "first_shoulder_contact_s": None if hit is None else float(hit) * 0.02,
        "shoulder_overlap_m": overlap,
        "balance": plan["paired_balance"],
        "contact_and_stability_verified": False,
    }


class _Overlay:
    """Delegate reads. All temporary controller state belongs to this object."""

    def __init__(self, source):
        self._source = source

    def __getattr__(self, name):
        return getattr(self._source, name)


def preview(session, args):
    from rsi_metatron import precision_step as ps
    from rsi_metatron.dual_carry import measured

    r = session.robot
    xy = np.asarray(args["target_xy_m"])
    yaw = args["target_yaw_rad"]
    duration = args.get("duration_s", 0.0)
    anchor = {"side": "both", "native_five": True, "backrest": {}}
    if not (
        ps.enabled(session)
        and args.get("end_behavior") == "stop"
        and 1.8 <= duration <= 3.2
        and args.get("point_frames")
        and applicable(
            anchor, r.yaw, yaw, xy - r.position[:2], opposed=measured(session)
        )
        and ps.matches_stance(r, args["point_frames"], xy, yaw)
    ):
        return None
    shadow = _Overlay(session)
    clone = shadow.robot = _Overlay(r)
    shadow.data = copy.copy(session.data)
    clone.world = shadow
    clone.carry_anchor = anchor
    clone.carry_active = True
    clone.precision_step = None
    result = ps.prepare(shadow, args, xy, yaw, duration)
    if not result or not result.get("paired_translation"):
        return {
            "scope": "paired_wrist_and_shoulder_fk",
            "samples": 0,
            "clear": False,
            "reason": "paired_support_path_unavailable",
            "contact_and_stability_verified": False,
        }
    return examine(session.model, shadow.data, clone.precision_step)
