"""Reach-aware balance references for supported, straight bimanual translations.

Only the measured robot, the planned support path and the requested displacement
enter this reference. Both wrist poses and feet keep their original targets.
The constants are development gains for the G1 / Revo2 simulation.
"""

import numpy as np

from .paired_step import offset

REVISION = "paired_balance/1"


def gains(lateral, descent):
    """Mirror-symmetric interpolation from centered to asymmetric grasps."""
    if not np.isfinite([lateral, descent]).all() or not 0 < descent <= 0.1:
        raise ValueError("invalid paired stance")
    u = float(np.clip((abs(lateral) - 0.025) / 0.055, 0.0, 1.0))
    blend = u * u * (3.0 - 2.0 * u)
    centered = (1.15, 0.09, 0.82, 0.31, 0.055)
    off_center = (2.45, 0.045, 0.08, 0.05, descent)
    # Preserve the exact endpoints, including the measured support descent.
    out = tuple(
        (1.0 - blend) * x + blend * y for x, y in zip(centered, off_center, strict=True)
    )
    return np.sign(lateral) * blend, out


def schedule(time, path, origin, delta, heading, posture, palms_y, descent, gate):
    """All distances in metres, all angles in radians. Return new arrays."""
    t = np.asarray(time, float)
    path = np.asarray(path, float)
    origin = np.asarray(origin, float)
    delta = np.asarray(delta, float)
    pose = np.asarray(posture, float)
    gate = np.asarray(gate, float)
    if (
        t.ndim != 1
        or len(t) < 3
        or t[0] != 0
        or t[-1] != 1
        or np.any(np.diff(t) <= 0.0)
        or path.shape != (len(t), 2)
        or origin.shape != (2,)
        or delta.shape != (3,)
        or pose.shape != (3,)
        or gate.shape != t.shape
        or not np.isfinite(heading)
        or not all(np.isfinite(x).all() for x in (t, path, delta, origin, pose, gate))
        or abs(delta[2]) > 1.0e-7
        or np.any((gate < -1.0e-10) | (gate > 1.0 + 1.0e-10))
    ):
        raise ValueError("invalid paired support path")
    skew, (gain, pitch, fore, side, drop) = gains(palms_y, descent)
    forward = np.array([np.cos(heading), np.sin(heading)])
    transverse = np.array([-np.sin(heading), np.cos(heading)])
    lag = np.array([offset(delta, u)[:2] for u in t]) - path + origin
    lateral = lag @ transverse
    # Keep the requested wrist timing. Move the COM only inside the common
    # planner, then re-solve both feet and arms before checking the corridor.
    aligned = path + (fore * (lag @ forward))[:, None] * forward
    aligned += (side * lateral)[:, None] * transverse
    turn = (lateral * (1.0 - side)) * gain
    # Avoid driving the inner shoulder across the chest on an off-center grasp.
    turn -= abs(skew) * np.where(turn * skew < 0.0, turn, 0.0)
    turn += 0.10 * skew * gate
    waist = np.column_stack(
        (pose[0] + np.clip(turn, -0.39, 0.39), pose[1] + pitch * gate)
    )
    incline = float(np.clip(-0.26 * pose[2], -0.04, 0.04))
    return aligned, waist, drop, incline


def plan(m, d, root, cache, initial, t, path, delta, heading, descent, gate):
    torso = m.body("robot_1/torso_link").id
    palms = np.array([cache.servos[side].palm for side in ("left", "right")])
    lateral = float(
        (d.xpos[palms].mean(0) - d.xpos[torso]) @ d.xmat[torso].reshape(3, 3)[:, 1]
    )
    joints = [m.joint("robot_1/waist_" + n + "_joint").id for n in ("yaw", "pitch")]
    slots = m.jnt_qposadr[joints]
    pose = np.r_[d.qpos[slots], initial.as_euler("ZYX")[1]]
    aligned, waist, drop, incline = schedule(
        t, path, d.subtree_com[root, :2], delta, heading, pose, lateral, descent, gate
    )
    if (waist < m.jnt_range[joints, 0]).any() or (waist > m.jnt_range[joints, 1]).any():
        return None
    info = {
        "version": REVISION,
        "midpoint_torso_y_m": lateral,
        "pelvis_pitch_change_rad": incline,
        "descent_m": float(drop),
        "waist_shift_rad_max": np.abs(waist - pose[:2]).max(0).tolist(),
        "com_correction_m_max": float(np.linalg.norm(aligned - path, axis=1).max()),
    }
    return aligned, slots, waist, drop, incline, info


def advance(hand, base, active):
    """Simulation-only position reserve from initial opposed contact.

    This is a fixed substep-limited reserve after the original simulated
    preload acquisition. No per-tick pressure target is claimed. A separate
    live tactile monitor can interrupt carrying. Do not infer force from it.
    """
    q = np.asarray(hand.state["target"], float).copy()
    base = np.asarray(base, float)
    active = np.asarray(active)
    m = hand.profile
    expected = [
        m.side + "_" + digit + "_proximal_joint"
        for digit in ("thumb", "index", "middle", "ring", "pinky")
    ]
    if (
        q.shape != (6,)
        or base.shape != (6,)
        or active.shape != (5,)
        or active.dtype.kind != "b"
        or list(m.active[1:]) != expected
        or not np.isfinite(q).all()
        or not np.isfinite(base).all()
        or abs(q[0] - base[0]) > 1.0e-7
        or np.max(abs(q[1:] - base[1:])) > 0.085 + 1.0e-8
        or (base < m.lower - 1.0e-8).any()
        or (base > m.upper + 1.0e-8).any()
    ):
        raise ValueError("invalid paired preload origin")
    target = np.clip(base[1:] + np.where(active, 0.085, 0.0), m.lower[1:], m.upper[1:])
    q[1:] += np.clip(target - q[1:], -0.009, 0.009)
    return q
