"""Correct differential wrist slip using the measured robot and a rigid command.

One additive arm effort inside the common whole-body PD, before the motor
limits. No measured object transform, object identity, external wrench, hand
attachment or simulator action is used here. The preload and grip-loss
supervisor are separate. Only called for qualified bilateral translations.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def trajectory(displacement, duration, elapsed):
    """Position from paired_step.offset and its first derivative."""
    if not (np.isfinite(duration) and duration > 0 and np.isfinite(elapsed)):
        raise ValueError("invalid paired step timing")
    t = np.clip(elapsed / (duration * 0.8), 0.0, 1.0)
    return (
        displacement * (t * t * (3.0 - 2.0 * t)),
        displacement * (6.0 * t * (1.0 - t) / (duration * 0.8)),
    )


def freeze(cache, c, displacement, duration):
    servos = [cache.servos[side] for side in ("left", "right")]
    bodies = np.asarray([a.palm for a in servos], int)
    mapping = {v: j for j, v in enumerate(c.v)}
    slots = np.asarray([[mapping[v] for v in a.v] for a in servos], int)
    if slots.shape != (2, 7) or np.unique(slots).size != 14:
        raise ValueError("unexpected paired arm mapping")
    return {
        "body": bodies,
        "slots": slots,
        "start_p": c.d.xpos[bodies].copy(),
        "start_r": c.d.xmat[bodies].reshape(2, 3, 3).copy(),
        "delta": displacement.copy(),
        "duration_s": float(duration),
        "start_s": float(c.d.time),
    }


def saturate(rows, norm):
    return rows * (norm / np.maximum(norm, np.linalg.norm(rows, axis=1, keepdims=True)))


def wrench(error, velocity_error, orient_error, spin):
    # Yield to resistance along the requested translation. Track mutual
    # spacing, height and orientation much more firmly than common XY.
    mean = error.mean(0)
    diff = error - mean
    common = mean * [180.0, 180.0, 1450.0]
    common = np.clip(common, [-3.0, -3.0, -8.0], [3.0, 3.0, 8.0])
    force = common + 2300.0 * diff + 31.0 * velocity_error
    moment = 18.0 * orient_error - 0.32 * spin
    return saturate(force, 11.0), saturate(moment, 1.3)


def effort(c, bind):
    """One bounded transpose-Jacobian correction per physics substep."""
    import mujoco as mj

    bodies, slots = bind["body"], bind["slots"]
    elapsed = max(0.0, float(c.d.time) - bind["start_s"])
    dp, dv = trajectory(bind["delta"], bind["duration_s"], elapsed)
    error = bind["start_p"] + dp - c.d.xpos[bodies]
    observed = c.d.xmat[bodies].reshape(2, 3, 3)
    turn = Rotation.from_matrix(
        bind["start_r"] @ observed.transpose(0, 2, 1)
    ).as_rotvec()
    if not hasattr(c, "_pair_jac"):
        c._pair_jac = np.empty((2, 2, 3, c.m.nv))
    linear, angular = c._pair_jac
    for k in range(2):
        mj.mj_jacBody(c.m, c.d, linear[k], angular[k], int(bodies[k]))
    force, moment = wrench(error, dv - linear @ c.d.qvel, turn, angular @ c.d.qvel)
    weights = np.einsum("sij,si->sj", linear, force) + np.einsum(
        "sij,si->sj", angular, moment
    )
    out = np.zeros_like(c.feed)
    out[slots] = np.clip(np.take_along_axis(weights, c.v[slots], axis=1), -3.0, 3.0)
    if not np.isfinite(out).all():
        raise ValueError("invalid paired wrist correction")
    return out
