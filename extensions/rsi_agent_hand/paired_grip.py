"""Two-arm correction at a robot-fixed point between palm and digits.

The arm servo may read hand kinematics, never the shape, motion or body index of
the object. The wrist-to-control offsets are frozen at entry, including across
checkpoints. Closing a finger cannot move the reference or reward squeezing.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from .paired_tracking import freeze as wrist_freeze
from .paired_tracking import saturate, trajectory


def offset(wrists, fingers):
    wrists, fingers = np.asarray(wrists, float), np.asarray(fingers, float)
    if wrists.shape != (2, 3) or fingers.shape != (2, 5, 3):
        raise ValueError("two five-digit hands required")
    # Opposed thumb carries half the weight, regardless of finger count.
    grip = 0.5 * (fingers[:, 0] + fingers[:, 1:].mean(1))
    lever = 0.5 * (grip - wrists)
    if not np.isfinite(lever).all() or np.any(np.linalg.norm(lever, axis=1) > 0.14):
        raise ValueError("invalid robot fingertip FK")
    return lever


def freeze(cache, c, displacement, duration):
    state = wrist_freeze(cache, c, displacement, duration)
    ids = np.array(
        [
            [
                c.m.body(f"robot_1/revo2_{side}/{side}_{digit}_tip_link").id
                for digit in ("thumb", "index", "middle", "ring", "pinky")
            ]
            for side in ("left", "right")
        ]
    )
    if np.unique(ids).size != 10 or np.any(ids <= 0):
        raise ValueError("finger map missing or repeated")
    state["lever_m"] = offset(state["start_p"], c.d.xpos[ids])
    return state


def wrench(error, velocity_error, angle, spin):
    mean = error.mean(0)
    differential = error - mean
    common = np.clip(mean * [120.0, 120.0, 1600.0], [-3.0, -3.0, -8.0], [3.0, 3.0, 8.0])
    return (
        saturate(common + 3300.0 * differential + 45.0 * velocity_error, 11.0),
        saturate(20.0 * angle - 0.55 * spin, 1.3),
    )


def effort(c, state):
    import mujoco as mj

    elapsed = max(0.0, float(c.d.time) - state["start_s"])
    dp, dv = trajectory(state["delta"], state["duration_s"], elapsed)
    wrists, slots, lever = state["body"], state["slots"], state["lever_m"]
    turn = c.d.xmat[wrists].reshape(2, 3, 3) @ state["start_r"].transpose(0, 2, 1)
    pivot = c.d.xpos[wrists] + np.einsum("ijk,ik->ij", turn, lever)
    error = state["start_p"] + dp + lever - pivot
    angle = Rotation.from_matrix(turn.transpose(0, 2, 1)).as_rotvec()
    if not hasattr(c, "_pair_jac"):
        c._pair_jac = np.empty((2, 2, 3, c.m.nv))
    linear, angular = c._pair_jac
    for i in range(2):
        mj.mj_jac(c.m, c.d, linear[i], angular[i], pivot[i], int(wrists[i]))
    f, t = wrench(error, dv - linear @ c.d.qvel, angle, angular @ c.d.qvel)
    tau = np.einsum("sij,si->sj", linear, f) + np.einsum("sij,si->sj", angular, t)
    out = np.zeros_like(c.feed)
    out[slots] = np.clip(np.take_along_axis(tau, c.v[slots], axis=1), -3.0, 3.0)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite paired arm correction")
    return out
