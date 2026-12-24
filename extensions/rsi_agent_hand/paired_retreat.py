"""Retreat both open hands after measured top clearance on a fixed stance.

The same independent 7-DOF fit is used for each arm. Only solve in a scratch
kinematic state, then send the bounded interpolation via the common stance
controller. The live contact, support and swept clearance guards still apply.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def checked_goal(pose, forward):
    t = np.asarray(pose, float).copy()
    axis = np.asarray(forward, float)
    if (
        t.shape != (4, 4)
        or axis.shape != (2,)
        or not np.isfinite(t).all()
        or not np.isfinite(axis).all()
        or not np.isclose(np.linalg.norm(axis), 1.0)
        or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(t[:3, :3]) <= 0
    ):
        raise ValueError("invalid_backrest_retreat_frame")
    t[:3, 3] += np.r_[-0.10 * axis, 0.09]
    return t


def plan(session, kin, side, names, axis):
    import mujoco as mj

    if side not in ("left", "right") or len(names) != 7:
        raise ValueError("unknown_retreat_arm")
    m, d = session.model, session.data
    idx = [m.joint("robot_1/" + side + "_" + n + "_joint").id for n in names]
    palm = m.body("robot_1/revo2_" + side + "/" + side + "_hand_base_link").id
    q = m.jnt_qposadr[idx].copy()
    q0 = d.qpos[q].copy()
    bounds = m.jnt_range[idx].copy()
    if side == "left":
        bounds[1, 0] = max(bounds[1, 0], -0.065)
    else:
        bounds[1, 1] = min(bounds[1, 1], 0.065)
    bounds[3, 1] -= 0.08
    goal = checked_goal(session.hand_tf(side), axis)
    kin.qpos[:] = d.qpos

    def residual(angle):
        kin.qpos[q] = angle
        mj.mj_kinematics(m, kin)
        dp = kin.xpos[palm] - goal[:3, 3]
        dr = Rotation.from_matrix(
            kin.xmat[palm].reshape(3, 3) @ goal[:3, :3].T
        ).as_rotvec()
        return np.r_[dp, 0.032 * dr, 0.022 * (angle - q0)]

    result = least_squares(
        residual, np.clip(q0, *bounds.T), bounds=bounds.T, max_nfev=60
    )
    residual(result.x)
    endpoint = np.eye(4)
    endpoint[:3, 3] = kin.xpos[palm]
    endpoint[:3, :3] = kin.xmat[palm].reshape(3, 3)
    if (
        not np.isfinite(result.x).all()
        or np.linalg.norm(result.fun[:3]) > 0.035
        or np.max(abs(result.x - q0)) > 1.25
        or np.any(q0 < m.jnt_range[idx, 0] - 1.0e-5)
        or np.any(q0 > m.jnt_range[idx, 1] + 1.0e-5)
    ):
        raise RuntimeError("backrest_retreat_unreachable_" + side)
    return q, q0, result.x.copy(), endpoint


def reference(plan, weight):
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("invalid_retreat_phase")
    q, start, goal, _ = plan
    return q, start + (goal - start) * weight
