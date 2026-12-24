"""Arm command bounds inside IK and clearance sampling before departure.

Only for two empty hands, after the controller has verified both hands clear
of the top. The checks under contact dynamics remain required on every tick.
"""

from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .paired_retreat import checked_goal


def travel_bounds(bounds, start):
    limits, q0 = np.asarray(bounds, float), np.asarray(start, float)
    if (
        limits.shape != (7, 2)
        or q0.shape != (7,)
        or not np.isfinite(limits).all()
        or not np.isfinite(q0).all()
    ):
        raise ValueError("invalid_retreat_origin")
    lower = np.maximum(limits[:, 0], q0 - 1.20)
    upper = np.minimum(limits[:, 1], q0 + 1.20)
    if (upper - lower < 1.0e-5).any():
        raise ValueError("empty_retreat_workspace")
    return np.stack((lower, upper), axis=1)


def preview(session, kin, q, q0, q1, side, height):
    import mujoco as mj
    from rsi_metatron.over_edge import measured_clearance

    probe = SimpleNamespace(model=session.model, data=kin, runtime=session.runtime)
    minimum = np.inf
    for weight in np.linspace(0.0, 1.0, 17):
        kin.qpos[q] = q0 + (q1 - q0) * weight
        mj.mj_fwdPosition(session.model, kin)
        clearance = measured_clearance(probe, side, height)["gap_m"]
        if not np.isfinite(clearance):
            raise ValueError("invalid_retreat_sweep")
        minimum = min(minimum, clearance)
        if minimum < 0.006:
            break
    return float(minimum)


def path(session, kin, side, names, axis, height):
    import mujoco as mj

    if side not in ("left", "right") or len(names) != 7 or not np.isfinite(height):
        raise ValueError("unknown_retreat_arm")
    m, d = session.model, session.data
    ids = [m.joint("robot_1/" + side + "_" + n + "_joint").id for n in names]
    palm = m.body("robot_1/revo2_" + side + "/" + side + "_hand_base_link").id
    q = m.jnt_qposadr[ids].copy()
    q0 = d.qpos[q].copy()
    limits = m.jnt_range[ids].copy()
    if np.any(q0 < limits[:, 0] - 1.0e-5) or np.any(q0 > limits[:, 1] + 1.0e-5):
        raise ValueError("invalid_arm_measurement")
    if side == "left":
        limits[1, 0] = max(limits[1, 0], -0.065)
    else:
        limits[1, 1] = min(limits[1, 1], 0.065)
    limits[3, 1] -= 0.08
    bounds = travel_bounds(limits, q0)
    start = session.hand_tf(side)
    goal = checked_goal(start, axis)
    kin.qpos[:] = d.qpos

    def residual(angle):
        kin.qpos[q] = angle
        mj.mj_kinematics(m, kin)
        dp = kin.xpos[palm] - goal[:3, 3]
        dr = Rotation.from_matrix(
            kin.xmat[palm].reshape(3, 3) @ goal[:3, :3].T
        ).as_rotvec()
        return np.r_[dp, 0.032 * dr, 0.022 * (angle - q0)]

    for rise in (0.09, 0.115, 0.14, 0.075):
        goal[2, 3] = start[2, 3] + rise
        result = least_squares(
            residual, np.clip(q0, *bounds.T), bounds=bounds.T, max_nfev=60
        )
        err = float(np.linalg.norm(residual(result.x)[:3]))
        endpoint = np.eye(4)
        endpoint[:3, 3] = kin.xpos[palm]
        endpoint[:3, :3] = kin.xmat[palm].reshape(3, 3)
        travel = float((start[:2, 3] - endpoint[:2, 3]) @ axis)
        if (
            not np.isfinite(result.x).all()
            or err > 0.035
            or travel < 0.065
            or np.max(abs(result.x - q0)) > 1.25
        ):
            continue
        gap = preview(session, kin, q, q0, result.x, side, height)
        if gap >= 0.006:
            return (q, q0, result.x.copy(), endpoint), {
                "rise_m": rise,
                "travel_m": travel,
                "residual_m": err,
                "minimum_predicted_clearance_m": gap,
                "samples": 17,
                "max_joint_travel_rad": float(np.max(abs(result.x - q0))),
            }
    raise RuntimeError("backrest_retreat_unreachable_" + side)
