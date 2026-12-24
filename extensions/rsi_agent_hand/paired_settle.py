"""Hand the *measured* arm posture back to the planted hold after verified release.

The dual controller temporarily owns both arms. Its initial fixed-stance path
describes the pre-release pose. Reusing those arm columns after removing the
temporary command would pull the open hands back towards the rail.
"""

import numpy as np

ARMS = tuple(
    f"robot_1/{side}_{part}_joint"
    for side in ("left", "right")
    for part in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
)


def hold_after_release(session):
    """Only the measured paired stance created by dual_release is eligible.

    Called after checking both withdrawals, both resources and the final
    absence of contact. Leave the foot, base and waist references unchanged.
    Do not mutate a cached plan in place. FixedStancePath re-binds on identity.
    """
    r, m, d = session.robot, session.model, session.data
    state = getattr(r, "shared_wrist", None) or {}
    path = state.get("kinematic_path") or {}
    diag = path.get("diagnostics") or {}
    if (
        state.get("action") != "grounded_grasp"
        or state.get("side") != "right"
        or state.get("path_stage") != "waypoint_0"
        or diag.get("source") != "measured_paired_stance"
        or path.get("phase") != ["hold", "hold"]
        or path.get("waypoint_indices") != [1]
        or getattr(r, "paired_command", None) is not None
        or getattr(r, "carry_active", False)
        or getattr(r, "support_stage", None) != "constrained"
        or any(getattr(session, "tactile", {}).get(side) for side in ("left", "right"))
    ):
        raise ValueError("paired_hold_not_detached")
    names = path.get("names", [])
    if len(names) != 29 or len(set(names)) != 29 or not set(ARMS).issubset(names):
        raise ValueError("paired_hold_order")
    q = np.asarray(path.get("q"), float)
    if q.shape != (2, 36) or not np.isfinite(q).all() or not np.array_equal(q[0], q[1]):
        raise ValueError("paired_hold_not_stationary")
    arm = [int(m.joint(name).id) for name in ARMS]
    # Robot joint order varies by asset. Never assume a contiguous qpos span.
    values = np.asarray(d.qpos[m.jnt_qposadr[arm]], float)
    wrist = np.asarray(session.hand_tf("right"), float)
    if (
        wrist.shape != (4, 4)
        or not np.isfinite(wrist).all()
        or not np.array_equal(wrist[3], [0.0, 0.0, 0.0, 1.0])
        or not np.isfinite(values).all()
        or not np.isfinite(d.time)
        or (values < m.jnt_range[arm, 0] - 1.0e-5).any()
        or (values > m.jnt_range[arm, 1] + 1.0e-5).any()
    ):
        raise ValueError("invalid_measured_paired_hold")
    updated = q[0].copy()
    updated[[7 + names.index(name) for name in ARMS]] = values
    meta = {"source": "measured_after_pair_withdrawal", "time_s": float(d.time)}
    new_path = {
        **path,
        "q": [updated.tolist(), updated.tolist()],
        "diagnostics": {**diag, "arm_handoff": dict(meta)},
    }
    state.update(kinematic_path=new_path, last_goal=wrist.tolist(), epoch=float(d.time))
    return meta
