"""Sample the extra opening path using arm FK and registered obstacle meshes.

These checks are geometric only. They cannot establish slip, clearance of
unseen surfaces, interpolation error or actual contact after release.
"""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .registered_sweep import nearby, neighbors, vertices


def _pose(data, body):
    a = np.eye(4)
    a[:3, 3] = data.xpos[body]
    a[:3, :3] = data.xmat[body].reshape(3, 3)
    return a


def _row(a, b, u):
    row = (1.0 - u) * a + u * b
    qa, qb = (Rotation.from_quat(np.roll(x[3:7], -1)) for x in (a, b))
    row[3:7] = np.roll(
        (Rotation.from_rotvec(u * (qb * qa.inv()).as_rotvec()) * qa).as_quat(), 1
    )
    return row


def _loss(reason, tick=0, **extra):
    return {"clear": False, "measured": False, "reason": reason, "tick": tick, **extra}


def _solve(planner, q, index, goal, handle):
    """Refine one predicted arm state only, keeping the other body coordinates."""
    jid = planner.v[index]
    arm = planner.q[index]
    j = np.zeros((6, planner.model.nv))
    start = q[arm].copy()
    for i in range(6):
        planner.state(q)
        hand = _pose(planner.data, handle)
        dx = goal[:3, 3] - hand[:3, 3]
        dr = Rotation.from_matrix(goal[:3, :3] @ hand[:3, :3].T).as_rotvec()
        if np.linalg.norm(dx) < 0.001 and np.linalg.norm(dr) < 0.012:
            break
        if i == 5:
            return False
        mj.mj_jacBody(planner.model, planner.data, j[:3], j[3:], handle)
        j[3:] *= 0.14
        a = j[:, jid]
        correction = a.T @ np.linalg.solve(
            a @ a.T + np.eye(6) * 0.012**2, np.r_[dx, 0.14 * dr]
        )
        q[arm] += np.clip(correction, -0.05, 0.05)
        if not np.isfinite(q[arm]).all() or np.max(abs(q[arm] - start)) > 0.15:
            return False
    limits = planner.bounds[index]
    return bool(
        np.all((q[arm] >= limits[:, 0] + 0.001) & (q[arm] <= limits[:, 1] - 0.001))
    )


def _goals(planner, path, end):
    """Reproduce open and start of withdraw on the declared reference clock."""
    from rsi_metatron.placement_control import path_timeline

    lo, unload, finish = (
        int(path[x]) for x in ("lower_index", "palm_unload_index", "withdraw_index")
    )
    side = planner.side
    ids = {
        s: planner.model.body(f"robot_1/revo2_{s}/{s}_hand_base_link").id
        for s in ("left", "right")
    }
    ids["torso"] = planner.model.body("robot_1/torso_link").id
    q = planner.q0.copy()
    rows = np.asarray(path["q"][lo : finish + 1])
    frames = []
    for row in rows:
        q[planner.columns] = row
        planner.state(q)
        frames.append({k: _pose(planner.data, body) for k, body in ids.items()})
    times = path_timeline(rows, frames)
    stop = times[unload - lo]
    if stop <= 0 or stop > 0.800001 or times[-1] - stop < 0.319999:
        return
    final = np.asarray(path["diagnostics"]["planned_departure"]["endpoint"])
    for tick in range(1, 57):
        if tick <= 40:
            t = min(tick / 50.0, stop)
            frac = t / stop
            a, b = 0, unload - lo
            src = dst = end
        else:
            t = stop + (tick - 40) / 50.0
            frac = min(1.0, (t - stop) / (times[-1] - stop))
            a, b = unload - lo, len(rows) - 1
            src, dst = end, final
        j = min(len(rows) - 1, int(np.searchsorted(times, t, side="right")))
        f = np.clip((t - times[j - 1]) / (times[j] - times[j - 1]), 0, 1)
        q[planner.columns] = _row(rows[j - 1], rows[j], f)
        planner.state(q)
        target = _pose(planner.data, ids[side])
        correction = src[:3, 3] - frames[a][side][:3, 3]
        endpoint = dst[:3, 3] - frames[b][side][:3, 3]
        target[:3, 3] += (1.0 - frac) * correction + frac * endpoint
        ra = Rotation.from_matrix(src[:3, :3] @ frames[a][side][:3, :3].T)
        rb = Rotation.from_matrix(dst[:3, :3] @ frames[b][side][:3, :3].T)
        adjust = Rotation.from_rotvec(frac * (rb * ra.inv()).as_rotvec()) * ra
        target[:3, :3] = adjust.as_matrix() @ target[:3, :3]
        yield tick, q.copy(), target


def inspect(session, planner, path, route, end, world, surface):
    from rsi_metatron.coordinated_action import _opening_targets

    geometry, unknown = neighbors(session)
    robot = vertices(planner.model)
    desk = getattr(planner, "observed_desk", None)
    if not geometry or unknown or robot is None or desk is None:
        return _loss("palm_geometry_unavailable")
    side = planner.side
    hand = session.hands[side]
    p = hand.profile
    closed = np.array(hand.state["target"], float)
    command = closed.copy()
    names, ids, cloud = robot
    index = np.array(
        [
            i
            for i, key in enumerate(planner.names)
            if key.startswith(f"robot_1/{side}_")
            and any(part in key for part in ("shoulder", "elbow", "wrist"))
        ],
        int,
    )
    if len(index) != 7 or not np.isfinite(closed).all():
        return _loss("invalid_profile")
    active = np.array([k.startswith(f"robot_1/revo2_{side}/") for k in names])
    if not active.any():
        return _loss("invalid_hand")
    other = np.array([k.startswith("robot_1/revo2_") for k in names]) & ~active
    pts_idx = np.array([k.startswith(f"robot_1/{side}_") for k in names]) | active
    best_environment = 0.03
    best_table = 1.0
    last = 0
    nearest = None
    d = planner.data
    payload_worst = 0.03
    previous = None
    min_other = 1.0
    for tick, q, target in _goals(planner, path, end):
        target[:2, 3] += route.delta(tick)
        ref = p.vector(_opening_targets(p.active, closed, min(tick, 40), wrap=True))
        command += np.clip(ref - command, -p.speed / 50.0, p.speed / 50.0)
        q[hand.qadr] = p.expand(command)
        if not _solve(planner, q, index, target, planner.tracked[2]):
            return _loss("palm_exit_arm_reach", tick)
        if previous is not None and np.max(abs(q[planner.q[index]] - previous)) > 0.045:
            return _loss("palm_exit_joint_step", tick)
        previous = q[planner.q[index]].copy()
        points = d.geom_xpos[ids] + np.einsum(
            "nij,nj->ni", d.geom_xmat[ids].reshape(-1, 3, 3), cloud
        )
        gap, _, _ = desk.test(points[pts_idx])
        best_table = min(best_table, float(gap))
        if best_table < 0.002:
            return _loss("palm_exit_worktop", tick, gap_m=best_table)
        if other.any():
            # Separating-axis lower bound. May reject close disjoint hands.
            hi = np.minimum(points[other].max(0), points[pts_idx].max(0))
            lo = np.maximum(points[other].min(0), points[pts_idx].min(0))
            min_other = min(min_other, float(np.linalg.norm(np.maximum(lo - hi, 0.0))))
            if min_other < 0.008:
                return _loss("palm_exit_other_hand", tick, gap_m=min_other)
        for obstacle, tag, model, T in geometry:
            hit = nearby(model, T, points, 0.03)
            if hit is None:
                continue
            if hit[0] < best_environment:
                best_environment = hit[0]
                nearest = {
                    "tick": tick,
                    "link": names[hit[1]],
                    "object_id": obstacle,
                    "observation_id": tag,
                }
            if best_environment < 0.010:
                return _loss(
                    "palm_exit_neighbor", tick, gap_m=best_environment, nearest=nearest
                )
        if tick >= 40:
            hit = nearby(surface, world, points[active], 0.03)
            if hit is not None:
                payload_worst = min(payload_worst, hit[0])
            if payload_worst < -0.0007:
                return _loss(
                    "palm_exit_payload_interference", tick, gap_m=payload_worst
                )
        last = tick
    if last != 56:
        return _loss("unsupported_unload_timing")
    return {
        "clear": True,
        "measured": False,
        "samples": last,
        "registered_min_m_capped_at_30mm": best_environment,
        "open_payload_min_m_capped_at_30mm": payload_worst,
        "desk_min_m": best_table,
        "opposite_hand_aabb_gap_m": min_other if other.any() else None,
        "nearest": nearest,
        "coverage": "sampled, conditional on registered geometry",
    }
