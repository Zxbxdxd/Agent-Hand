"""RSI 3.0 · 空手换站时的双手扫掠提示。宿主侧只读计算，无工具调用。"""

from copy import copy

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from rsi_oven2.palm_geometry import _arc_margin, _pivot_margin

__all__ = ["stance_sweep_hint"]


def stance_sweep_hint(workspace, p, q, ref, *, fk_delta_m=None):
    """在原 check_stance(p, q, ref) 旁独立调用，返回左右手风险，不签发许可。

    q 是同一时刻 p.body() 的快照，ref 是已解析的空手步态。使用现有单帧缓存。
    可选 fk_delta_m 为按手侧给出的已标定腕位偏差，世界系米，形状 (N+1, 3)，
    首行为零。只用已完成的同类步态估计，须与当前步态相位对齐。缺省只看原参考。
    补偿路径只增加证据，不能删除原路径的冲突。仅覆盖参考期的手掌和手指。
    hits 是预测冲突，gap 为观测缺口。两者独立。no_observed_hit 不代表无碰撞。
    """
    out = dict(status="unverified", reason=None, frame_id=None, hands={},
               motion_authorized=False)
    try:
        frame, view = p.frame, p.latest
        if not isinstance(frame, str) or not frame or not isinstance(view, dict):
            return dict(out, reason="missing_frame")
        out["frame_id"] = frame
        if (workspace.frame != frame or view.get("frame_id") != frame
                or view.get("stale") is not False or view.get("status") != "captured"
                or view.get("source") != "sam3_wapr_rgbd" or view.get("calibration") != "current"):
            return dict(out, reason="frame_not_current")
        if (ref.mode != "walk" or not isinstance(ref.held, (tuple, list))
                or ref.held or not ref.transfers):
            return dict(out, reason="empty_walk_only")
        if workspace.tree is None or not workspace.tree.n:
            return dict(out, reason="missing_depth")

        sides = ("left", "right")
        n = len(ref.markers)
        x, r = np.asarray(ref.markers, float), np.asarray(ref.rotations, float)
        q = np.asarray(q, float)
        model = workspace.ik.m
        if (p.m is not model or n < 2 or x.shape != (n, 5, 3) or r.shape != (n, 5, 3, 3)
                or q.shape != (model.nq,) or not all(np.isfinite(a).all() for a in (q, x, r))
                or not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-5)
                or np.any(np.linalg.det(r) <= 0)
                or not np.isclose(np.linalg.norm(q[3:7]), 1., atol=1e-5)):
            return dict(out, reason="invalid_pose_or_reference")
        shifts = {} if fk_delta_m is None else fk_delta_m
        if not isinstance(shifts, dict) or set(shifts) - set(sides):
            return dict(out, reason="invalid_fk_delta")
        shifts = {s: np.asarray(v, float) for s, v in shifts.items()}
        if any(a.shape != (n, 3) or not np.isfinite(a).all() or np.any(a[0]) for a in shifts.values()):
            return dict(out, reason="invalid_fk_delta")

        # 只在局部对象上做正运动学和碰撞凸包缓存。不会更新原 IK 工作区。
        ws = copy(workspace)
        ws.hulls = dict(workspace.hulls)
        data = mj.MjData(model)
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        initial = ws.sample(data)
        if not np.isfinite(initial).all():
            return dict(out, reason="invalid_fk")
        objects = {k: v for k, v in p.registrations.items()
                   if v.get("pose_source") == "current" and v.get("frame_id") == frame
                   and v.get("observation_id") == frame and v.get("object_id") == k
                   and v.get("frame_time_s") == view.get("frame_time_s")
                   and v.get("calibration") == "current" and k not in view.get("invalidated", {})}
        if len(objects) != len(p.registrations):
            out["reason"] = "registration_not_current"

        for slot, side in enumerate(sides, 3):
            start = initial[ws.groups[side, "hand"]]
            offsets = start - x[0, slot]
            turn = r[:, slot] @ r[0, slot].T
            step = Rotation.from_matrix(turn[:-1].swapaxes(-1, -2) @ turn[1:]).as_rotvec()
            pivot = _pivot_margin(offsets, step)
            base = np.einsum("tij,nbj->tnbi", turn, offsets) + x[:, slot, None, None, :]
            paths = {"reference": base}
            if side in shifts:
                paths["fk_adjusted"] = base + shifts[side][:, None, None, :]
            checks = {}
            for key, boxes in paths.items():
                report = dict(hits=[], depth_points=int(ws.tree.n))
                ws.check(report, 1, side, "hand", boxes, objects, pivot_margin=pivot, rigid_sweep=True)
                pad = np.maximum(_arc_margin(boxes), pivot)
                gap = (dict(reason="missing_visibility") if ws.visibility is None
                       else ws.visibility.gap(boxes, pad, measured=start))
                checks[key] = dict(hits=report["hits"], gap=gap)
            hand_status = "no_observed_hit"
            if out["reason"] or any(c["gap"] is not None for c in checks.values()):
                hand_status = "unverified"
            if any(c["hits"] for c in checks.values()):
                hand_status = "predicted_conflict"
            out["hands"][side] = dict(status=hand_status, **checks)

        if p.frame != frame or workspace.frame != frame or p.latest is not view or view.get("stale") is not False:
            return dict(out, hands={}, reason="frame_changed")
        hands = list(out["hands"].values())
        if any(hand["status"] == "predicted_conflict" for hand in hands):
            out["status"] = "predicted_conflict"
        if any(v["gap"] is not None for hand in hands for k, v in hand.items() if k != "status"):
            out["reason"] = out["reason"] or "coverage_incomplete"
        if not out["reason"] and out["status"] == "unverified":
            out["status"] = "no_observed_hit"
        return out
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        return dict(out, status="unverified", hands={}, reason="invalid_input_or_geometry")
