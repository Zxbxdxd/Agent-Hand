"""Measured one-shot surface fitting. No simulator or geometry from runtime.json."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from rsi_sim2real.io import read, sha
from rsi_sim2real.recovery import relocalize
from rsi_sim2real.worktop import edge

PROMPTS = {
    "bottle": ["plastic cola bottle", "bottle", "red and white plastic bottle", "red labeled bottle"],
    "cap": ["black screw cap on bottle", "bottle cap", "black plastic cap", "black lid"],
}


def cloud(z, cam, mask, limit=18000):
    v, u = np.nonzero(mask & (z > 0.08) & (z < 3.8) & np.isfinite(z))
    step = max(1, len(v) // limit)
    v, u = v[::step], u[::step]
    K = np.asarray(cam["K"])
    T = np.asarray(cam["world_T_camera"])
    p = np.column_stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(v))]) * z[v, u, None]
    return p @ T[:3, :3].T + T[:3, 3]


def housings(z, cam, shells, readout, previous):
    """A spatial alignment of FK housing samples with depth from this image."""
    pts = cloud(z, cam, np.ones(z.shape, bool), 130000)
    if not len(pts):
        return previous, "prior" if previous is not None else "unobserved", 0
    kd = cKDTree(pts)
    observed = []
    anchors = []
    for vertices in shells:
        dist, index = kd.query(vertices, distance_upper_bound=0.009)
        good = dist < 0.008
        if np.sum(good) < 24:
            continue
        observed.extend(pts[index[good]])
        anchors.extend(vertices[good])
    n = len(observed)
    if n < 60:
        return previous, "prior" if previous is not None else "unobserved", n
    # The measurement profile applies one common calibration bias to every
    # visual object, including the observed hand housing.
    reg = relocalize({}, [(readout(np.median(observed, axis=0)), np.median(anchors, axis=0))])
    return np.asarray(reg["bias"]), reg["source"], n


def axis_frame(axis, prior):
    axis = axis / np.linalg.norm(axis)
    x = prior[:, 0] - axis * (axis @ prior[:, 0])
    if np.linalg.norm(x) < 0.01:
        x = np.cross(prior[:, 1], axis)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(axis, x), axis])


def fit(points, prior, shape, table=None):
    """Fit a piecewise axisymmetric CAD in the registered depth frame."""
    if len(points) < 20:
        raise ValueError("insufficient_depth")
    seg = np.asarray(shape["segments"])
    radius = float(seg[:, 0].max())
    height = float(np.ptp(seg[:, 1:]))
    low = float(seg[:, 1].min())
    high = float(seg[:, 2].max())
    axis = prior[:3, 2].copy()
    if axis[2] < 0:
        axis *= -1
    z0 = prior[:3, 3].copy()
    # A small RGB mask can include registered background depth through
    # discontinuities. Gate by the measured WAPR prior and CAD dimensions.
    rel = points - z0
    along = rel @ axis
    envelope = (
        (along > low - 0.018)
        & (along < high + 0.018)
        & (np.linalg.norm(rel - along[:, None] * axis, axis=1) < radius + 0.016)
    )
    points = points[envelope]
    if len(points) < 20:
        raise ValueError("no_depth_in_registered_extent")
    if abs(axis[2]) > 0.60 and table is not None and height > radius * 2:
        # A table surface is admissible only when actually visible at the
        # bottom of the mask. Never force a lifted object onto the plane.
        if abs(np.percentile(points[:, 2], 2) - table) < 0.026:
            z0[2] = table
            axis = np.array([0.0, 0.0, 1.0])
        else:
            table = None
    else:
        table = None
    if np.linalg.norm(np.median(points, axis=0) - z0) > max(height * 1.6, radius * 3.0):
        raise ValueError("untrusted_registration")
    pts = points[:: max(1, len(points) // 2300)]

    def unpack(x):
        a = x[3:] / max(np.linalg.norm(x[3:]), 1.0e-9)
        return x[:3], a

    def residual(x):
        c, a = unpack(x)
        d = pts - c
        t = d @ a
        radial = np.linalg.norm(d - t[:, None] * a, axis=1)
        closest = np.full(len(t), np.inf)
        for rad, z1, z2 in seg:
            dr = abs(radial - rad)
            dz = np.maximum(np.maximum(z1 - t, t - z2), 0.0)
            closest = np.minimum(closest, np.hypot(dr, dz))
        for rad, end in [(seg[-1, 0], high), (seg[0, 0], low)]:
            closest = np.minimum(closest, np.hypot(np.maximum(0.0, radial - rad), t - end))
        return np.r_[
            closest,
            (c - z0) * 0.5,
            (a - axis) * 0.017,
            np.linalg.norm(x[3:]) - 1.0,
            0.0 if table is None else 12.0 * (c[2] - table),
        ]

    x = least_squares(residual, np.r_[z0, axis], max_nfev=38, loss="soft_l1", f_scale=0.0018)
    pos, axis = unpack(x.x)
    if table is not None:
        # Robustly centre the visible cylindrical band about the measured
        # support normal; the bottom is estimated from the same exposure.
        height_local = pts[:, 2] - table
        waist = seg[np.argmax((seg[:, 2] - seg[:, 1]) * seg[:, 0])]
        keep = (height_local >= waist[1] + 0.004) & (height_local <= waist[2] - 0.004)
        if keep.sum() >= 32:
            core = pts[keep, :2]
            c = least_squares(
                lambda a: np.linalg.norm(core - a, axis=1) - waist[0],
                pos[:2],
                loss="soft_l1",
                f_scale=0.001,
            ).x
            if np.linalg.norm(c - pos[:2]) < 0.012:
                pos = np.r_[c, table]
                axis = np.array([0.0, 0.0, 1.0])
    if len(seg) == 1:
        # A visible circular end is useful even when axial yaw is ambiguous.
        levels = (pts - pos) @ axis
        band = pts[np.abs(levels - high) < 0.0025]
        if len(band) > 40:
            mid = np.median(band, axis=0)
            _, _, basis = np.linalg.svd(band - mid, full_matrices=False)
            normal = basis[-1] * np.sign(basis[-1] @ axis)
            if normal @ axis > 0.97 and np.median(np.abs((band - mid) @ normal)) < 0.00085:
                axis = normal
                top = np.median(((band - pos) @ axis))
                pos += (top - high) * axis
    gap = np.median(residual(np.r_[pos, axis])[: len(pts)])
    if not np.isfinite(gap) or gap > 0.014:
        raise ValueError("insufficient_visible_surface")
    T = np.eye(4)
    T[:3, 3] = pos
    T[:3, :3] = axis_frame(axis, prior[:3, :3])
    return T, dict(
        depth_points=len(points),
        surface_median_mm=float(1000 * gap),
        support_observed=table is not None,
        absolute_yaw_observed=False,
    )


def register(ep, raw, folder, binding, hashes, previous):
    from rsi_vision.depth_support import VERSION, confirm_pose, select_depth

    from rsi_sim2real.registration_evidence import summarize

    z = raw["depth_m"]
    cam = raw["camera"]
    sam = read(folder / "sam3.json")
    wapr = read(folder / "wapr.json")
    assert sam["rgb_sha256"] == wapr["rgb_sha256"] == hashes["rgb.png"]
    assert wapr["depth_sha256"] == sam["paired_depth_sha256"] == hashes["depth.npz"]
    bias, source, n = housings(z, cam, raw["housing_samples"], ep.readout, previous)
    surface = edge(z, cam, np.array(raw["robot"]["base_T"])[:3, 3])
    offset = bias if bias is not None else np.zeros(3)
    table = surface["front"][2] if surface else None
    if surface:
        surface = dict(surface, front=ep.readout(surface["front"]) - offset)
    findings = dict(
        worktop=surface, wrist_alignment=source, anchor_matches=n, unresolved={}, depth_issues={}
    )
    geometry = read(raw["assets"] / "cad/surfaces.json")
    camera = np.asarray(cam["world_T_camera"])
    registrations = {}
    with np.load(folder / "masks.npz", allow_pickle=False) as masks:
        for key, h in binding["registration_mesh_sha256"].items():
            if not sam["output"].get(key, {}).get("found") or key not in masks:
                findings["unresolved"][key] = "sam3_missing"
                continue
            evidence = wapr.get("depth_support", {}).get(key, {})
            if evidence.get("version") != VERSION or not evidence.get("ready"):
                findings["unresolved"][key] = evidence.get("reason") or "missing_depth_evidence"
                findings["depth_issues"][key] = evidence
                continue
            item = wapr["output"].get(key)
            if not item:
                findings["unresolved"][key] = "wapr_missing"
                continue
            if sha(raw["assets"] / "cad" / (key + ".obj")) != h:
                raise RuntimeError("mesh mismatch")
            prior = ep.wapr_pose(key, np.asarray(item["camera_T_object"]))
            measured = camera @ prior
            shape = geometry[key]
            diameter = evidence["diameter_m"]
            support = select_depth(z, masks[key], cam["K"], diameter)
            if not support[1]["ready"] or support[1]["selected_points"] != evidence["selected_points"]:
                raise RuntimeError("mismatched depth evidence")
            pts = cloud(z, cam, support[0])
            try:
                T, info = fit(pts, measured, shape, table)
            except ValueError as exc:
                findings["unresolved"][key] = str(exc)
                continue
            post = confirm_pose(
                z,
                masks[key],
                cam["K"],
                np.linalg.inv(camera) @ T,
                shape["bounds"],
                diameter,
                support=support,
            )
            if not post["ready"]:
                findings["unresolved"][key] = post["reason"]
                findings["depth_issues"][key] = post
                continue
            info.update(
                valid_depth_points=evidence["valid_points"],
                selected_fraction=evidence["selected_fraction"],
                depth_support_fraction=post["compatible_fraction"],
                raw_depth_support_fraction=evidence["compatible_fraction"],
                depth_filter=VERSION,
            )
            T[:3, 3] = ep.readout(T[:3, 3]) - offset
            registrations[key] = dict(
                source="sam3_wapr_rgbd",
                object_id=key,
                observation_id=raw["observation_id"],
                instance_id=key + "-visual-1",
                mesh_sha256=h,
                world_T_object=T.tolist(),
                quality=info,
            )
    findings["relations"] = summarize(registrations, geometry)
    return registrations, findings, bias
