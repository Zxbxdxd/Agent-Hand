"""One prepare call can ask several planners about the same observed table."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .common import digest

_ACTIVE = ContextVar("agent_hand_prepare_view", default=None)


def _frame(view):
    return digest({k:view.get(k) for k in (
        "source","artifact_directory","observation_id","frame_id","identity",
        "bounds_world_m","bounds_object_m","world_T_object")})


def _files(view):
    base = Path(view["artifact_directory"])
    stamp = []
    for filename in ("depth.npy","camera.json","robot_depth_matches.npy","selected_mask.npy"):
        try:
            s = (base/filename).stat()
        except FileNotFoundError:
            stamp.append(None)
        else:
            stamp.append((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))
    return stamp


@contextmanager
def scope(session, args):
    view = session.visual_objects.get(args["object_id"])
    if not view or view.get("source") != "sam3_wapr_rgbd":
        yield
        return
    state = dict(view=view, session=session, time=session.data.time,
                 frame=_frame(view), key=args["object_id"], reads=0, hits=0)
    token = _ACTIVE.set(state)
    try:
        yield state
    finally:
        _ACTIVE.reset(token)


def bound(view):
    current = _ACTIVE.get()
    return current is not None and current["view"] is view


def table(view, loader):
    if not bound(view):
        return loader(view)
    record = _ACTIVE.get()
    session = record["session"]
    if (session.data.time != record["time"]
            or session.visual_objects.get(record["key"]) is not view
            or _frame(view) != record["frame"]):
        raise RuntimeError("observation_changed_during_preparation")
    files = _files(view)
    if "table" not in record:
        observed = loader(view)
        if files != _files(view):
            raise RuntimeError("depth_changed_during_preparation")
        observed.top.setflags(write=False)
        record.update(table=observed, files=files, reads=1)
    else:
        if record["files"] != files:
            raise RuntimeError("depth_changed_during_preparation")
        record["hits"] += 1
    return record["table"]


def tree(observed):
    state = _ACTIVE.get()
    if state is None or state.get("table") is not observed:
        return cKDTree(observed.top[:,:2])
    if "tree" not in state:
        state["tree"] = cKDTree(observed.top[:,:2])
    return state["tree"]


def horizontal_pixels(depth, valid, inverse, transform, bounds):
    """Project a single image in strips. Each cross product is counted once."""
    selected = []
    distances = []
    for first in range(0, depth.shape[0]-1, 64):
        # One overlapping input row provides the lower neighbour, not a
        # repeated measurement. Output rows are disjoint, in camera order.
        sl = slice(first, first+65)
        mask = valid[sl]
        rows, cols = np.indices(mask.shape)
        rows += first
        rays = np.stack((cols, rows, np.ones_like(cols)), axis=-1) @ inverse.T
        world = (rays*np.where(mask, depth[sl], 0.)[...,None]) @ transform[:3,:3].T + transform[:3,3]
        dx = world[:-1,1:] - world[:-1,:-1]
        dy = world[1:,:-1] - world[:-1,:-1]
        normal = np.cross(dx,dy)
        area = np.linalg.norm(normal,axis=-1)
        flat = world[:-1,:-1][mask[:-1,:-1] & mask[:-1,1:] & mask[1:,:-1]
            & (area > 1.e-10) & (np.abs(normal[...,2]) >= .95*area)
            & (np.linalg.norm(dx,axis=-1)<.05) & (np.linalg.norm(dy,axis=-1)<.05)]
        xy = np.maximum(bounds[0,:2]-flat[:,:2],flat[:,:2]-bounds[1,:2])
        distance = np.linalg.norm(np.maximum(xy,0.),axis=1)
        # Keep the full 1.4 m footprint, not just the near-target samples
        # used to estimate height. Both are needed by the original planner.
        keep = distance < 1.4
        selected.append(flat[keep])
        distances.append(distance[keep])
    if not selected:
        return np.empty((0,3)), np.empty(0)
    return np.concatenate(selected), np.concatenate(distances)

