"""Ordered empty-hand alternatives from the admitted task, on one frozen stance intent.

Only the task's palm waypoints vary. Do not retry a rejected physical movement.
The original full two-arm stance check runs again for the selected reference.
"""
from __future__ import annotations
from time import monotonic
import json
import numpy as np

from .transit import project,triplet


def first_obstruction(p,initial,ref):
    """Cheap, rejection-only preview of the two wrists before a full check.

    Use the exact installed rigid-sweep check on these parts. The original
    whole-body check on both sides remains mandatory for every survivor.
    """
    from .palm_geometry import _pivot_margin
    from scipy.spatial.transform import Rotation
    ws=p.workspace
    report=ws.report(p)
    if report.get("stale") or not report["checked"]:
        raise ValueError("invalid stance exposure")
    for i,side in enumerate(("left","right"),3):
        turn=ref.rotations[:,i]@ref.rotations[0,i].T
        centers=ref.markers[:,i]
        steps=Rotation.from_matrix(turn[:-1].swapaxes(-1,-2)@turn[1:]).as_rotvec()
        offsets=initial[ws.groups[side,"forearm"]]-centers[0]
        path=np.einsum("tij,nbj->tnbi",turn,offsets)+centers[:,None,None,:]
        ws.check(report,1,side,"forearm",path,p.registrations,payload=None,
                 pivot_margin=_pivot_margin(offsets,steps),rigid_sweep=True)
        if report["hits"]:return report["hits"][0]
    return None


def select(p, q, original, default, receipt, hands, options, seconds):
    if receipt is None:
        return default,None
    if (default.held or original.held or p.latest.get("stale") is not False or
            p.frame!=receipt.get("frame_id") or p.frame!=receipt.get("observation_id")
            or p.latest.get("frame_id")!=p.frame or p.latest.get("calibration")!="current"
            or p.workspace.frame!=p.frame or triplet(default)!=triplet(original)
            or receipt.get("motion_authorized") is not False):
        raise ValueError("unbound empty-hand preflight")
    deadline=monotonic()+seconds
    trials=[]
    choice=None
    p.workspace.ik.poses(q)
    initial=p.workspace.sample(p.workspace.ik.scratch)
    try:
        # These are alternate *references* for one unsent stance. All candidates
        # are compared at the same calibrated snapshot before tick zero.
        for index,params in enumerate([receipt["waypoint"],*options]):
            if monotonic()>=deadline:
                break
            try:
                if index==0:
                    ref,proof=default,dict(receipt)
                else:
                    ref,proof=project(original,hands,params,.02)
                    for key in ("frame_id","observation_id","leg"):
                        if key in receipt: proof[key]=receipt[key]
                if (ref.n!=original.n or ref.transfers!=original.transfers or ref.held or
                        triplet(original)!=triplet(ref) or not np.array_equal(original.markers[0],ref.markers[0])
                        or not np.array_equal(original.rotations[0],ref.rotations[0])):
                    raise RuntimeError("non-hand stance geometry changed")
                hit=first_obstruction(p,initial,ref)
                if hit:
                    trials.append(dict(index=index,reason="forearm_conflict",evidence=hit))
                    continue
                test=p.workspace.check_stance(p,q,ref)
            except ValueError as exc:
                if not (str(exc).startswith("stance sweep ") or str(exc) in
                        ("excessive initial palm motion","unsupported palm waypoint")):
                    raise
                trials.append(dict(index=index,reason=str(exc)[:140]))
                continue
            if (test.get("held_clearance")!="not_applicable" or p.frame!=receipt.get("frame_id")
                    or p.latest.get("stale") is not False):
                raise ValueError("stance survey inconclusive")
            if monotonic()>=deadline:break
            choice=index
            trials.append(dict(index=index,screened=True))
            proof.update(route_index=index,examined=len(trials),route_checks=trials,
                         role="dual_empty",motion_authorized=False)
            return ref,proof
        raise ValueError("no admissible empty-hand route")
    finally:
        record=dict(frame_id=receipt["frame_id"],started=False,trials=trials,selected=choice,
                    timeout=monotonic()>=deadline,allowed_s=seconds,motion_authorized=False)
        with (p.out/"palm-routes.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")
