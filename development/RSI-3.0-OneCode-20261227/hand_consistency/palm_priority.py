"""Fast ordering of a bounded OneCode menu. A hint can never authorize a stance.

Sampled CAD and depth are only used to decide which single unsent palm
reference will be examined in the full, unmodified stance preflight.
"""
from __future__ import annotations
import json
from time import monotonic
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from rsi_oven2.transit import project,triplet
from rsi_oven2.palm_geometry import _box_axes


def hull(ws,ix,cache):
    g=int(ws.geom_ids[ix])
    m=ws.ik.m
    mesh=int(m.geom_dataid[g])
    if mesh<0 or int(m.geom_type[g])!=7:return None
    if mesh not in cache:
        a=int(m.mesh_vertadr[mesh])
        try:
            eq=ConvexHull(m.mesh_vert[a:a+int(m.mesh_vertnum[mesh])].astype(float)).equations
        except QhullError:
            eq=None
        cache[mesh]=eq
    return cache[mesh]


def sample_risk(p,initial,ref,cache):
    """Score nominal point-in-link intersections. No recovery, no actuation."""
    ws=p.workspace
    tree=ws.tree
    # Preserve dense samples through the initial hand blend, then every fourth tick.
    timing=np.unique(np.r_[np.arange(0,min(ref.n,80),2),np.arange(80,ref.n,4),ref.n]).astype(int)
    hits=near=0
    first=None
    for j,side in enumerate(("left","right"),3):
        rotation=ref.rotations[timing,j]@ref.rotations[0,j].T
        track=ref.markers[timing,j]
        for group in ("forearm","elbow","hand"):
            ids=ws.groups[side,group]
            boxes=initial[ids]
            axes=_box_axes(boxes)[0]
            center=boxes.mean(axis=1)
            half=np.abs(np.einsum('nij,njk->nik',boxes-center[:,None],axes)).max(1)
            centers=(center-ref.markers[0,j])@rotation.swapaxes(1,2)+track[:,None]
            scan=tree.query_ball_point(centers,np.linalg.norm(half,axis=1)+.001)
            ii,jj=np.nonzero(np.frompyfunc(len,1,1)(scan).astype(int)>0)
            if not len(ii):continue
            for k in np.unique(jj):
                time=ii[jj==k]
                matches=[scan[t,k] for t in time]
                points=tree.data[np.concatenate(matches).astype(int)]
                ticks=np.repeat(time,[len(i) for i in matches])
                delta=points-centers[ticks,k]
                local=np.einsum('ni,nij->nj',delta,rotation[ticks])@axes[k]
                overlap=(np.abs(local)<half[k]+.0005).all(axis=1)
                if not overlap.any():continue
                local=local[overlap]
                ticks=ticks[overlap]
                near+=len(ticks)
                geom=int(ws.geom_ids[ids[k]])
                planes=hull(ws,int(ids[k]),cache)
                if planes is None:
                    conflict=(abs(local)<=half[k]).all(axis=1)
                else:
                    offset=local+ws.ik.m.geom_aabb[geom,:3]
                    conflict=np.zeros(len(offset),bool)
                    for n in range(0,len(offset),64):
                        block=offset[n:n+64]
                        conflict[n:n+len(block)]=np.all(block@planes[:,:3].T+planes[:,3]<=.00035,axis=1)
                if conflict.any():
                    hits+=int(conflict.sum())
                    tick=int(timing[ticks[conflict]].min())
                    if first is None or first["tick"]>tick:
                        first=dict(side=side,link=group,tick=tick)
    return dict(sample_hits=hits,broad=near,first=first,role="risk_estimate",approval=False)


def select(p,q,original,default,receipt,hands,options,seconds,incline=None,azimuth=0.):
    if receipt is None:return default,None
    ws=p.workspace
    if (original.held or default.held or original.mode!="walk" or p.latest.get("stale") is not False or
            p.frame!=receipt.get("frame_id") or p.frame!=receipt.get("observation_id")
            or p.latest.get("frame_id")!=p.frame or p.latest.get("calibration")!="current"
            or ws.frame!=p.frame or not ws.report(p)["checked"] or not ws.tree.n or
            receipt.get("motion_authorized") is not False):
        raise ValueError("invalid palm ranking frame")
    start=monotonic()
    deadline=start+seconds
    cache={}
    ranking=[]
    report=[]
    chosen=None
    ws.ik.poses(q)
    measured=ws.sample(ws.ik.scratch)
    try:
        for i,params in enumerate([receipt["waypoint"],*options]):
            if monotonic()>=deadline:break
            if i==0:
                ref,proof=default,dict(receipt)
            else:
                try:
                    ref,proof=project(original,hands,params,.02)
                except ValueError as exc:
                    if str(exc) not in ("excessive initial palm motion","unsupported palm waypoint"):raise
                    report.append(dict(index=i,reason=str(exc)))
                    continue
                for name in ("frame_id","observation_id","leg"):
                    if name in receipt:proof[name]=receipt[name]
            if incline is not None:
                from .incline import angle_pose
                try:
                    ref,proof=angle_pose(ref,original,proof,hands,incline,azimuth)
                except ValueError as exc:
                    if str(exc)!="excessive initial palm motion":raise
                    report.append(dict(index=i,reason=str(exc)))
                    continue
            if (ref.n!=original.n or ref.transfers!=original.transfers or ref.held or
                    triplet(ref)!=triplet(original) or not np.array_equal(ref.markers[0],original.markers[0])
                    or not np.array_equal(ref.rotations[0],original.rotations[0])):
                raise ValueError("altered non-palm reference")
            trial=sample_risk(p,measured,ref,cache)
            report.append(dict(index=i,**trial))
            key=(trial["sample_hits"],i)
            ranking.append((key,ref,proof))
            if not trial["sample_hits"]:break
        if monotonic()>=deadline or not ranking:
            raise ValueError("empty-hand screening exhausted")
        # If all samples are suspect we still require the real, continuous
        # two-arm check. A sampled overlap cannot grant or withdraw permission.
        (_,chosen),selected,proof=min(ranking,key=lambda row:row[0])
        proof.update(route_index=chosen,examined=len(report),route_checks=report,role="dual_empty",
                    motion_authorized=False,full_check_required=True)
        return selected,proof
    finally:
        record=dict(frame_id=receipt["frame_id"],selected=chosen,trials=report,started=False,
             elapsed_s=monotonic()-start,timeout=monotonic()>=deadline,full_check_required=True,
             motion_authorized=False)
        with (p.out/"palm-routes.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(record,allow_nan=False,sort_keys=True)+"\n")
