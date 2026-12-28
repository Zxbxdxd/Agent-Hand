"""A necessary start condition on the measured hand, independent of the requested goal.

Report one actual sensor ray with nonzero optical Z, unassigned to self.
A point inside the frozen initial collision hull beyond that return witnesses
the original visibility failure. This is not evidence of physical collision.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from time import monotonic


from .origin_proof import line_ball


def witnesses(ws,side,boxes,view,projection,*,known_extra=None,objects=None,deadline=None):
    if view.error or not np.isfinite(view.depth).all():raise ValueError("unverified shutter")
    best=None
    unresolved=None
    count=0
    positive=0
    out_of_view=0
    check_count=0
    complete=True
    lookup={}
    for j,box in enumerate(boxes):
        if deadline and monotonic()>=deadline:
            complete=False
            break
        name,vertices=projection.vertices(ws,side,j,box)
        cut=projection.intersect(view,vertices)
        if cut is None:
            out_of_view+=1
            continue
        y,x,lo,hi=cut
        selected=(view.depth[y,x]>view.near)&~(view.own[y,x]&(view.own_z[y,x]==view.depth[y,x]))
        if not selected.any():continue
        count+=int(selected.sum())
        samples=(vertices-view.sensor[:3,3])@view.sensor[:3,:3]
        planes=ConvexHull(samples).equations
        for v,u in zip(y[selected],x[selected]):
            if deadline and monotonic()>=deadline:
                complete=False
                break
            check_count+=1
            uv=[int(u),int(v)]
            ray=np.linalg.inv(view.k)@[*uv,1.]
            z=view.depth[v,u]
            result=line_ball(planes,ray,z)
            if result["radius_m"]<1.e-6:continue
            positive+=1
            flag=bool(known_extra is not None and known_extra[v,u])
            labels=[name for name,record in (objects or {}).items() if record["mask"][v,u]]
            key=(int(u),int(v))
            data=dict(result,link=name,geometry_index=j,pixel=uv,matched_native_shell=flag,objects=labels,
                      native_only=bool(not ws.registered_native[v,u]),optical_ray=ray.tolist())
            if key not in lookup or lookup[key]["radius_m"]<result["radius_m"]:lookup[key]=data
            if best is None or result["radius_m"]>best["radius_m"]:best=data
            if not flag and (unresolved is None or result["radius_m"]>unresolved["radius_m"]):unresolved=data
    return dict(positive_pixel_link_pairs=positive,checked_foreground=check_count,found=count,
                unique_rays=len(lookup),unresolved_native_after_diagnostic=sum(not x["matched_native_shell"] for x in lookup.values()),
                in_original_mask=False,example=best,unresolved_example=unresolved,outside_links=out_of_view,complete=complete,
                required_original_view_blocked=bool(best),applies_only_at_frozen_start=True,
                physical_contact=None,action_allowed=False)


def run(root,allow,oven):
    from . import rays
    from .sealed_sweep import checked
    screen,d,frame,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    t=monotonic()
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    labels=exposure_objects(p.image.parent,ws,p.registrations)
    original,added=rays.shell_support(screen,d)
    result=witnesses(ws,"right",arrays["right_hand_1_boxes"][0],view,rays,known_extra=added,objects=labels,
                     deadline=monotonic()+48.)
    return dict(frame=frame,call=request["sequence"],reference=rec["file"],proof=result,
           scope="current measured opening only; no self or target waiver",
           elapsed_s=monotonic()-t,physics_steps=0,robot_output=False,motion_authorized=False)

def quick(root,allow,oven):
    from . import geometry_projection as geo
    from .origin_proof import first
    from .sealed_sweep import checked
    screen,d,counts,rec,arrays,target=checked(root,allow,oven)
    ws=screen.p.workspace
    v=ws.visibility
    initial=arrays["right_hand_1_boxes"][0]
    t=monotonic()
    fast=first(v,ws,"right",initial,geo)
    ts=monotonic()-t
    full=witnesses(ws,"right",initial,v,geo)
    if fast and not full["required_original_view_blocked"]:raise ValueError("false early witness")
    return dict(frame=counts,public_call=target["sequence"],sample_count=len(initial),fast=fast,
        fast_s=ts,full_s=monotonic()-t-ts,full=full,motion_authorized=False,physics_steps=0,robot_output=False)
