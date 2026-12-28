"""Measure how far unmatched native rays fall from a measured mechanical surface.

All correspondences derive from one archived exposure. A nearest triangle
only helps categorize the discrepancy. It is not a coverage permission.
"""
from time import monotonic
from collections import Counter
import numpy as np
from . import shells
from .sealed_sweep import checked
from .rays import vertices,intersect


def nearest(view,bodies,pixels,fit):
    from rsi_oven2.palm_geometry import _near_surface
    if not len(pixels):return []
    uv=np.array(pixels)
    z=view.depth[uv[:,1],uv[:,0]]
    local=(np.column_stack([uv,np.ones(len(pixels))])@np.linalg.inv(view.k).T)*z[:,None]
    best=np.full(len(uv),.025)
    labels=[None]*len(best)
    shift=np.zeros_like(local)
    for name,x,faces in bodies:
        raw=(x-view.sensor[:3,3])@view.sensor[:3,:3]
        model=(raw-fit[:3,3])@fit[:3,:3]
        idx,r=_near_surface(local,model[faces],.025)
        if not len(idx):continue
        errors=np.linalg.norm(r,axis=1)
        for i in np.unique(idx):
            where=np.flatnonzero(idx==i)
            j=where[np.argmin(errors[where])]
            if errors[j]>=best[i]:continue
            best[i]=errors[j]
            labels[i]=name
            shift[i]=r[j]
    return [dict(pixel=q,nearest=n,error_mm=float(s*1000)if n else None,
             delta=(e*1000).tolist()) for q,n,s,e in zip(pixels,labels,best,shift)]


def run(root,allow,oven):
    screen,d,frame,rec,records,query=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    ws=screen.p.workspace
    v=ws.visibility
    masked=exposure_objects(screen.p.image.parent,ws,screen.p.registrations)
    own=v.own&(v.own_z==v.depth)
    scope=own.copy()
    for item in masked.values():scope&=~item["mask"]
    H=records["right_hand_1_boxes"][0]
    failed=set()
    for i,b in enumerate(H):
        name,x=vertices(ws,"right",i,b)
        hit=intersect(v,x,bound=.000010)
        if hit is None:continue
        y,u,lo,hi=hit
        for a,w in zip(u,y):
            if not own[w,a]:failed.add((int(a),int(w)))
    failed=sorted(failed)[:60]
    t=monotonic()
    bodies=shells.installed(ws)
    pred=shells.predict(v,bodies,np.eye(4))
    y,x=np.indices(v.depth.shape)
    data=[]
    for label in ("installed","housing_a","housing_b"):
        shift=np.eye(4)
        info={}
        if label!="installed":
            try:
                shift,info=shells.refine(v,bodies,pred,scope,((x//9+y//9)%2==int(label=="housing_a")))
            except ValueError as exc:
                data.append(dict(label=label,error=str(exc)))
                continue
        answers=nearest(v,bodies,failed,shift)
        values=pred if label=="installed" else shells.predict(v,bodies,shift)
        for row in answers:
            a,w=row["pixel"]
            opt=values[0][w,a]
            bearing=np.linalg.inv(v.k)@[a,w,1.]
            signed=float((v.depth[w,a]-opt)*np.linalg.norm(bearing))
            row.update(native_added=not bool(ws.registered_native[w,a]),
                       bearing_delta_mm=1000.*signed if np.isfinite(signed) else None)
        data.append(dict(label=label,alignment=info,records=answers))
    return dict(frame=frame,comparison=data,registered_targets_changed=False,
           elapsed_s=monotonic()-t,motion_authorized=False,physics_steps=0,robot_output=False)
