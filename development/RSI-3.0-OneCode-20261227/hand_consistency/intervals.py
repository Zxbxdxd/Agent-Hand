"""Evaluate exact recorded strips, without accepting trajectories or changing the camera.

All finite, measured nominal robot-link endpoints are contained in each
polytope. Test the actual calibrated optical-Z rays. Any *remaining* hidden
interval keeps its original unknown status, even at a proposed contact.
"""
from __future__ import annotations
from collections import Counter
from time import monotonic
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from . import rays,columns
from .sealed_sweep import checked


def summarize(intersection,view,anchors,self_mask,target):
    v,u,lo,hi=intersection
    if not len(u):return dict()
    z=view.depth[v,u]
    keys=v*view.depth.shape[1]+u
    same=np.fromiter((any(a<=max(start,value)+1.e-12 and b>=end-1.e-12 for a,b in anchors.get(int(k),()))
                    for start,end,value,k in zip(lo,hi,z,keys)),bool,count=len(keys))
    unknown=(z<=0)
    obj=target[v,u]&~unknown
    own=self_mask[v,u]&~obj&~unknown
    other=~(obj|own|unknown)
    # Keep all unresolved foreground separate. Occupied intervals of a
    # different link count only when covered end to end by the old opening.
    old=own&same
    return dict(hit=len(v),old_self=int(old.sum()),new_self=int((own&~same).sum()),
           other=int(other.sum()),other_new=int((other&~same).sum()),missing=int(unknown.sum()),
           target=int(obj.sum()),target_behind=int((obj&(lo>z)).sum()),
           first_enter=int((obj&(lo<=z)).sum()))


def check_segment(ws,view,boxes,padding,*,measured,labels,budget,approach=False):
    from rsi_oven2.palm_geometry import _box_axes
    base,extra,target=labels
    parts={}
    for j,box in enumerate(boxes[0]):
        name,cloud=rays.vertices(ws,"right",j,box)
        axis=_box_axes(box[None])[0][0]
        local=(cloud-box.mean(0))@axis
        axes=_box_axes(boxes[:,j])[0]
        points=local@axes.swapaxes(-1,-2)+boxes[:,j].mean(1)[:,None,:]
        parts[j]=(name,points)
    anchors=columns.opening_grid(view,measured) if measured is not None else {}
    store=[]
    hits=[]
    clean=0
    eligible=range(len(padding))
    if approach:
        eligible=sorted(set([0,1,2,3,*np.linspace(4,len(padding)-1,20,dtype=int).tolist()]))
    for i in eligible:
        if monotonic()>=budget:break
        totals=Counter()
        for j,(name,points) in parts.items():
            pad=float(padding[i,j])
            if not np.isfinite(pad) or pad<0:
                totals["unverified"]+=1
                continue
            cloud=points[i:i+2].reshape(-1,3)
            # Check the RGB clip as well as left depth. Retain the original
            # max projection padding without manufacturing a border sample.
            x=(cloud-view.rgb[:3,3])@view.rgb[:3,:3]
            front=x[:,2].min()-pad
            if front<=view.near:
                totals["outside"]+=1
                continue
            uv=(x@view.K[:2].T)/x[:,2,None]
            bow=(np.max(abs(uv-view.K[:2,2]),0)+np.diag(view.K)[:2])*pad/front
            if np.any(uv.min(0)-bow<0) or np.any(uv.max(0)+bow>np.array(view.shape[::-1])-1):
                totals["outside"]+=1
                continue
            try:
                hit=rays.intersect(view,cloud,bound=pad)
            except (ValueError,FloatingPointError,QhullError):
                totals["unverified"]+=1
                continue
            if hit is None:
                totals["outside"]+=1
                continue
            original=summarize(hit,view,anchors,base,target)
            confidence=summarize(hit,view,anchors,base|extra,target)
            if not confidence:continue
            totals.update(confidence)
            totals["raw_external"]=totals.get("raw_external",0)+original.get("other",0)
            totals["raw_self_new"]=totals.get("raw_self_new",0)+original.get("new_self",0)
            v,u,lo,hi=hit
            if confidence.get("target") or confidence.get("other_new") or confidence.get("new_self"):
                z=view.depth[v,u]
                heights=1000*(hi-z)
                use=target[v,u]
                hits.append(dict(tick=int(i+1),link=name,
                    final_pad=bool(name.endswith("_touch_link")),**confidence,
                    max_overrun_mm=round(float(heights.max()),5),
                    target_overrun_mm=round(float(heights[use].max()),5) if use.any() else None,
                    pad_mm=round(1000*pad,5)))
        adverse=sum(totals[k] for k in ("new_self","other","missing","target","outside","unverified"))
        if not adverse:clean+=1
        store.append(dict(tick=int(i+1),**totals))
    return dict(total_intervals=len(padding),all_intervals=len(store)==len(padding),
             checked=len(store),no_hidden_intersection=clean,ticks=store,first=hits[:5],
             last=hits[-5:],parts=sorted(set(x["link"] for x in hits)),
             contact_only_needed=bool(hits) and len(store)==len(padding)
                     and all(not any(row.get(k,0) for k in ("other","missing","outside","unverified","new_self"))for row in store)
                     and all(x["final_pad"] and not x["target_behind"] and
                         not x["other"] and not x["new_self"] for x in hits),
             peak_target_overrun_mm=max([x["target_overrun_mm"] or 0 for x in hits],default=None))


def run(root,allow,oven):
    screen,d,counts,rec,arrays,target=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    from rsi_oven2 import palm_geometry as geom
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    base,extra=rays.shell_support(screen,d)
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    started=monotonic()
    out=[]
    # Examine the full closure first, then a sampled approach if time remains.
    for i in reversed(range(1,rec["segments"]+1)):
        key="right_hand_"+str(i)
        data=arrays[key+"_boxes"]
        pad=np.maximum(geom._arc_margin(data),np.maximum(arrays[key+"_pivot"],arrays[key+"_fingers"]))
        r=check_segment(ws,view,data,pad,measured=data[0] if i==1 else None,
                      labels=(base,extra,mask),budget=started+185.,approach=i==1)
        out.append(dict(segment=i,**r))
    return dict(frame=counts,call=target["sequence"],snapshot=rec["file"],segments=out,elapsed_s=monotonic()-started,
              playback=False,physics_steps=0,measurement_only=True,motion_authorized=False,visibility_changed=False)
