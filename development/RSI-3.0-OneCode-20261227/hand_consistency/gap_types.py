"""Classify nominal self-shadow bottlenecks at one sealed shutter. No new masks."""
from __future__ import annotations
from time import monotonic
from collections import Counter
from copy import copy

import numpy as np

from .sealed_sweep import checked
from .columns import opening_grid
from .motion_space import merged
from .geometry_projection import vertices,intersect
from .optical_separation import subtract
from .rays import shell_support


def classify(key,z,a,b,anchors):
    spans=merged(anchors.get(int(key),()))
    for lo,hi in subtract(z,1.8,spans):
        overlap=min(hi,b)-max(lo,a)
        if overlap<=1.e-8:continue
        if not spans:label="no_anchor"
        elif hi==spans[0][0]:label="ahead"
        elif lo==spans[-1][1]:label="farther"
        else:label="disjoint"
        yield label,overlap,spans


def analysis(ws,view,init,delta,anchors,source,extra,occupied):
    report=Counter()
    cause=Counter()
    record={}
    total=0
    for name,raw in init:
        world=np.vstack([raw,raw+delta])
        test=intersect(view,world,bound=.00001)
        if test is None:
            report["outside"]+=1
            continue
        y,x,low,high=test
        for i,j,a,b in zip(y,x,low,high):
            z=view.depth[i,j]
            key=i*view.depth.shape[1]+j
            if not source[i,j]:report["not_assigned"]+=1
            for label,length,spans in classify(key,z,a,b,anchors):
                where=("own" if source[i,j] else "extra" if extra[i,j] else "registered" if occupied[i,j] else "unknown")
                total+=1
                report[label]+=1
                report["facing_"+where]+=1
                cause[name]+=1
                item=dict(pixel=[int(j),int(i)],z=z,occupied=spans,low=a,high=b,
                    classification=where,overlap_mm=float(length*1000),link=name)
                if label not in record or item["overlap_mm"]>record[label]["overlap_mm"]:
                    record[label]=item
    return dict(cost=total,counts=dict(report),per_link=dict(cause),largest=record)


def run(root,allow,oven):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    v=ws.visibility
    labels=exposure_objects(p.image.parent,ws,p.registrations)
    occupied=np.zeros_like(v.depth,bool)
    for item in labels.values():occupied |= item["mask"]
    source,extra=shell_support(screen,d)
    x=arrays["right_hand_1_boxes"][0]
    hs=[vertices(ws,"right",j,b) for j,b in enumerate(x)]
    anchors=opening_grid(v,x)
    H=np.asarray(request["assessed"]["fk"]["right"])
    down=H[:3,0].copy()
    center=np.vstack([y for _,y in hs]).mean(0)
    lens=v.sensor[:3,3]
    if down@(lens-center)<0:down*=-1
    rows=[]
    t=monotonic()
    for label,axis in (("dorsal",down),("central",lens-center),("wrist",lens-H[:3,3]),("tips",lens-H[:3,3]-.114*H[:3,2])):
        for mm in (0.,2.,5.,12.,28.,75.):
            if monotonic()>t+98.:break
            vdelta=axis/np.linalg.norm(axis)*.001*mm
            if mm==0 and rows:continue
            result=analysis(ws,v,hs,vdelta,anchors,source,extra,occupied)
            rows.append(dict(axis=label,mm=mm,world_delta=vdelta.tolist(),**result))
    return dict(scope="offline_conservative_sweep_across_measured_anchors",motion_authorized=False,physics_steps=0,
         frame=counts,original_unmodified=True,results=rows,elapsed_s=monotonic()-t)
