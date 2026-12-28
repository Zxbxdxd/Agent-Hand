"""Separate the optical fit support from all measured obstructions.

The returned boolean subset can only define a *soft* target cost. Original
registration, pixels, self masks, workspace obstacles and full preflights
are read-only. A missing or ambiguous sample cannot make any request legal.
"""
import numpy as np


def window(view,mask,transform,bounds,*,reserve=.009):
    a=np.asarray(mask,bool)
    pose=np.asarray(transform)
    band=np.asarray(bounds)
    if (view.error or a.shape!=view.depth.shape or pose.shape!=(4,4) or
        band.shape!=(2,3) or not np.isfinite(band).all() or not np.isfinite(pose).all()
        or not .0<=reserve<=.012 or not np.all(band[1]>band[0])):
        raise ValueError("invalid target geometry")
    y,x=np.nonzero(a&~view.own&(view.depth>view.near)&(view.depth<3.5))
    rays=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(view.k).T
    transform=np.linalg.inv(pose)@view.sensor
    local=(rays*view.depth[y,x,None])@transform[:3,:3].T+transform[:3,3]
    outside=np.maximum(band[0]-local,local-band[1]).max(1)
    near=outside<=reserve
    selected=np.zeros_like(a)
    selected[y[near],x[near]]=True
    status=dict(labeled=int(a.sum()),input_count=len(y),eligible=int(near.sum()),outside=int((~near).sum()),
            outside_3mm=int((outside>.003).sum()),outside_20mm=int((outside>.02).sum()),
            max_excess_m=float(outside.max())if len(x) else None,filter_only_for_soft_score=True,
            viewer_unchanged=True,pose_changed=False,motion_authorized=False)
    return selected,status
