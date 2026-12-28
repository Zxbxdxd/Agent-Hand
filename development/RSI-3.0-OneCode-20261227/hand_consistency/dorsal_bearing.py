"""Look for hand postures whose own shadow allows a direct motion toward the camera.

This is an analytic CAD-only posture comparison. No simulated plant, robot
output, scene rendering or permission. No captured range is modified. The
future observation remains unknown until a real shutter is triggered.
"""
from __future__ import annotations
from time import monotonic
from collections import Counter
import itertools

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from . import shells
from .geometry_projection import vertices
from .sealed_sweep import checked


def angular_bounds(points,rays,near=.045):
    if points[:,2].min()<=near:raise ValueError("near")
    xy=points[:,:2]/points[:,2,None]
    return np.flatnonzero(np.all((rays[:,:2]>=xy.min(0)-.01)&(rays[:,:2]<=xy.max(0)+.01),1))


def angles(ws,v,boxes,points,skin,H,base,roll,pitch,*,distance=.056,skip=1):
    # Finger and wrist poses are relative to the nominal instantaneous palm.
    center=H[:3,3]
    yaw=H[:3,:3]@Rotation.from_rotvec([.0,pitch,roll]).as_matrix()@H[:3,:3].T
    rot=lambda a:(a-center)@yaw.T+center
    transform=lambda a:(a-v.sensor[:3,3])@v.sensor[:3,:3]
    boundary=rot(boxes)
    corners=transform(boundary.reshape(-1,3))
    angular=(corners@v.k[:2,:].T)/corners[:,2,None]
    edge=float(np.min(np.minimum(angular,np.array(v.depth.shape[::-1])-1-angular)))
    if edge<1.:return dict(edge=edge)
    # Use only the signed visual shell of the hand for the ranking estimate.
    # This cannot stand in for wrist, environment or support checks.
    silhouettes=[(n,rot(x),f) for n,x,f in skin]
    expected,ids,_,cost=shells.predict(v,silhouettes,np.eye(4))
    row,col=np.nonzero(ids>=0)
    row,col=row[::skip],col[::skip]
    z=expected[row,col]
    rays=np.stack((col,row,np.ones(len(col))),1)@np.linalg.inv(v.k).T
    low=[];high=[]
    for eq,margin in v._opening(boundary):
        a,b=v._interval(rays,eq,margin)
        low.append(a);high.append(b)
    # A fully covered starting interval cannot hide a newly occupied gap.
    # Keep a stricter per-box tally as well as the optimistic union.
    a=np.array(low).T
    b=np.array(high).T
    inside=(b>=a)&(b>z[:,None])
    nearest=np.min(np.where(inside,a,np.inf),1)
    normal=-(yaw@H[:3,0])
    if normal@(v.sensor[:3,3]-center)<0.:normal=-normal
    proposals=[]
    for direction in (normal,):
        blocked=Counter()
        spatial=0
        bad_rays=set()
        gap_cost=0.
        examples=[]
        for name,cloud in points:
            x=transform(rot(cloud))
            moved=x+distance*(direction@v.sensor[:3,:3])
            pair=np.vstack((x,moved))
            ix=angular_bounds(pair,rays)
            if not len(ix):continue
            eq=np.unique(np.round(ConvexHull(pair).equations,12),axis=0)
            parts=[v._interval(rays[batch],eq,1.e-5)for batch in np.array_split(ix,1+len(ix)//260)]
            lo,hi=[np.concatenate(side) for side in zip(*parts)]
            check=np.maximum(lo,z[ix])
            occupied=(hi>=lo)&(hi>z[ix])
            covered=np.any(inside[ix]&(a[ix]<=check[:,None])&(b[ix]>=hi[:,None]),1)
            fail=occupied&~covered
            if np.any(fail):
                bad_rays.update(ix[fail])
                blocked[name]=int(fail.sum())
                conflict=np.maximum(0.,np.minimum(hi,nearest[ix])-check)
                gap_cost+=float(conflict[fail].sum())
                spatial+=int((conflict[fail]<=0.).sum())
        proposals.append(dict(blocked=sum(blocked.values()),keys=len(bad_rays),other=spatial,
                         gap_cost=gap_cost,links=dict(blocked)))
    delta=Rotation.from_matrix(base[:3,:3].T@yaw@base[:3,:3]).as_rotvec()
    return dict(edge=edge,unique=len(rays),direction=normal.tolist(),turn_base=delta.tolist(),
             current_cosine=float(normal@(v.sensor[:3,3]-center)/np.linalg.norm(v.sensor[:3,3]-center)),
             axis_world_m=(distance*normal).tolist(),result=proposals[0])


def run(root,allow,oven,*,palm=False):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    ws=screen.p.workspace
    v=ws.visibility
    initial=arrays["right_hand_1_boxes"][0]
    tips=[vertices(ws,"right",j,b) for j,b in enumerate(initial)]
    labels={x for x,_ in tips}
    skin=[(s,x,f) for s,x,f in shells.installed(ws) if s in labels]
    H=np.asarray(request["assessed"]["fk"]["right"])
    base=np.asarray(request["assessed"]["base"])
    t=monotonic()
    rows=[]
    values=(0.,-.14,.14,-.28,.28,-.42,.42,-.56,.56)
    pairs=itertools.product(values,values) if not palm else itertools.product(np.pi+np.array(values),values)
    for r,s in sorted(pairs,key=lambda v:sum(x*x for x in v)):
        if monotonic()-t>150.:break
        test=angles(ws,v,initial,tips,skin,H,base,r,s,skip=2)
        rows.append(dict(roll=r,pitch=s,**test))
    return dict(frame=counts,scope="remote_viewpoint_hypothesis_only",motion_authorized=False,
           analysis=rows,elapsed_s=monotonic()-t,robot_output=False,physics_steps=0)


def palm(root,allow,oven):return run(root,allow,oven,palm=True)
