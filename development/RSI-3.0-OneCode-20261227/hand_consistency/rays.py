"""Inspect original measured rays vs true collision hull vertices. Evidence only.

No alternate rendering, no object states from physics, no synthetic depths.
A hit at a registered target can never speak for the space behind it.
"""
from copy import copy
from collections import Counter
from time import monotonic
import numpy as np
from scipy.spatial import ConvexHull, cKDTree, QhullError

from .sensors import bind
from agent_hand_v2.common import check,pose


from .geometry_projection import vertices, intersect


def shell_support(screen,data):
    # Is the sealed depth image consistent with the exposure-time shell test on
    # the *native* lens? Never change the exposure or any actual masks.
    ws=screen.p.workspace
    view=ws.visibility
    initial=screen.robot
    try:
        screen.robot=data["identity"]["before"]
        ws.ik.poses(screen.body())
        estimate=view.own & (view.own_z==view.depth)
        cam=dict(world_T_camera=view.sensor.tolist(),K=view.k.tolist())
        added=np.zeros_like(estimate)
        y,x=np.nonzero((view.depth>view.near)&(view.depth<1.1)&~estimate)
        rays=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(view.k).T
        pts=(rays*view.depth[y,x,None])@view.sensor[:3,:3].T+view.sensor[:3,3]
        nonrobot=np.ones(len(pts),bool)
        ws._mask_shells(cKDTree(pts),nonrobot,cam,view.sensor[:3,3])
        added[y[~nonrobot],x[~nonrobot]]=True
    finally:
        screen.robot=initial
        ws.ik.poses(screen.body())
    return estimate,added


def profile(ws,side,boxes,labels):
    view=ws.visibility
    original,matched,target=labels
    rows=[]
    for j,box in enumerate(boxes):
        link,xyz=vertices(ws,side,j,box)
        item=dict(slot=j,link=link,verts=len(xyz))
        u=intersect(view,xyz)
        if u is None:
            item["scope"]="outside"
        else:
            i,k,low,high=u
            depth=view.depth[i,k]
            other=~original[i,k]&~matched[i,k]&~target[i,k]
            self_hit=original[i,k]|matched[i,k]
            item.update(n=len(i),self_points=int(original[i,k].sum()),native_matched=int(matched[i,k].sum()),
                        target=int(target[i,k].sum()),unknown=int(other.sum()),missing=int(np.sum(depth<=0.)),
                        entirely_behind=int((low>depth).sum()),behind_object=int(((low>depth)&target[i,k]).sum()),
                        self_hidden=int(((low>depth)&self_hit).sum()))
            if other.any():
                a=np.flatnonzero(other)[np.argmax((high-depth)[other])]
                item["unresolved"]=dict(uv=[int(k[a]),int(i[a])],z=depth[a].item(),
                               low=low[a].item(),high=high[a].item(),ordinary_winner=bool(ws.registered_native[i[a],k[a]]))
        rows.append(item)
    keys=("n","self_points","native_matched","target","unknown","missing","entirely_behind","behind_object","self_hidden")
    return dict(parts=rows,totals={k:sum(item.get(k,0) for item in rows) for k in keys},
                outside=sum(bool(r.get("scope")) for r in rows))


def run(root,allow,oven):
    from agent_hand_v2.review.recorded_scene import assess
    from .catalog import distinct
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    p=screen.p
    from rsi_oven2.visibility import exposure_objects
    ws=p.workspace
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    own,correspondence=shell_support(screen,d)
    labels=(own,correspondence,mask)
    checks=[]
    def actual(state,key):
        screen.robot=state
        ws.ik.poses(screen.body())
        row=ws.sample(ws.ik.scratch)
        for s in ("left","right"):
            checks.append(dict(stage=key,side=s,**profile(ws,s,row[ws.groups[s,"hand"]],labels)))
    actual(d["identity"]["before"],"exposure")
    actual(d["observation"]["robot"],"rest")
    engine,rows,solutions=distinct(screen,d,provider,upper,fore,shoulders,root,allow,oven,limit=30.)
    saved=[]
    old=ws.check
    def inspect(report,segment,side,link,boxes,objects,**kw):
        if side=="right" and link=="hand":
            saved.append((segment,boxes))
        return old(report,segment,side,link,boxes,objects,**kw)
    ws.check=inspect
    valid=sorted([x for x in solutions if x[0]["all_pass"]],key=lambda x:max(x[0]["turn_deg"]))
    begin=monotonic()
    evidence=[]
    for record,c in valid[:3]:
        if monotonic()>begin+120:break
        saved.clear()
        rows=[dict(seconds=1.12,right=dict(candidate=c["id"],stage="pregrasp")),
              dict(seconds=.88,settle_s=.28,right=dict(candidate=c["id"],stage="squeeze"))]
        try:
            a=assess(screen,rows,engine,c,shoulders,upper,fore)
        except ValueError as exc:
            evidence.append(dict(id=c["id"],failure=str(exc)))
            continue
        evidence.append(dict(id=c["id"],issues=a["issues"],turn=record["turn_deg"],hits=a["hits"]))
        for seg,boxes in saved:
            for index in (len(boxes)//2,len(boxes)-1):
                checks.append(dict(stage=f"segment-{seg}",side="right",index=index,end=index==len(boxes)-1,
                       candidate=c["id"],**profile(ws,"right",boxes[index],labels)))
    return dict(frame=counts,analysis="nominal hull intercepts; masks and clearance decisions unchanged",plans=evidence,
                measurements=checks,original_self=int(own.sum()),same_shell_test_on_native=int(correspondence.sum()),
                motion_authorized=False,robot_output=False,physics_steps=0)
