"""Evaluate why a single current hand/target exposure obstructs proposed entries.

This module is offline only. Distinguish physical separation, calibrated
self-membership, previously occupied volume, foreground and unseen shadow.
No result replaces the clearance, contact rules or full preflight.
"""
from time import monotonic
from collections import Counter
import numpy as np

from . import rays, shells
from .sensors import bind
from agent_hand_v2.common import check


def opening_grid(view,measured):
    bounds={}
    sensor_rays=shells.unit_rays(view.k,view.depth.shape)
    for planes,margin in view._opening(measured):
        # Compute conservative angular extents using the original anchor planes.
        # Only need rays whose first measurement is in front of the box's far side.
        selected=np.flatnonzero((view.depth<=.8).ravel())
        for v in np.array_split(selected,len(selected)//14000+1):
            a,b=view._interval(sensor_rays.reshape(-1,3)[v],planes,margin)
            use=(b>=a)&(b>view.depth.ravel()[v])
            for key,l,h in zip(v[use],a[use],b[use]):
                bounds.setdefault(int(key),[]).append((float(l),float(h)))
    return bounds


def coverage(ws,side,cloud,anchor,by,*,focus=None):
    view=ws.visibility
    stats=Counter()
    own,projected,target=by
    detail={}
    front={}
    for j,box in enumerate(cloud):
        name,vertices=rays.vertices(ws,side,j,box)
        hit=rays.intersect(view,vertices)
        if hit is None:
            stats["outside"]+=1
            continue
        v,u,lo,hi=hit
        if not len(v):continue
        z=view.depth[v,u]
        keys=v*view.depth.shape[1]+u
        old=np.fromiter((any(l<=max(low,d)+1.e-12 and h>=high-1.e-12 for l,h in anchor.get(int(key),()))
                   for low,d,high,key in zip(lo,z,hi,keys)),bool,count=len(keys))
        self_hit=own[v,u]|projected[v,u]
        contact=target[v,u]
        unresolved=(z<=0)|(~self_hit&~contact)
        hidden=~old&(z<hi)
        kinds=dict(shadow=len(v),initial=int(old.sum()),unknown=int(unresolved.sum()),
                   missing=int(np.sum(z<=0)),unidentified_new=int((hidden&unresolved).sum()),
                   first_surface_new=int((hidden&~unresolved&~(lo>z)).sum()),
                   self_new=int((hidden&self_hit).sum()),target_new=int((hidden&contact).sum()),
                   self_behind=int((hidden&self_hit&(lo>z)).sum()),object_behind=int((hidden&contact&(lo>z)).sum()))
        stats.update(kinds)
        if hidden.any():
            detail[name]=kinds
            a=np.flatnonzero(hidden)
            k=a[np.argmax(hi[hidden]-z[hidden])]
            front[name]=dict(pixel=[int(u[k]),int(v[k])],lo=float(lo[k]),hi=float(hi[k]),z=float(z[k]),
                             self_hit=bool(self_hit[k]),target=bool(contact[k]),unmatched=bool(unresolved[k]))
    return dict(totals=dict(stats),unseen_by_part=detail,example=front)


def run(root,allow,oven):
    from agent_hand_v2.review.recorded_scene import assess
    from .catalog import distinct
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    target=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    own,extra=rays.shell_support(screen,d)
    q=screen.body()
    ws.ik.poses(q)
    measured=ws.sample(ws.ik.scratch)[ws.groups["right","hand"]]
    t=monotonic()
    anchor=opening_grid(view,measured)
    labels=(own,extra,target)
    def measure(boxes,label,**info):
        return dict(stage=label,**info,**coverage(ws,"right",boxes,anchor,labels))
    projections=[measure(measured,"start")]
    center=measured.reshape(-1,3).mean(0)
    towards=view.sensor[:3,3]-center
    towards/=np.linalg.norm(towards)
    for dist in (.002,.005,.010,.020,.040,.070,.09):
        projections.append(measure(measured+dist*towards,"toward_lens",distance_m=dist))
    modes=[]
    if d["calls"] and d["calls"][0]["skill"]=="generate_grasps":
        engine,rows,solutions=distinct(screen,d,provider,upper,fore,shoulders,root,allow,oven,
                subset=(0,1,2,3,11,14,16),limit=19)
        saved=[]
        original=ws.check
        def inspect(report,segment,side,link,boxes,objects,**kw):
            if side=="right" and link=="hand":
                saved.append((segment,boxes))
            return original(report,segment,side,link,boxes,objects,**kw)
        ws.check=inspect
        valid=sorted([x for x in solutions if x[0]["all_pass"]],key=lambda x:max(x[0]["turn_deg"]))
        for record,c in valid[:3]:
            if monotonic()>t+160:break
            saved.clear()
            segs=[dict(seconds=1.12,right=dict(candidate=c["id"],stage="pregrasp")),
                  dict(seconds=.88,settle_s=.28,right=dict(candidate=c["id"],stage="squeeze"))]
            try:
                report=assess(screen,segs,engine,c,shoulders,upper,fore)
            except ValueError as exc:
                modes.append(dict(id=c["id"],failure=str(exc)))
                continue
            modes.append(dict(id=c["id"],turn=max(record["turn_deg"]),issues=report["issues"],hits=report["hits"]))
            for number,track in saved:
                nn=len(track)-1
                for i in sorted(set((1,nn//8,nn//4,nn//2,nn,nn-1))):
                    projections.append(measure(track[i],"grasp",segment=number,tick=i,n=nn,id=c["id"]))
    return dict(frame=counts,scope="sampled hull endpoints only, not continuous clearance",
                labels="original+same shell diagnostic only",reports=projections,grips=modes,
                elapsed_s=monotonic()-t,motion_authorized=False,robot_output=False,physics_steps=0)
