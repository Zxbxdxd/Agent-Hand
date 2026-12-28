"""One-frame evidence on visibility. Never participates in a move or an approval."""
from copy import copy
from time import monotonic
import numpy as np

from . import rays,shells
from .sensors import bind


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    source=view.own&(view.own_z==view.depth)
    labels=exposure_objects(p.image.parent,ws,p.registrations)
    protected=np.zeros_like(source)
    for entry in labels.values():protected|=entry["mask"]
    base=screen.body()
    ws.ik.poses(base)
    q=ws.sample(ws.ik.scratch)
    bodies=shells.installed(ws)
    rows=[]
    z=view.depth
    ii,jj=np.indices(z.shape)
    tiles=(ii//8+jj//8)%2==1
    t=monotonic()
    estimated=shells.predict(view,bodies,np.eye(4))
    for test in ("original","native","train_even","train_odd"):
        result=dict(test=test)
        if test in ("original","native"):
            predicted=estimated
        else:
            try:
                shift,check=shells.refine(view,bodies,estimated,source&~protected,tiles if test=="train_even" else ~tiles)
                result["fit"]=check
                predicted=shells.predict(view,bodies,shift)
            except ValueError as exc:
                rows.append(dict(test=test,error=str(exc)))
                continue
        usable,stats=shells.score(view,predicted,protected)
        if test=="original":usable[:]=False
        hypotheses=copy(view)
        hypotheses.own=source|usable
        hypotheses.own_z=np.where(hypotheses.own,z,0.)
        result.update(shell=stats,supported_extra=int(np.sum(usable&~source)),pairs=predicted[-1],by_hand={})
        for s in ("left","right"):
            boxes=q[ws.groups[s,"hand"]]
            g=hypotheses.gap(np.stack((boxes,boxes)),np.zeros((1,len(boxes))),measured=boxes)
            mask=rays.profile(ws,s,boxes,(source,usable&~source,protected))
            result["by_hand"][s]=dict(still=g,unconfirmed=mask["totals"]["unknown"],
                    examples=[item["unresolved"] for item in mask["parts"] if item.get("unresolved")][:3])
        rows.append(result)
    return dict(frame=counts,receipts=rows,elapsed_s=monotonic()-t,arms=len(bodies),
            visibility_rules_changed=False,scope="diagnostic_only_no_reclassification",motion_authorized=False,physics_steps=0)
