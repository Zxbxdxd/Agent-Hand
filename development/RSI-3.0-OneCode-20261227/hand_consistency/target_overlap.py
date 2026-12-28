"""Risk of hiding the current registered mask at an unloaded endpoint.

Only computes a cost. The imager is frozen for this estimate. Neither a
photo nor a feasibility check of the unknown future scene is implied.
"""
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation
from .view_direction import footprint


def window(view,target,stride):
    mask=np.asarray(target)
    if mask.dtype.kind!="b" or mask.shape!=view.depth.shape or not mask.any():
        raise ValueError("no target pixels")
    v,u=np.nonzero(mask)
    grid=np.zeros(view.depth[::stride,::stride].shape,np.int32)
    np.add.at(grid,(v//stride,u//stride),1)
    return grid


def score(ws,base,palm,measured,target,rows,deadline):
    if not rows:return []
    grid=window(ws.visibility,target,3)
    hand=measured[ws.groups["right","hand"]]
    relative=hand-palm[:3,3]
    results=[]
    for item in rows:
        if monotonic()>deadline:break
        turn=Rotation.from_rotvec(item["rotation_world"]).as_matrix()
        shift=base[:3,:3]@item["delta"]
        cloud=relative@turn.T+palm[:3,3]+shift
        image=footprint(ws.visibility,cloud,stride=3)
        if not image:continue
        unsteady=0
        for displacement in ((0.,-.009,-.006),(.006,.008,-.005),(-.005,.0,.009)):
            provisional=footprint(ws.visibility,cloud+base[:3,:3]@displacement,stride=3)
            n=grid.sum() if not provisional else grid[provisional[0]>0].sum()
            unsteady=max(unsteady,int(n))
        overlap=int(grid[image[0]>0].sum())
        total=int(grid.sum())
        prediction=dict(center=overlap,worst_nearby=max(unsteady,overlap),available=total,
                      early_risk_only=True,measured_next_view=False,approval=False)
        results.append(dict(item,target_risk=prediction))
    return sorted(results,key=lambda r:(r["target_risk"]["worst_nearby"],r["cost"]))


def run(root,allow,oven):
    from .nominal import solve,traces
    from .axis_fit import reorient
    from .lead_options import proposals
    from .lead_rank import score as ordered
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    from rsi_agent_hand.common import frame
    ws=screen.p.workspace
    H=np.asarray(screen.robot["hands"]["right"]["fk"])
    base=np.asarray(screen.robot["base_T"])
    mask=exposure_objects(screen.p.image.parent,ws,screen.p.registrations)["cup"]["mask"]
    goal=np.array(c["binding"]["world_T_object"])@frame(c["squeeze"][-1])
    records=[]
    traces(screen,records)
    risk=evaluate(original)
    hand=[a for a in records if a["side"]=="right" and a["link"]=="hand"]
    ws.ik.poses(ws.start)
    raw=ws.sample(ws.ik.scratch)
    entry,end=raw.copy(),raw.copy()
    field=ws.groups["right","hand"]
    entry[field]=hand[0]["boxes"][-1]
    end[field]=hand[-1]["boxes"][-1]
    t=monotonic()
    options=proposals(ws,base,H,goal,raw[field],entry[field],end[field],t+1.)
    bank=reorient(ws,base,H,goal,raw,entry,end,options,deadline=t+2.)
    host=screen.p
    rec=host.records()
    shoulder=rec["shoulders"]["right"]
    accepted=[]
    for row in bank:
        disp=base[:3,:3]@row["delta"]
        if (H[:3,3]-shoulder+disp)@disp>-.00002:continue
        reserve=.11
        for a in (.25,.5,.75,1.):
            r=Rotation.from_rotvec(a*np.asarray(row["rotation_world"]))*Rotation.from_matrix(H[:3,:3])
            fit=host.arm_advice("right",dict(xyz=H[:3,3]+a*disp,xyzw=r.as_quat()),rec)
            if fit["flags"]:break
            reserve=min(.11-abs(fit["straight_wrist_error_m"]),reserve)
        else:
            if reserve>.001:accepted.append(dict(row,arm_margin_m=reserve))
    t0=monotonic()
    by_image=score(ws,base,H,raw,mask,accepted,t+5.)
    cost=monotonic()-t0
    baseline=ordered(ws,base,H,raw,accepted[:40],t+7.)
    entries=ordered(ws,base,H,raw,by_image[:40],t+9.)
    reports=[]
    for item in entries[:10]:
        step=dict(seconds=1.46,settle_s=.4,right=dict(use_measured=True,express="world",
               delta_m=(base[:3,:3]@item["delta"]).tolist(),rotvec=item["rotation_world"]),
               left=dict(use_measured=True,express="world",delta_m=(base[:3,:3]@[-.010,.032,.012]).tolist()))
        records.clear()
        try:
            out=evaluate([step])
            reports.append(dict(item,issues=out["issues"],single=out["feasible"]))
        except ValueError as exc:
            reports.append(dict(item,error=str(exc)[:100]))
    old=score(ws,base,H,raw,mask,baseline[:1],monotonic()+.5)
    return dict(frame=note["frame"],mask_measured=int(mask.sum()),first=old,initial=len(bank),
         ranked=len(by_image),support_time_s=cost,results=reports,total_s=monotonic()-t,
         motion_authorized=False,physics_steps=0,robot_output=False)
