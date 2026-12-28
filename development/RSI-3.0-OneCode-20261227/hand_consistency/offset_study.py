"""Counterfactual wrist plans from one sealed candidate and associated surface."""
from copy import deepcopy
import numpy as np
from .support_offset import proposal
from .nominal import solve,traces
from .angles import limits


def run(root,allow,oven):
    screen,d,note,engine,raw,action,evaluate=solve(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    from rsi_oven2.entry_geometry import HandCloud
    from rsi_agent_hand.common import frame
    p=screen.p
    ws=p.workspace
    reg=p.registrations["cup"]
    patch=d["patch"]
    offer=proposal(reg,patch,ws.visibility.sensor[:3,3])
    if not offer:return dict(note,proposal=None)
    trace=[]
    traces(screen,trace)
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    cloud=HandCloud(engine.hands["right"],ws)
    tip=raw["squeeze"][-1]
    goal=np.asarray(reg["world_T_object"])@frame(tip)
    shape=cloud.points(engine.hands["right"].profile.vector(tip["joints_rad"]))@goal[:3,:3].T+goal[:3,3]
    observations=[]
    for alpha in (0.,.5,.75,1.):
        rows=deepcopy(action)
        delta=alpha*np.array(offer["delta_m"])
        for part in rows:
            spec=part.get("right")
            if spec and spec.get("candidate"):
                if spec.get("express","world")!="world":raise ValueError("unequal wrist offset")
                spec["delta_m"]=(np.array(spec.get("delta_m",[0.,0.,0.]))+delta).tolist()
                spec["express"]="world"
        trace.clear()
        result=dict(portion=alpha,delta=delta.tolist(),risk=limits(ws,ws.visibility,shape+delta,"right",mask))
        try:
            out=evaluate(rows)
            result.update(issues=out["issues"],hits=out["hits"],feasible=out["feasible"],
                          visibility=out["visibility"],tilt=out["tilt_margin_deg"])
            hand=[row for row in trace if row["side"]=="right" and row["link"]=="hand"]
            last=hand[-1]["boxes"]
            result["sampled_terminal"]=[dict(i=int(i),**limits(ws,ws.visibility,last[i],"right",mask))
                        for i in np.linspace(0,len(last)-1,7,dtype=int)]
        except (RuntimeError,KeyError,ValueError) as exc:
            result["failure"]=str(exc)
        observations.append(result)
    return dict(note,proposal=offer,hypotheses=observations,scope="wrist_offset_preview_only_not_the_signed_grasp")
