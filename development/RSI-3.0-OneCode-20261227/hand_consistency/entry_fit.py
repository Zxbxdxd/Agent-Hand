"""Refit a registered open approach while keeping final fingers and pose fixed."""
from __future__ import annotations

from time import monotonic
import numpy as np


def candidates(geom,raw,source,current,reg,patch,shoulder,limits,ws,deadline,*,max_outputs=2):
    if patch is None or patch.get("id")!="visible_surface_"+reg["frame_id"]:
        return []
    if raw["binding"]["identity"]["frame_id"]!=reg["frame_id"] or raw["side"]!="right":
        raise ValueError("mismatched approach")
    hand=geom.HandCloud(source,ws)
    top=np.asarray(patch["normal_object"])
    size=float(np.max(np.ptp(reg["profile"]["bounds"],axis=0)))
    result=[]
    # Independent starts selected in the object's visible support frame.
    for rise,bias,tilt in ((.5,.5,0.),(.65,-.9,.15),(1.15,-.20,-.27),(.3,.93,.26),(.0,.0,0.)):
        if monotonic()>=deadline or len(result)>=max_outputs:break
        seed=geom.entry_seed(raw,dict(rise=rise,lateral=bias,turn=tilt),top,size)
        try:
            offer=geom.search(raw,source,current,reg,patch,shoulder,limits,deadline,
                         hand=hand,collision=ws._collision_pose(reg),seed=seed)
        except geom.Limit:
            break
        if offer is None: continue
        if any(np.linalg.norm(np.subtract(x["xyz"],offer["xyz"]))<.002 and
               abs(np.dot(x["xyzw"],offer["xyzw"]))>.9999 for x in result):continue
        result.append(dict(offer,seed=[rise,bias,tilt]))
    return result


def run(root,allow,oven):
    from .sensors import bind
    from .catalog import distinct
    from agent_hand_v2.review.recorded_scene import assess
    from agent_hand_v2.common import digest
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2 import entry_geometry as geom
    engine,requests,solutions=distinct(screen,d,provider,upper,fore,shoulders,root,allow,oven,limit=36)
    valid=sorted([x for x in solutions if x[0]['all_pass']],key=lambda x:max(x[0]['turn_deg']))
    start=monotonic()
    rows=[]
    ws=screen.p.workspace
    current=d["observation"]["robot"]["hands"]["right"]
    reg=d["observation"]["vision"]["registered"]["cup"]
    for rec,c in valid[:8]:
        if monotonic()>start+152:break
        source=engine.hands["right"]
        proposals=candidates(geom,c,source,current,reg,d["patch"],np.asarray(shoulders["right"]),
                            (upper,fore),ws,min(start+155,monotonic()+3.),max_outputs=2)
        for option in [None,*proposals]:
            spec=dict(candidate=c["id"],stage="pregrasp")
            if option is not None:spec.update(xyz=option["xyz"],xyzw=option["xyzw"])
            segments=[dict(seconds=1.36,right=spec),
                    dict(seconds=.88,settle_s=.28,right=dict(candidate=c["id"],stage="squeeze"))]
            row=dict(offer=rec["offer"],id=c["id"],turn_deg=max(rec["turn_deg"]),modified=option is not None,
                     seed=option and option["seed"],support=option and option["table_gap_m"],proposal=digest(spec))
            try:
                a=assess(screen,segments,engine,c,shoulders,upper,fore)
                row.update(result=a)
            except (ValueError,KeyError,ArithmeticError) as exc:
                row.update(error=str(exc))
            rows.append(row)
    return dict(frame=counts,queried=len(requests),candidates=len(valid),approaches=rows,
                elapsed_s=monotonic()-start,scope="approach checks only",physics_steps=0,motion_authorized=False)
