"""New whole-command hypotheses on a single closed and bound public frame.

The first part remains subject to complete optical coverage. Later checks
do not use opening anchors. None of these proposals is executable.
"""
from copy import deepcopy
from time import monotonic
import numpy as np
from .nominal import solve,traces
from .geometry_projection import vertices
from . import geometry_projection
from .columns import opening_grid
from .origin_motion import classify
from .block_bounds import certify


def headings(H,eye,lengths=(.07,.076,.083)):
    a=eye-H[:3,3]
    b=-H[:3,0]
    for title,v in (("lens",a),("normal",b),("toward_thumb",b+.14*H[:3,1]),
                     ("toward_tip",b+.14*H[:3,2])):
        if v@a<=0:continue
        for length in lengths:
            yield title,length,length*v/np.linalg.norm(v)


def run(root,allow,oven,*,compact=False):
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    from rsi_oven2.palm_geometry import _box_axes
    ws=screen.p.workspace
    v=ws.visibility
    t=monotonic()
    motion=[]
    traces(screen,motion)
    H=np.array(screen.robot["hands"]["right"]["fk"])
    basis=np.array(screen.robot["base_T"])[:3,:3]
    if compact:
        from .compact_entry import choose
        from .transport import read
        from rsi_oven2 import entry_geometry as geom
        from agent_hand_v2.review.solver import arms
        state=screen.robot
        reg=screen.p.registrations["cup"]
        shoulder=arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
        lens=c["evidence"]["reach_context"]
        hand=engine.hands["right"]
        seed=geom.entry_seed(c,dict(rise=.65,lateral=-.9,turn=.15),np.array(d["patch"]["normal_object"]),
                     float(np.max(np.ptp(reg["profile"]["bounds"],0))))
        offset=np.asarray(original[-1]["right"]["delta_m"])
        fit=choose(geom.search,c,reg,hand,state["hands"]["right"],d["patch"],np.asarray(shoulder),
            (lens["upper_m"],lens["fore_m"]),monotonic()+2.,geom.HandCloud(hand,ws),ws._collision_pose(reg),
            seed,offset,ws)
        if not fit:raise ValueError("no original geometric solution")
        original[0]["seconds"]=1.36
        original[0]["right"].update(xyz=fit["xyz"],xyzw=fit["xyzw"],express="world",delta_m=offset.tolist())
    result=[]
    for way,size,step in headings(H,v.sensor[:3,3]):
        if monotonic()>t+163:break
        r=dict(direction=way,distance_m=size,local_m=(basis.T@step).tolist(),motion_authorized=False)
        result.append(r)
        front=dict(seconds=1.15,right=dict(use_measured=True,express="world",delta_m=step.tolist()))
        motion.clear()
        try:
            out=evaluate([front,*deepcopy(original)])
        except (ValueError,KeyError,ArithmeticError,RuntimeError) as e:
            r["failure"]=str(e)[:210]
            continue
        r.update(issues=out["issues"],clearance=out["hits"],original_feasible=out["feasible"],
            role=out.get("motion_type"),samples=note["observed_samples"])
        hands=[s for s in motion if s["link"]=="hand" and s["side"]=="right"]
        if len(hands)!=3:raise ValueError("expected entire route")
        start=hands[0]["boxes"]
        from .occupied_interval import certify as verify
        first=verify(ws,v,"right",start,hands[0]["margin"],start[0],
                     projection=geometry_projection,axis=_box_axes,deadline=monotonic()+2.25)
        r["first_proof"]=first
        old=opening_grid(v,start[0])
        r["endpoints"]=[]
        for k in (0,len(start)//2,len(start)-1):
            hulls=[vertices(ws,"right",i,b) for i,b in enumerate(start[k])]
            a=classify(v,hulls,old)
            r["endpoints"].append(dict(tick=k,blocked=a["blocked"],outside_opening=a["outside_opening"],
                                       counts=a["counts"]))
        r["later"]=[]
        for s in hands[1:]:
            proof=certify(ws,v,"right",s["boxes"],s["margin"],projection=geometry_projection,
                          axis=_box_axes,deadline=min(monotonic()+4,t+184))
            r["later"].append({k:v for k,v in proof.items() if k!="groups"})
    return dict(compact=compact,scope="single frozen exposure, whole original bimanual preview; first knots diagnostic only",
                candidates=result,original_id=c["id"],matched=note["matched_id"],frame=note["frame"],
                elapsed_s=monotonic()-t,physics_steps=0,robot_output=False,
                motion_authorized=False,additional_exposures=0)

def compressed(root,allow,oven):return run(root,allow,oven,compact=True)
