"""Necessary-only sensitivity to a proposed shoulder displacement.

Use one archived exposure to derive reference axes. No new observations, scene
queries, executable grasps, kinematic claims or nominal body approvals.
"""
from copy import deepcopy
from time import monotonic
from collections import Counter
import numpy as np

from agent_hand_v2.common import check,pose
from .sensors import bind
from .catalog import distinct


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,observed=bind(root,allow,oven)
    base=pose(d["observation"]["robot"]["base_T"])
    origin=pose(d["observation"]["vision"]["registered"]["cup"]["world_T_object"])[:3,3]
    x=base[:3,0].copy()
    x[2]=0.
    x=x/np.linalg.norm(x)
    y=np.cross([0.,0.,1.],x)
    up=np.array([0.,0.,1.])
    began=monotonic()
    result=[]
    # Single-factor changes first. Only the offline problem's proposed arm origin
    # is different; the wrist calibration, frame and object are untouched.
    for i,offset in enumerate(((0,0,0),(.034,0,0),(.070,0,0),(.105,0,0),(.135,0,0),(.157,0,0),
                         (.102,.050,0),(.102,-.050,0),(.102,0,-.025),(.120,-.030,-.030))):
        if monotonic()>began+187.:break
        hypothesis=deepcopy(observed)
        proposal=np.array(observed["right"])+np.array(offset)@np.array([x,y,up])
        hypothesis["right"]=proposal.tolist()
        engine,rows,all_solutions=distinct(screen,d,provider,upper,fore,hypothesis,root/f"posture{i}",
                                      allow,oven,limit=18,subset=(0,1,2,3,5,8,11,13,14,16,18,24,26))
        valid=[m for m,c in all_solutions if m["all_pass"]]
        ordered=sorted(valid,key=lambda x:max(x["turn_deg"]))
        reasons=Counter()
        for r in rows:reasons.update(r.get("rejections") or {})
        result.append(dict(offset_m=offset,shoulder_distance_m=float(np.linalg.norm(proposal-origin)),
              queries=len(rows),distinct=len(all_solutions),rejected=reasons,admissible_reach=len(valid),
              under_70_deg=sum(max(r["turn_deg"])<70. for r in valid),
              suggestions=[dict(proposal=rows[r["offer"]]["request"],angle=max(r["turn_deg"]),
                         wrist=r["goal"],approach=r["stages"][0],lift=r["stages"][-1])
                         for r in ordered[:2]]))
    return dict(frame=counts,screen="hypothesis_only",evaluation=result,
               elapsed_s=monotonic()-began,motion_authorized=False,robot_output=False,physics_steps=0)
