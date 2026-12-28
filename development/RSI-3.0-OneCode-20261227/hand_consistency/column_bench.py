"""Unloaded single-frame candidate access experiment; no request can be dispatched."""
from time import monotonic
from .lead_rank import score
from .column_route import bank
from .nominal import solve,traces
from .transport import read
from agent_hand_v2.review.solver import arms
from scipy.spatial.transform import Rotation
import numpy as np


def run(root,allow,oven):
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    p=screen.p
    ws=p.workspace
    robot=screen.robot
    shoulder=arms(dict(robot=robot),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
    H=np.asarray(robot["hands"]["right"]["fk"])
    base=np.asarray(robot["base_T"])
    trail=[]
    traces(screen,trail)
    nominal=evaluate(original)
    hand=[z for z in trail if z["side"]=="right" and z["link"]=="hand"]
    ws.ik.poses(ws.start)
    initial=ws.sample(ws.ik.scratch)
    t=monotonic()
    poses=bank(ws,base,H,shoulder,hand[0]["boxes"][0],hand[0]["boxes"][-1],hand[-1]["boxes"][-1],deadline=t+3.)
    state=p.records()
    valid=[]
    for item in poses:
        step=base[:3,:3]@item["delta"]
        margin=.11
        for f in (.25,.5,.75,1.):
            direction=Rotation.from_rotvec(np.asarray(item["rotation_world"])*f)*Rotation.from_matrix(H[:3,:3])
            result=p.arm_advice("right",dict(xyz=H[:3,3]+f*step,xyzw=direction.as_quat()),state)
            if result["flags"]:break
            margin=min(margin,.11-abs(result["straight_wrist_error_m"]))
        else:
            if margin>.001:valid.append(dict(item,arm_margin_m=margin))
        if len(valid)>=70:break
    choices=score(ws,base,H,initial,valid,t+5.)
    rank_s=monotonic()-t
    out=[]
    for item in choices[:16]:
        if monotonic()-t>115:break
        request=[dict(seconds=1.56,settle_s=.34,right=dict(use_measured=True,express="world",
            delta_m=(base[:3,:3]@item["delta"]).tolist(),rotvec=item["rotation_world"]))]
        trail.clear()
        try:
            answer=evaluate(request)
            item.update(preview={k:answer[k]for k in ("feasible","issues","motion_type","hits","wrist_mm")})
        except (ValueError,ArithmeticError,RuntimeError) as exc:item.update(error=str(exc)[:130])
        out.append(item)
    return dict(frame=note["frame"],options=len(poses),ranked=len(choices),results=out,
           rank_s=rank_s,elapsed_s=monotonic()-t,original_issues=nominal["issues"],
           scope="geometric_empty_position",motion_authorized=False,physics_steps=0,robot_output=False)
