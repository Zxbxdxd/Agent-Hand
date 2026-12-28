"""Robot-only alternative proposals at the exact archived pregrasp origin."""
from time import monotonic
import numpy as np
from .nominal import solve,traces
from .lead_options import options
from .lead_curve import choices,plan
from .transport import read
from agent_hand_v2.review.solver import arms


def run(root,allow,oven,*,policy=False):
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    ws=screen.p.workspace
    robot=screen.robot
    shoulder=arms(dict(robot=robot),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
    H=np.asarray(robot["hands"]["right"]["fk"])
    base=np.asarray(robot["base_T"])
    records=[]
    traces(screen,records)
    status=evaluate(original)
    hand=[z for z in records if z["side"]=="right" and z["link"]=="hand"]
    ws.ik.poses(ws.start)
    initial=ws.sample(ws.ik.scratch)
    idx=ws.groups["right","hand"]
    entry=initial.copy()
    closing=initial.copy()
    entry[idx]=hand[0]["boxes"][-1]
    closing[idx]=hand[-1]["boxes"][-1]
    hint=options(ws,screen.p,(initial,entry,closing,base,H),c["id"])
    if not hint:return dict(frame=note["frame"],reason="ineligible",physics_steps=0,motion_authorized=False)
    t=monotonic()
    if policy:
        from .lead_curve import select
        from .lead_options import options as new_turn
        bends=select(ws,base,H,initial,shoulder,hint["choices"],deadline=t+.56-hint["computed_ms"]*.001)
    else:bends=choices(ws,base,H,initial,shoulder,hint["choices"],deadline=t+3.)
    spent=monotonic()-t
    rows=[]
    for item in bends[:16]:
        if monotonic()-t>130:break
        if policy and item.get("via"):
            proposal=plan(base,dict(item["via"],original=item))
        elif policy:
            proposal=[dict(seconds=1.46,settle_s=.40,right=dict(use_measured=True,express="world",
                    delta_m=(base[:3,:3]@item["delta"]).tolist(),rotvec=item["rotation_world"]))]
        else:proposal=plan(base,item)
        records.clear()
        try:
            resp=evaluate(proposal)
            item.update(preview={k:resp[k] for k in ("feasible","issues","hits","motion_type","wrist_mm")})
        except (ArithmeticError,KeyError,RuntimeError,ValueError) as exc:
            item.update(error=str(exc))
        rows.append(item)
    return dict(frame=note["frame"],scope="two_empty_steps_only",earlier=status["issues"],hints=len(hint["choices"]),
             total=len(bends),cost_ms=spent*1000,elapsed_s=monotonic()-t,results=rows,
             motion_authorized=False,physics_steps=0,robot_output=False)


def reviewed(root,allow,oven):return run(root,allow,oven,policy=True)
