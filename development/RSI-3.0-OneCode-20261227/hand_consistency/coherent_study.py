from time import monotonic
import numpy as np
from .coherent import fit


def run(root,allow,oven):
    from .nominal import solve
    from copy import deepcopy
    screen,d,note,engine,c,action,evaluate=solve(root,allow,oven)
    from rsi_oven2 import entry_geometry as geom
    from agent_hand_v2.review.solver import arms
    from .transport import read
    p=screen.p
    ws=p.workspace
    reg=p.registrations["cup"]
    active=screen.robot
    shoulder=arms(dict(robot=active),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
    h=c["evidence"]["reach_context"]
    limit=(h["upper_m"],h["fore_m"])
    joint=engine.hands["right"]
    current=active["hands"]["right"]
    patch=d["patch"]
    normal=np.asarray(patch["normal_object"])
    extent=float(np.max(np.ptp(reg["profile"]["bounds"],axis=0)))
    hand=geom.HandCloud(joint,ws)
    samples=[]
    offset=action[-1]["right"].get("delta_m")
    if not offset:
        from .support_offset import proposal
        shift=proposal(reg,patch,ws.visibility.sensor[:3,3],limit=.009)
        if shift:offset=shift["delta_m"]
    if not offset:raise ValueError("no registered support offset")
    for a,b,t in ((.65,-.9,.15),(.50,.5,0.),(1.0,-.2,-.25),(.0,.0,0.),(.5,.95,-.10),(.25,-.7,.2)):
        seed=geom.entry_seed(c,dict(rise=a,lateral=b,turn=t),normal,extent)
        entry=dict(direction=[a,b,t])
        samples.append(entry)
        sol=fit(geom.search,c,reg,joint,current,patch,np.asarray(shoulder),limit,monotonic()+3.,
               hand,ws._collision_pose(reg),seed,offset)
        if sol is None:
            entry["status"]="no_entry"
            continue
        rows=deepcopy(action)
        rows[0]["right"].update(xyz=sol["xyz"],xyzw=sol["xyzw"])
        for row in rows:
            row["right"].update(express="world",delta_m=offset)
        out=evaluate(rows)
        entry.update(status="nominal_preview",support=sol["table_gap_m"],issues=out["issues"],hits=out["hits"],
                     wrist=out["wrist_mm"],clearance=out["clearance_mm"],tilt=out["tilt_margin_deg"])
    return dict(note,geometric_variants=samples,scope="counterfactual_open_hand_only",can_execute=False)
