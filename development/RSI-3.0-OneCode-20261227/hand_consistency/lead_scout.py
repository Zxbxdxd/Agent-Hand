"""Screen a substantial approach posture that aligns actual palm and target grip.

The current candidate is used only for a relative orientation objective. A
valid observed state change, new registration and new grasp are required before
any subsequent contact. This module cannot dispatch a reference.
"""
from time import monotonic
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from .nominal import solve,traces
from .view_direction import footprint,risk


from .lead_options import proposals


def run(root,allow,oven,*,reviewed=False,proposed=False,grade=False,pair=False,decompose=False,elbow=False,spread=False,other=None,expanded=False,bends=False,central=False):
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    from rsi_agent_hand.common import frame
    ws=screen.p.workspace
    state=screen.robot
    H=np.asarray(state["hands"]["right"]["fk"])
    base=np.asarray(state["base_T"])
    goal=np.array(c["binding"]["world_T_object"])@frame(c["squeeze"][-1])
    records=[]
    traces(screen,records)
    raw=evaluate(original)
    track=[r for r in records if r["link"]=="hand" and r["side"]=="right"]
    if len(track)!=2:raise ValueError("unexpected entry")
    t=monotonic()
    options=proposals(ws,base,H,goal,track[0]["boxes"][0],track[0]["boxes"][-1],
                 track[-1]["boxes"][-1],t+3.0)
    if decompose:
        from .axis_fit import reorient
        ws.ik.poses(ws.start)
        raw_cloud=ws.sample(ws.ik.scratch)
        via=raw_cloud.copy()
        end=raw_cloud.copy()
        via[ws.groups["right","hand"]]=track[0]["boxes"][-1]
        end[ws.groups["right","hand"]]=track[-1]["boxes"][-1]
        if expanded:
            from .axis_bank import enumerate_moves
            options=enumerate_moves(base,H)
            if central:
                from .axis_bank import toward_center
                options=toward_center(base,H)
        options=reorient(ws,base,H,goal,raw_cloud,via,end,options,deadline=monotonic()+1.)
    total=len(options)
    if reviewed:
        from .transport import read
        from agent_hand_v2.review.solver import arms
        from rsi_oven2.palm_geometry import arm_geometry,pose_advice
        origin=arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
        span=c["evidence"]["reach_context"]
        mount=screen.mounts["right"]
        def valid(z):
            step=base[:3,:3]@z["delta"]
            if (H[:3,3]-origin+step)@step>0.:return False
            margin=.11
            for f in (.25,.5,.75,1.):
                axes=Rotation.from_rotvec(f*np.array(z["rotation_world"]))*Rotation.from_matrix(H[:3,:3])
                fit=arm_geometry(dict(xyz=H[:3,3]+f*step,xyzw=axes.as_quat()),origin,mount,
                                  span["upper_m"],span["fore_m"],base)
                if pose_advice(fit)["flags"]:return False
                margin=min(.11-abs(fit["straight_wrist_error_m"]),margin)
            z.update(arm_reserve_m=margin)
            return True
        options=[z for z in options if valid(z)]
    if grade:
        from .lead_rank import score
        ws.ik.poses(ws.start)
        raw_cloud=ws.sample(ws.ik.scratch)
        subset=[x for x in options if x["image_margin"]>=7. and x["arm_reserve_m"]>.001
               and abs(np.asarray(x["rotation_world"])@base[:3,2])<=.46]
        if spread:
            ordered=[]
            bank={}
            for row in subset:
                bank.setdefault(tuple(row["delta"]),[]).append(row)
            for position in bank.values():
                aim=[.44,-.1,0.]if position[0]["task_rotation"][0]>0 else[-.34,-.08,.08]
                position.sort(key=lambda x:np.linalg.norm(np.array(x["task_rotation"])-aim))
            for h in range(10):
                for values in bank.values():
                    if h<len(values):ordered.append(values[h])
            subset=ordered
        options=score(ws,base,H,raw_cloud,subset[:40],monotonic()+1.)
    rank_s=monotonic()-t
    hint=None
    if proposed:
        from .lead_options import options as aligned
        ws.ik.poses(ws.start)
        measured=ws.sample(ws.ik.scratch)
        idx=ws.groups["right","hand"]
        entry=measured.copy()
        closing=measured.copy()
        entry[idx]=track[0]["boxes"][-1]
        closing[idx]=track[-1]["boxes"][-1]
        hint=aligned(ws,screen.p,(measured,entry,closing,base,H),c["id"])
        options=hint["choices"] if hint else []
    rows=[]
    if other:
        candidates=[]
        chosen=set()
        for item in options:
            if tuple(item["delta"]) in chosen:continue
            if item["delta"][1]<.049:continue
            chosen.add(tuple(item["delta"]))
            for vector in other:candidates.append(dict(item,opposite=vector))
            if len(chosen)>=5:break
        options=candidates
    if bends:
        from .lead_curve import choices
        alternatives=choices(ws,base,H,raw_cloud,np.asarray(origin),options,deadline=monotonic()+5.,cap=24)
        options=[]
        seen=set()
        for edge in alternatives:
            if not any(edge["relative_mm"]):continue
            k=(tuple(edge["original"]["delta"]),tuple(edge["relative_mm"]))
            if k in seen:continue
            seen.add(k)
            options.append(dict(edge["original"],via={k:v for k,v in edge.items() if k!="original"}))
    for offer in options[:36 if elbow else 22]:
        if monotonic()-t>136.:break
        step=base[:3,:3]@offer["delta"]
        plan=[dict(seconds=1.46,settle_s=.40,right=dict(use_measured=True,express="world",
                   delta_m=step.tolist(),rotvec=offer["rotation_world"]))]
        if elbow:plan[0]["seconds"]=1.90
        if other and offer.get("opposite") is not None:
            plan[0]["left"]=dict(use_measured=True,express="world",delta_m=(base[:3,:3]@offer["opposite"]).tolist())
        if pair:
            plan[0]["left"]=dict(use_measured=True,express="world",delta_m=(base[:3,:3]@([-.022,.032,.012]if spread else [-.01,.032,.012])).tolist())
        if bends:
            from .lead_curve import plan as proxy
            plan=proxy(base,dict(offer["via"],original=offer))
            left=base[:3,:3]@[-.022,.032,.012]
            plan[0]["left"]=dict(use_measured=True,express="world",delta_m=(.47*left).tolist())
            plan[1]["left"]=dict(express="world",delta_m=(.53*left).tolist())
        records.clear()
        try:
            outcome=evaluate(plan)
            offer["preview"]={k:outcome[k] for k in ("feasible","motion_type","issues","hits","wrist_mm")}
            if elbow:
                from rsi_oven2.forearm_witness import prove
                from rsi_oven2 import palm_geometry as geom
                model=ws.ik.m
                preview_record=offer["preview"]
                offer["separation_checks"]=[]
                for hit in preview_record["hits"]:
                    if hit.get("link")!="forearm" or hit.get("obstacle")!="depth":continue
                    tr=next(s for s in records if s["side"]==hit["side"] and s["link"]=="forearm"
                            and s["segment"]==hit["segment"])
                    proof=prove(ws,geom,tr["side"],tr["boxes"],tr["states"],tr["pivot"])
                    offer["separation_checks"].append(dict(hit=hit,witness=proof,diagnostic_only=True))
                j=model.joint("robot_1/right_elbow_joint")
                if model.body_rootid[j.bodyid[0]]!=ws.ik.root:raise ValueError("unexpected joint")
                lo,hi=j.range
                q=next(s["states"]for s in records if s["side"]=="right" and s["link"]=="hand")
                e=q[:,int(j.qposadr[0])]
                room=np.minimum(e-lo,hi-e)
                offer["elbow"]=dict(minimum_rad=float(room.min()),index=int(room.argmin()),samples=len(e),
                    start_rad=float(room[0]),end_rad=float(room[-1]),estimated_only=True)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            offer["error"]=str(exc)[:100]
        rows.append(offer)
    return dict(frame=note["frame"],original_issues=raw["issues"],hint=hint,results=rows,options=len(options),total=total,
        current_turn_rad=float(Rotation.from_matrix(goal[:3,:3]@H[:3,:3].T).magnitude()),
        rank_s=rank_s,elapsed_s=monotonic()-t,scope="unloaded_orientation_change",physics_steps=0,
        motion_authorized=False,robot_output=False)


def arm(root,allow,oven):return run(root,allow,oven,reviewed=True)


def qualified(root,allow,oven):return run(root,allow,oven,proposed=True)


def grade(root,allow,oven):return run(root,allow,oven,reviewed=True,grade=True)


def dual(root,allow,oven):return run(root,allow,oven,reviewed=True,grade=True,pair=True)


def decomposed(root,allow,oven):return run(root,allow,oven,reviewed=True,grade=True,pair=True,decompose=True)

def late(root,allow,oven):
    return run(root,allow,oven,reviewed=True,grade=True,decompose=True)

def elbow_room(root,allow,oven):
    return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True)

def reduced(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in axis_fit.REDUCED)
        return elbow_room(root,allow,oven)
    finally:
        axis_fit.ANGLES=original

STEEP=[[0.39,-0.11,-0.045],[0.435,-0.105,-0.03],[0.415,-0.115,0.005],[0.41,-0.135,-0.08],[0.44,-0.1,0],[0.46,-0.105,0.04],[0.4,-0.085,-0.03],[0.44,-0.115,-0.025],[0.52,-0.11,0]]

def tilt(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in STEEP)
        return elbow_room(root,allow,oven)
    finally:
        axis_fit.ANGLES=original

def spread(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in STEEP)
        return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True,spread=True)
    finally:
        axis_fit.ANGLES=original

def both(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in STEEP)
        return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True,spread=True,
                other=[None,[-.01,.032,.012],[-.022,.032,.012],[-.024,.022,.025],
                       [-.019,.006,.016],[-.015,.021,.017]])
    finally:
        axis_fit.ANGLES=original

def reverse(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in axis_fit.BOTH)
        return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True,spread=True,pair=True)
    finally:
        axis_fit.ANGLES=original

def independent_axes(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in axis_fit.BOTH)
        return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True,
                      spread=True,pair=True,expanded=True)
    finally:
        axis_fit.ANGLES=original

def reverse_bend(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in axis_fit.BOTH)
        return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True,
                       spread=True,pair=True,expanded=True,bends=True)
    finally:
        axis_fit.ANGLES=original

def central(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in axis_fit.BOTH)
        return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True,
                   spread=True,pair=True,expanded=True,central=True)
    finally:
        axis_fit.ANGLES=original

def center_turn(root,allow,oven):
    from . import axis_fit
    original=axis_fit.ANGLES
    try:
        axis_fit.ANGLES=tuple(tuple(v)for v in axis_fit.CENTER)
        return run(root,allow,oven,reviewed=True,grade=True,decompose=True,elbow=True,
                   spread=True,pair=True,expanded=True,central=True)
    finally:
        axis_fit.ANGLES=original
