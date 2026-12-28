"""Short axial alternatives from current contact geometry, with full revalidation.

A parent's ID certifies only that parent. All modified contacts, approach
samples, preload, kinematics, load envelope and timing are recomputed. Bounds
are necessary conditions and never represent visibility or command authority.
"""
from __future__ import annotations

import math
from time import monotonic
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation


def rotated(center,theta,t):
    r=Rotation.from_rotvec([0.,0.,theta]).as_matrix()
    point=np.eye(4)
    point[:3,:3]=r@t[:3,:3]
    point[:3,3]=center+r@(t[:3,3]-center)
    return point


def fit(point,origin,path,shoulder,upper,fore,mount,base,palm):
    from rsi_oven2.palm_geometry import arm_geometry,pose_advice
    turn=math.degrees(Rotation.from_matrix((origin@point)[:3,:3]@palm[:3,:3].T).magnitude())
    room=[]
    flags=set()
    for world in [origin,*path]:
        actual=world@point
        wrist=(actual@np.linalg.inv(mount))[:3,3]
        room.append(float(upper+fore-np.linalg.norm(wrist-shoulder)))
        a=arm_geometry(dict(xyz=actual[:3,3],xyzw=Rotation.from_matrix(actual[:3,:3]).as_quat()),
                                shoulder,mount,upper,fore,base)
        flags.update(pose_advice(a)["flags"])
    return dict(wrist_turn_deg=turn,margins_m=room,minimum_m=min(room),flags=sorted(flags))


def variations(engine,request,scene,batch,angles,*,path,wrist_T_palm,upper,fore,base,palm,deadline,limit=8):
    from rsi_agent_hand.common import frame,Rejection
    from rsi_agent_hand.proposals import proposals
    from rsi_agent_hand.provider import duplicates
    from rsi_agent_hand.intent import normalized

    q=normalized(request,scene.binding,scene.surface.regions)
    if (scene.surface.kind!="lathe" or q["side"]!="right" or
            q["grasp_type"] not in ("tripod","tip_pinch","power_wrap") or
            scene.world[2,2]<.975 or q["contact_intent"].get("role")!="lift"):
        return [],{"inapplicable":1}
    old=batch.get("candidates") or []
    if not old:return [],{"no_parent":1}
    if not (1<=len(angles)<=32 and np.isfinite(angles).all() and np.max(abs(np.asarray(angles)))<=90.):
        raise ValueError("invalid rotation bank")
    source=engine.hands[q["side"]]
    live=scene.world
    obj_path=[np.asarray(t) for t in path]
    params=live,obj_path,np.asarray(scene.shoulder_world_m),upper,fore,np.asarray(wrist_T_palm),base,palm
    pool={r.offset_index:r for r in proposals(source,scene,q)}
    saved=[]
    counter=Counter()
    for degrees in angles:
        if monotonic()>=deadline or len(saved)>=limit:break
        for candidate in old:
            if monotonic()>=deadline or len(saved)>=limit:break
            engine.verify(candidate,scene.binding,request=q)
            point=candidate["grasp"][-1]
            prop=pool[candidate["evidence"]["start"]]
            t=frame(point)
            x=source.profile.vector(point["joints_rad"])
            target=rotated(scene.surface.center,math.radians(degrees),t)
            geometry=fit(target,*params)
            if geometry["flags"] or geometry["minimum_m"]<.001 or geometry["wrist_turn_deg"]>95.:
                counter["out_of_range"]+=1
                continue
            if any(np.linalg.norm(frame(k["grasp"][-1])[:3,3]-target[:3,3])<.004 for k in old+saved):
                counter["same_palm"]+=1
                continue
            info=dict(parent=candidate["id"],rotation_deg=float(degrees),start=prop.offset_index,
                      checks="current_request_contact_stages_load_and_full_profile",
                      surface_sha256=scene.surface.sha,fit="axial_transform_reverified",motion_authorized=False)
            try:
                payload=engine.kernel._candidate(source,scene,q,prop,target,x,info)
                if any(duplicates(payload,row) for row in old+saved):
                    counter["repeated"]+=1
                    continue
                early=fit(frame(payload["pregrasp"][-1]),*params)
                terminal=fit(frame(payload["squeeze"][-1]),*params)
                if any(t["flags"] for t in (early,terminal)):
                    counter["path_range"]+=1
                    continue
                payload["preview"]["wrist_range"]=dict(margins_m=geometry["margins_m"],
                        minimum_m=geometry["minimum_m"],pose_count=len(geometry["margins_m"]),
                        check="necessary_only",body_checked=False)
                payload["evidence"].update(parent_id=candidate["id"],solver_sha256=engine.pin,
                        reach_context=candidate["evidence"]["reach_context"],orientation=info)
                versioned=engine.archive.store(q,scene.binding,payload)
                engine.verify(versioned,scene.binding,request=q)
                if versioned["id"]==candidate["id"]:raise ValueError("unchanged candidate ID")
                saved.append(versioned)
                counter["new"]+=1
            except Rejection as error:
                if error.status!="no_solution":raise
                counter[error.reason]+=1
    counter["finished_before_deadline"]=int(monotonic()<deadline)
    return saved,dict(counter)
