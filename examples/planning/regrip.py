"""Necessary geometric test for a wrist reset without slipping a chosen pad.

This filters impossible fixed-contact requests. No commands or approval tokens
are generated. A point inside the pad projection can still be unreachable.
"""
from math import isfinite

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from rsi_agent_hand.common import frame, require


def fixed_anchor_screen(hand, candidate, *, return_deg, digits, increment_deg=.25):
    """Rotate the wrist back by return_deg about fixed object Z at constant height.

    For a pad attached through two parallel hinge axes, its entire projection
    onto the proximal hinge axis is invariant under both rotations. The test
    admits any material point on that pad, not just the pad centre.
    """
    require(type(return_deg) in (int,float) and isfinite(return_deg) and 0<return_deg<=180,
            "invalid_reverse_sweep")
    require(type(increment_deg) in (int,float) and .05<=increment_deg<=5, "invalid_grid")
    require(isinstance(digits,(list,tuple)) and digits and all(isinstance(d,str) for d in digits)
            and len(set(digits))==len(digits),"invalid_anchors")
    require(hand.side==candidate["side"] and
            candidate["profile_sha256"]==hand.spec["profile_sha256"] and
            candidate["model_sha256"]==hand.spec["model_sha256"],"unbound_hand_model")
    pose=candidate["grasp"][-1]
    palm=frame(pose)
    m=hand.model
    state=mj.MjData(m)
    state.qpos[:]=hand.profile.expand(hand.profile.vector(pose["joints_rad"]))
    mj.mj_kinematics(m,state)
    steps=np.r_[np.arange(0, return_deg, increment_deg),return_deg]
    rotation=Rotation.from_euler("Z",steps,degrees=True)
    bounds={}
    for digit in digits:
        found=[r for r in candidate["contacts"] if r["digit"]==digit]
        require(len(found)==1,"ambiguous_or_missing_anchor")
        contact=found[0]
        i=hand.index[contact["link"]]
        body=m.geom_bodyid[i]
        chain=[j for link in hand.ancestors(body)
               for j in range(m.body_jntadr[link],m.body_jntadr[link]+m.body_jntnum[link])]
        if (len(chain)!=2 or any(m.jnt_type[j]!=mj.mjtJoint.mjJNT_HINGE for j in chain)
                or np.linalg.norm(np.cross(*state.xaxis[chain]))>1e-12):
            bounds[digit]={"status":"unknown_axis_geometry"}
            continue
        axis=state.xaxis[chain[-1]]
        mesh=hand.meshes[i]@state.xmat[body].reshape(3,3).T+state.xpos[body]
        values=mesh@axis
        target=rotation.apply(contact["point_object_m"])
        mapped=(target-palm[:3,3])@palm[:3,:3]@axis
        tol=contact["tolerance_m"]
        require(isfinite(tol) and tol>=0, "invalid_tolerance")
        gap=np.maximum(0.,np.maximum(mapped-values.max(),values.min()-mapped))
        require(gap[0]<=tol+1e-9,"starting_anchor_outside_pad")
        blocked=np.flatnonzero(gap>tol+1e-9)
        first=int(blocked[0]) if len(blocked) else None
        bounds[digit]={
            "status":"excluded" if first is not None else "not_excluded",
            "first_excluded_sample_deg":float(steps[first]) if first is not None else None,
            "prior_sample_deg":float(steps[first-1]) if first is not None else None,
            "tolerance_mm":1000*tol,
            "projected_width_mm":1000*float(np.ptp(values)),
            "end_distance_lower_mm":1000*float(gap[-1]),
            "end_excess_lower_mm":1000*max(0.,float(gap[-1])-tol)}
    return {"scope":"constant_height_concentric_reverse_yaw_fixed_contact",
            "return_deg":return_deg,"increment_deg":increment_deg,"anchors":bounds,
            "motion_authorized":False,"physics_steps":0}


def audit(root):
    from rsi_agent_hand.common import digest
    from rsi_agent_hand.hand import Hand
    import json
    run=root/"exports/AgentHand-P3-v1/challenge"
    candidate_id=json.loads((run/"selection.json").read_bytes())["right"]["id"]
    item=json.loads((run/"provider-archive"/(candidate_id+".json")).read_bytes())
    c=item["candidate"]
    require(c["id"]==candidate_id=="agent_hand-"+digest({k:v for k,v in c.items() if k!="id"})
            and c["request_sha256"]==digest(item["request"]),"changed_candidate")
    h=Hand(root/"data/validation/agent-hand-20261215/hands","right")
    result=fixed_anchor_screen(h,c,return_deg=98.,digits=["thumb","index","middle"])
    require(all(result["anchors"][k]["status"]=="excluded" for k in ("index","middle")),
            "unexpected fixed-anchor projection")
    return dict(result, candidate_id=candidate_id)

