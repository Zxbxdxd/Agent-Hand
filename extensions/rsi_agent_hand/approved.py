"""Five-point encoding of an approved planted whole-body plan.

Used only in a release built with build_five.py. Every row holds an active
wrist target, the other four planned link positions at its path knot, the
active six-drive target and its duration. No user command can select a
different grasp after this conversion. No online model is run inside here.
"""
from copy import deepcopy
import numpy as np

from .common import canonical,digest,require,seal,rigid


def path_id(path):
    # Runtime performance counters are intentionally not part of geometry.
    return digest({k:path[k] for k in ("names","q","phase","waypoint_indices",
         "approach_index","high_index","lower_index")})


def geometry(session,c,clearance):
    from rsi_metatron.grounded_grasp_preview import solution
    from rsi_metatron.over_edge import waypoints
    a=waypoints(session,c,rigid(c["binding"]["world_T_object"]),clearance,1.)
    out=solution(session,c,a)
    require(out.get("feasible") and out.get("path"),"no_grounded_frame_solution","no_solution")
    return a,out["path"]


def project(session,c,what):
    """Project the selected arm and trunk trajectory without reading free object joints."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from rsi_metatron.agent_five import POINTS
    from rsi_metatron.grounded_grasp_preview import grounded_request
    from rsi_sonic.binding import handbase_to_wrist
    require(grounded_request(**{k:v for k,v in what.items() if k in
            ("support_mode","body_positions_world_m","support_assistance","idle_hand")}),
            "planted_natural_only","invalid_request")
    side=c["side"]
    wrist=side+"_wrist_yaw_link"
    idle=("left" if side=="right" else "right")+"_wrist_yaw_link"
    model=session.model
    data=mj.MjData(model)
    points,path=geometry(session,c,what["clearance_m"])
    pelvis=model.body("robot_1/pelvis").id
    first=int(model.jnt_qposadr[model.body_jntadr[pelvis]])
    names=path["names"]
    require(all(k.startswith("robot_1/") for k in names),"foreign_plan_joint","source_mismatch")
    ids=[model.joint(k).id for k in names]
    cols=np.r_[first:first+7,model.jnt_qposadr[ids]]
    bodies={key:model.body("robot_1/"+key).id for key in POINTS}
    knot=path["waypoint_indices"]
    require(len(knot)==len(points) and 0<len(points)<=256,"frame_count","source_mismatch")
    frames=[];phases=[]
    for at,item in zip(knot,points):
        data.qpos[cols]=path["q"][at]
        mj.mj_kinematics(model,data)
        pts={k:data.xpos[i].tolist() for k,i in bodies.items()}
        w=handbase_to_wrist(item["world_T_hand"],session.runtime["mounts"][side])
        pts[wrist]=w[:3,3].tolist()
        rotations={wrist:Rotation.from_matrix(w[:3,:3]).as_quat().tolist(),
                   idle:Rotation.from_matrix(data.xmat[bodies[idle]].reshape(3,3)).as_quat().tolist()}
        frames.append(dict(points_world_m=pts,wrist_orientations_xyzw=rotations,
            duration_s=float(item["duration_s"]),fingers={side:dict(item["joints_rad"])}))
        phases.append(dict(phase=item["phase"],contact=bool(item["contact_phase"]),knot=int(at)))
    return frames,phases,path_id(path),points


def issue(session,c,what,preview=None):
    from .bridge import grip_snapshot
    session._agent_hand.archive.check_permit(c,*grip_snapshot(session),what)
    frames,phases,plan,_=project(session,c,what)
    token=digest(frames)
    record=dict(candidate_id=c["id"],action=deepcopy(what),phases=phases,side=c["side"],
                plan=plan,mode="approved_planted_five/1")
    previous=session.agent_hand_frames.get(token)
    require(not previous or previous==record,"ambiguous_frame_source","source_mismatch")
    session.agent_hand_frames[token]=record
    if preview is not None:
        preview["frame_plan"]=dict(source="approved_planted_five/1",path_sha256=plan,
                stages=phases,frame_sha256=token,active_side=c["side"],
                measured=False,targets="active wrist and fingers. Other four are path-knot references.")
    return dict(frames=frames)


def assert_rows(expected,offered,plan,record):
    require(plan==record["plan"] and canonical(expected)==canonical(offered),
            "planted_frames_or_path_changed","stale_preview")


def unpack(points,frames,side):
    """Use the submitted finger and timing fields. Do not round-trip transforms.

    The active wrist quaternion is the projection of the bound hand rotation.
    A second quaternion/matrix conversion would alter the original IK digest.
    """
    require(len(points)==len(frames) and points,"invalid_frame_sequence","source_mismatch")
    result=[]
    for point,frame in zip(points,frames):
        exact=frame["fingers"]
        require(canonical(exact)==canonical({side:point["joints_rad"]})
                and frame["duration_s"]==point["duration_s"],"changed_finger_row","source_mismatch")
        result.append(dict(point,duration_s=frame["duration_s"],joints_rad=dict(exact[side])))
    return result


def approved_targets(session,c,points):
    packet=getattr(session,"_approved_five",None)
    require(packet and packet["candidate"]==c["id"] and not packet["read"],
            "missing_explicit_frames","source_mismatch")
    consumed=unpack(points,packet["frames"],c["side"])
    for a,b in zip(consumed,packet["points"]):
        require(a["phase"]==b["phase"] and np.array_equal(a["world_T_hand"],b["world_T_hand"]),
                "wrong_frame_transform","stale_preview")
    packet["read"]=True
    return consumed


def approved_path(session,path):
    packet=getattr(session,"_approved_five",None)
    require(packet and packet["read"] and path_id(path)==packet["plan"],
            "planted_trajectory_changed","stale_preview")
    packet["tracking"]=True


def run(session,args,execute):
    from .submission import resolve
    key,record,c,commands=resolve(session,args)
    frames,phases,plan,points=project(session,c,record["action"])
    assert_rows(frames,args["frames"],plan,record)
    require(record["phases"]==phases,"changed_frame_phase","source_mismatch")
    side=c["side"]
    unpack(points,args["frames"],side)
    common=dict(frames_sha256=key,path_sha256=plan,controller="approved_planted_five/1",
                selected_id=c["id"],grasp_provider="agent_hand")
    if args.get("dry_run"):
        return dict(**common,completed=True,status="reference_constructed",physics_advanced=False,
                   frames=commands,stages=phases)
    require(not getattr(session,"_approved_five",None) and not session.stopped_reason
            and not session.robot.recovering,"controller_busy","stale_preview")
    t=float(session.data.time)
    record_out=dict(**common,time_s=t,candidate_id=c["id"],order=session.synthesis_status.get("rank"),
            intent_sha256=c["request_sha256"],submitted=deepcopy(args),
            compiled={p:c[p] for p in ("pregrasp","grasp","squeeze")},phases=phases)
    seal(session.output/"hand-audit"/("selected-"+digest(record_out)+".json"),canonical(record_out))
    session.agent_hand_frames.pop(key)
    packet=dict(plan=plan,frames=deepcopy(args["frames"]),points=points,candidate=c["id"],
                read=False,tracking=False)
    session._approved_five=packet
    try:
        # Route only the approved packet through MAIN's shared skill lifecycle
        # (entry, support, tracking, squeeze observation and two-hand binding).
        # Both adapters in the staged worker require this packet before a tick.
        request=dict(candidate_id=c["id"],side=side,observation_id=c["binding"]["observation_id"],
                     approach_clearance_m=record["action"]["clearance_m"])
        result=execute("grasp_object",request)
        advanced=float(session.data.time)>t
        require(not (advanced or result.get("completed")) or
                (packet["read"] and packet["tracking"]),"missing_endpoint_check","source_mismatch")
        result.update(common,physics_advanced=advanced,frame_checks=dict(
                packet_converted=packet["read"],plan_verified=packet["tracking"],count=len(frames)))
        if result.get("contact_established") is False:
            from .bridge import miss_record
            session.agent_hand_misses[side]=miss_record(session,c)
            result["continuation"]=dict(lift_allowed=False,reason="missing_required_contacts")
        elif result.get("contact_established"):session.agent_hand_misses.pop(side,None)
        return result
    finally:
        del session._approved_five
