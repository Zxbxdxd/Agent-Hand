"""Source-bound, explicit five-point proposals for the optional AgentFive entry."""
from copy import deepcopy
from collections import deque

from .catalog import check_timing
from .common import canonical,digest,require,seal


def mode(runtime):
    value=runtime.get("agent_hand_submission","candidate")
    require(value in ("candidate","frames"),"unknown_submission_mode","invalid_deployment")
    if value=="frames":
        driver=runtime.get("agent_hand_frame_controller","agent_five")
        actuator={"agent_five":"metatron_only","standing_five":"coordinated_residual/1"}.get(driver)
        require(actuator and runtime.get("reference_backend")=="metatron" and runtime.get("body_actuation")==actuator,
                "five_point_controller_mismatch","invalid_deployment")
    return value


def api(tools):
    """Keep movement tools and the ordinary entry's supported place action."""
    frame=deepcopy(tools["move_hand"]["parameters"])
    keys=frame["properties"]
    for key in ("dry_run","side"):keys.pop(key,None)
    joint_map=dict(type="object",minProperties=6,maxProperties=6,additionalProperties=dict(type="number"))
    keys["fingers"]=dict(type="object",properties=dict(left=joint_map,right=joint_map),additionalProperties=False)
    q=tools["grasp_object"]
    p=q["parameters"]
    p["properties"]["frames"]=dict(type="array",items=frame,minItems=1,maxItems=256)
    p["properties"]["dry_run"]=dict(type="boolean")
    p["required"]=[]
    q["description"]=("Submit the exact frames issued by prepare_grasp or plan_grasp_approach as "
        "{frames:[...]}, optionally dry_run=true. No candidate_id-only execution. "
        "Use edit_grasp and preview again for modifications. Arrival and contact remain separate. "
        "An explicit place action keeps its ordinary format.")
    for k in ("prepare_grasp","synthesize_grasps","plan_grasp_approach"):
        tools[k]["description"]+=" This deployment requires grasp_object(frames=...) from an accepted preview."
    return tools


def offer(session,c,what,preview=None):
    """The caller chooses a complete digest-bound offer, without sending an extra ID."""
    from rsi_metatron.agent_five import candidate_frames
    from .bridge import grip_snapshot
    session._agent_hand.archive.check_permit(c,*grip_snapshot(session),what)
    moves,names=candidate_frames(session,c,what["clearance_m"])
    if session.runtime.get("agent_hand_frame_controller")=="standing_five":
        from .common import rigid
        diag=(preview or {}).get("diagnostics") or {}
        if diag.get("pelvis_goal_world_T") is not None:
            # Expose the planned base translation in each row before approval.
            # Only the exact submitted packet is subsequently executed.
            center=rigid(diag["pelvis_goal_world_T"])[:3,3].tolist()
            for move in moves:move["points_world_m"]["pelvis"]=list(center)
    frames=[]
    phases=[]
    previous=None
    side=c["side"]
    for f,k in zip(moves,names):
        fingers=f["fingers"]
        same=previous is not None and canonical(previous)==canonical(fingers)
        move=deepcopy(f)
        # Preserve the last finger reference while approaching. The first
        # posture is the open preshape. Closing is a separate submitted row.
        if previous is not None:move["fingers"]=deepcopy(previous)
        move["duration_s"]=max(.65,move["duration_s"])
        frames.append(move)
        phases.append(dict(phase=k,contact=False))
        if previous is not None and not same:
            frames.append(deepcopy(f))
            phases.append(dict(phase=k,contact=True))
        previous=fingers
    for before,after in zip(phases,phases[1:]):
        if after["contact"]:before["require_arrival"]=True
    key=digest(frames)
    offer=dict(candidate_id=c["id"],action=deepcopy(what),phases=phases,side=side)
    old=session.agent_hand_frames.get(key)
    require(not old or old==offer,"ambiguous_frame_source","source_mismatch")
    session.agent_hand_frames[key]=offer
    return dict(frames=frames)


def resolve(session,args):
    """Reject unknown, stale or incomplete frame packs before an actuator or tick."""
    from .bridge import verified_candidate,grip_snapshot
    from rsi_metatron.agent_five import parse_frame
    require(set(args)<={"frames","dry_run"} and isinstance(args.get("frames"),list)
            and 0<len(args["frames"])<=256 and type(args.get("dry_run",False)) is bool,
            "explicit_frames_required")
    key=digest(args["frames"])
    record=session.agent_hand_frames.get(key)
    require(record,"frames_changed_edit_and_repreview","source_mismatch")
    c=next((x for x in session.catalog["candidates"] if x["id"]==record["candidate_id"]),None)
    require(c is not None and c["side"]==record["side"],"frame_source_changed","stale_preview")
    verified_candidate(session,c)
    stance,hands=grip_snapshot(session)
    session._agent_hand.archive.check_permit(c,stance,hands,record["action"])
    require(not any(v["occupied"] for v in hands.values()),"five_point_hand_already_occupied","hand_unavailable")
    check_timing(c,session.hands[c["side"]].profile)
    require(len(record["phases"])==len(args["frames"]),"frame_count","source_mismatch")
    commands=[parse_frame(session,f) for f in args["frames"]]
    return key,record,c,commands


def track_standing(session,frame,stage,guard):
    """Feed the submitted world-space wrists and two foot points to MAIN standing IK.

    Finger rows reuse the *same* five stationary goals. Do not restart the
    whole-body interpolator or replace either wrist during a finger row.
    """
    from rsi_metatron.standing_five import move_five,errors
    from math import ceil
    from .common import Rejection
    side=guard["side"]
    hand=session.hands[side]
    if not stage["contact"]:
        hand.set_hand_joints(frame["fingers"][side])
        route={k:v for k,v in frame.items() if k!="fingers"}
        if stage.get("require_arrival"):route["side"]=side
        result=move_five(session,route)
        require(result.get("completed"),"five_point_tracking_failed","wrist_unreached",
                error=result.get("error"),reference=result.get("reference"))
        return result["reference"]
    origin=hand.state["target"].copy()
    end=hand.profile.vector(frame["fingers"][side])
    count=ceil(frame["duration_s"]*50.-1.e-9)
    try:
        session.phase="grasp_object/agent_five/fingers"
        for i in range(1,count+1):
            q=origin+(end-origin)*(i/count)
            hand.set_hand_joints(dict(zip(hand.profile.active,q.tolist())))
            session.tick()
    except Rejection:
        hand.set_hand_joints(dict(zip(hand.profile.active,hand.state["command"].tolist())))
        raise
    return dict(owner="agent/1",controller="standing_five",samples=count,**errors(session.robot,
        frame["points_world_m"],frame["wrist_orientations_xyzw"]))


def execute(session,args):
    """Run the installed native five-point policy, never a regenerated grasp path."""
    from rsi_metatron.agent_five import AgentFiveSession
    from rsi_sonic.binding import handbase_to_wrist
    from rsi_metatron.over_edge import waypoints
    from rsi_metatron.grasp import within_gate
    from scipy.spatial.transform import Rotation
    import numpy as np

    key,row,c,commands=resolve(session,args)
    driver=session.runtime.get("agent_hand_frame_controller","agent_five")
    side=c["side"]
    require(mode(session.runtime)=="frames" and session.robot.reference_route=="metatron",
            "agent_five_requires_exclusive_metatron","invalid_deployment")
    actions=waypoints(session,c,np.array(c["binding"]["world_T_object"]),row["action"]["clearance_m"],1.)
    require(len(actions)==sum(not p["contact"] for p in row["phases"]),"frame_path_changed","source_mismatch")
    # Recheck every transform before the first action, even for a read-only
    # preview. A changed robot mount or route invalidates the whole packet.
    wrist_key=side+"_wrist_yaw_link"
    i=-1
    kinds=None
    for move,stage in zip(args["frames"],row["phases"]):
        if not stage["contact"]:i+=1
        if stage["contact"]:
            require(kinds==canonical([move["points_world_m"],move["wrist_orientations_xyzw"]]),
                "stationary_finger_stage_required","source_mismatch")
        else:kinds=canonical([move["points_world_m"],move["wrist_orientations_xyzw"]])
        entry=actions[i]
        wrist=handbase_to_wrist(entry["world_T_hand"],session.runtime["mounts"][side])
        quat=move["wrist_orientations_xyzw"][wrist_key]
        # Registration may use float32. Reconstruct the very same SO(3)
        # projection as the offer. Compare on the group after checking
        # orthonormality, without accepting a changed byte in the request.
        orientation=Rotation.from_matrix(wrist[:3,:3]).as_matrix()
        require(np.max(abs(orientation-wrist[:3,:3]))<=1.e-5,
                "invalid_wrist_rotation","source_mismatch")
        require(np.allclose(wrist[:3,3],move["points_world_m"][wrist_key],atol=1e-8,rtol=0.) and
                np.allclose(orientation,Rotation.from_quat(quat).as_matrix(),atol=1e-10,rtol=0.),
                "wrist_binding_changed","source_mismatch")
        j=i if stage["contact"] else max(i-1,0)
        require(canonical(move["fingers"])==canonical({side:actions[j]["joints_rad"]}),
                "finger_binding_changed","source_mismatch")
    if args.get("dry_run"):
        return dict(completed=True,status="reference_constructed",physics_advanced=False,selected_id=c["id"],
                    frames_sha256=key,frames=commands,stages=row["phases"])
    require(not session.stopped_reason and not session.robot.recovering,"settle_before_execution","stale_preview")
    start=float(session.data.time)
    msg=dict(frame_controller=driver,candidate_id=c["id"],submitted=deepcopy(args),frames_sha256=key,
             order=session.synthesis_status.get("rank"),intent_sha256=c["request_sha256"],time_s=start)
    seal(session.output/"hand-audit"/("selected-"+digest(msg)+".json"),canonical(msg))
    session.commands.append(dict(name="grasp_object",arguments=deepcopy(args),time_s=start))
    session.active_side=side
    session.candidate_reference=c["id"]
    session.agent_hand_frames.pop(key)
    refs=[]
    i=0
    guard=None
    try:
        for k,(command,stage) in enumerate(zip(commands,row["phases"])):
            if not stage["contact"]:
                entry=actions[i]
                i+=1
                target=entry["world_T_hand"]
                guard=dict(window=deque(maxlen=5),target=target,side=side,closing=False)
                session.agent_hand_guard=guard
            else:
                require(guard and len(guard["window"])==5 and all(guard["window"]) and
                        within_gate(session._hand_error(side,guard["target"])),
                        "wrist_gate_before_frames","wrist_unreached",frame=k,
                        residual=session._hand_error(side,guard["target"]) if guard else None,history=refs)
                guard["closing"]=True
            if driver=="standing_five":
                result=track_standing(session,args["frames"][k],stage,guard)
            else:
                result=AgentFiveSession._execute_agent_frame(session,command,"grasp_object")
            refs.append(dict(stage=stage,reference=result,arrived=len(guard["window"])==5 and all(guard["window"])))
    finally:
        session.agent_hand_guard=None
    actual=set(session.measurements["contact_bodies"])
    groups=c["constraints"]["required_contact_groups"]
    match=all(actual.intersection(g) for g in groups)
    return dict(completed=True,status="frames_executed",controller=driver,selected_id=c["id"],frames_sha256=key,
        physics_advanced=float(session.data.time)>start,stages=refs,contact_established=match,
        actual_contact_bodies=sorted(actual),stable_hold=None,load_verified=False,observation=session.observe())


def sample(session,guard):
    from rsi_metatron.grasp import within_gate
    ok=not session.robot.recovering and within_gate(session._hand_error(guard["side"],guard["target"]))
    guard["window"].append(bool(ok))
    require(not guard["closing"] or ok,"wrist_alignment_lost_during_frames","wrist_unreached")
