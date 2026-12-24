"""Read-only grasp-through-delivery checks against the observed robot and CADs.

All target transforms are in SI. No payload pose is read from the physics model.
The robot posture at squeeze comes from the actual Metatron approach preview.
"""
from copy import copy
from time import perf_counter
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .common import frame,require,rigid
from .departure import plan_exit
from .clearance import configure


def trace_goals(origin,continuation):
    """Subdivide lift, task-relative translations and even multi-revolution turns."""
    now=np.array(origin,copy=True)
    for name in ("lift_m","translation_world_m","push_world_m","pull_world_m"):
        if name not in continuation:continue
        delta=np.asarray(continuation[name] if name!="lift_m" else [0.,0.,continuation[name]])
        start=now.copy()
        for u in np.linspace(0.,1.,max(2,1+math.ceil(np.linalg.norm(delta)/.025)))[1:]:
            now=start.copy();now[:3,3]+=delta*u
            yield name,float(u),now
    if "rotation_rad" in continuation:
        axis=np.array(continuation["rotation_axis_object"])
        angle=continuation["rotation_rad"]
        start=now.copy()
        pivot=np.array(continuation.get("rotation_pivot_object_m",[0.,0.,0.]))
        radius=np.linalg.norm(np.cross(pivot,axis))
        count=max(1,math.ceil(abs(angle)*max(1./.13,radius/.025)))
        for u in np.linspace(0.,1.,count+1)[1:]:
            now=start.copy()
            now[:3,:3]=start[:3,:3]@Rotation.from_rotvec(axis*(angle*u)).as_matrix()
            now[:3,3]+=(start[:3,:3]-now[:3,:3])@pivot
            yield "rotation_rad",float(u),now


def arm_keys(m,side):
    ids=[j for j in range(m.njnt) if m.joint(j).name.startswith(
        tuple("robot_1/"+side+"_"+v for v in ("wrist_","shoulder_","elbow")))]
    return m.jnt_qposadr[ids],m.jnt_range[ids],m.body("robot_1/"+side+"_elbow_link").id


def metrics(solver,q,keys):
    solver.state(q)
    addr,bounds,elbow=keys
    d=solver.data
    arm=q[addr]
    return dict(margin_rad=float(np.min(np.minimum(arm-bounds[:,0],bounds[:,1]-arm))),
         elbow_above_hand_m=float(d.xpos[elbow,2]-d.xpos[solver.tracked[2],2]))


def summarise(items):
    if not items:return {}
    margin=min(items,key=lambda r:r["margin_rad"])
    high=max(items,key=lambda r:r["elbow_above_hand_m"])
    return dict(samples=len(items),min_joint_margin_rad=margin["margin_rad"],
         highest_elbow_vs_hand_m=high["elbow_above_hand_m"],min_margin_sample=margin,highest_elbow_sample=high)


def terminal_proxy(session,c,solver,q):
    # Lightweight facade with a distinct data buffer. The placement solver
    # reads proprioception only, with unobserved bodies left at model defaults.
    import mujoco as mj
    view=copy(session)
    view.data=mj.MjData(session.model)
    view.data.qpos[:]=q
    view.active_side=c["side"]
    view.candidate_reference=c["id"]
    mj.mj_kinematics(view.model,view.data)
    return view


def transfer(view,c,world,offset,clearance,*,requested_retreat=None,palm=False):
    """Evaluate the supplied endpoint without moving the payload or selecting a substitute."""
    from rsi_metatron.online_placement import _Planner,PlacementUnreachable
    from rsi_metatron.held_sweep import coordinate
    side=c["side"]
    end=world@offset
    high=end.copy();high[2,3]+=clearance
    solver=_Planner(view,side,high,end,None)
    configure(solver,c)
    try:
        path=solver.build()
    except PlacementUnreachable as exc:
        return dict(kinematic=False,reason="placement_unreachable",trials=len(exc.trials),
                    best=min(exc.trials,key=lambda t:t["score"],default=None))
    keys=arm_keys(solver.model,side)
    departure=plan_exit(view,side,path,end,clearance,world_T_object=world,palm=palm)
    if not departure["clear"]:
        return dict(kinematic=False,reason=departure["reason"],withdraw=departure)
    check=coordinate(view,side,path)
    if check is not None and not check["clear"]:
        return dict(kinematic=False,reason="other_load_blocked",other_hand=check)
    rows=[]
    for i,row in enumerate(path["q"]):
        q=solver.q0.copy()
        q[solver.columns]=row
        rows.append(dict(index=i,phase=path["phase"][i],**metrics(solver,q,keys)))
    extra=None
    if requested_retreat is not None:
        from rsi_metatron.online_placement import _pose
        target=end.copy()
        target[:3,3]+=np.asarray(requested_retreat)
        q,err,excess=solver.fit(q,_pose(solver.data,solver.root_body),solver.feet_hand(target),q[solver.q],1.)
        extra=dict(checked_as_additional_goal=True,position_m=float(err[2,0]),rotation_rad=float(err[2,1]),
            feasible=bool(err[2,0]<=.02 and err[2,1]<=.1 and excess<=.003 and err[:2,0].max()<=.003),
            executed_by_place=False)
    d=path["diagnostics"]
    return dict(kinematic=extra is None or extra["feasible"],reason="planted_feet_transfer" if extra is None or extra["feasible"]
        else "additional_retreat_unreachable",planned_arm=summarise(rows),other_hand=check,base_posture=d["posture"],
        residuals=d["largest_path_link_position_and_orientation_residual"],peak_envelope_violation_m=d["max_path_envelope_violation_m"],
        withdraw={k:v for k,v in departure.items() if k!="xyz_m"},additional_retreat=extra,
        endpoint=world.tolist(),physical_support_after_open=None)


def after_grasp(session,c,path):
    """Assess the actual chosen approach and the Agent's stated continuation."""
    from rsi_metatron.online_placement import _Planner,_pose
    from rsi_metatron.held_sweep import coordinate
    t0=perf_counter()
    side=c["side"]
    intent=c["preview"].get("continuation") or {}
    origin=rigid(c["binding"]["world_T_object"])
    offset=frame(c["squeeze"][-1])
    goal=origin@offset
    solver=_Planner(session,side,goal,goal,None)
    configure(solver,c)
    check_order=list(solver.names)==list(path["names"])
    require(check_order,"kinematic_path_joint_order","source_mismatch")
    q=solver.q0.copy()
    keys=arm_keys(solver.model,side)
    rows=[]
    for i,row in enumerate(path["q"]):
        q[solver.columns]=row
        rows.append(dict(index=i,phase=path["phase"][i],**metrics(solver,q,keys)))
    report=dict(approach=summarise(rows),steps=[],support=dict(mode="planted",
                minimum_estimated_foot_weight_fraction=path["diagnostics"].get("minimum_estimated_foot_weight_fraction"),
                dynamic=path["diagnostics"].get("dynamic_balance")),
                placement=None,explicit=intent,physical_validation=False,
                unknown=["unobserved_obstacles","actual_payload_motion","loaded_balance","support_after_release"],
                thumb_world=c["preview"]["thumb_world"],possible=True)
    if not intent:
        report.update(scope="through_squeeze_only",elapsed_s=perf_counter()-t0)
        return report
    report["scope"]="declared_motion_only"
    hand=session.hands[side]
    target=c["grasp"][-1]["joints_rad"]
    q[hand.qadr]=hand.profile.expand(hand.profile.vector(target))
    solver.state(q)
    root=_pose(solver.data,solver.root_body)
    seed=q.copy()
    now=origin
    samples=[]
    for phase,u,now in trace_goals(origin,intent):
        target=now@offset
        q,err,over=solver.fit(q,root,solver.feet_hand(target),seed[solver.q],1.)
        score=float(max(err[2,0]/.02,err[2,1]/.1,err[:2,0].max()/.003,over/.003))
        report["steps"].append(dict(phase=phase,progress=u,score=score,wrist_position_m=float(err[2,0]),
            wrist_rotation_rad=float(err[2,1]),anchor_error_m=float(err[:2,0].max()),envelope_m=float(over),
            **metrics(solver,q,keys)))
        if phase=="lift_m" and u==1. and np.isfinite(score) and score<=1.:
            from .lift_view import predict as lift_framing
            report["lift_camera"]=lift_framing(session,solver.data)
        samples.append(q[solver.columns].tolist())
        if not np.isfinite(score) or score>1.:
            report.update(possible=False,reason="regrasp_or_change_stance",failed_phase=phase)
            break
    if report["steps"]:
        report["worst"]=max(report["steps"],key=lambda r:r["score"])
        report["remaining"]=summarise(report["steps"])
        sweep=dict(names=path["names"],q=[seed[solver.columns].tolist(),*samples],
                   phase=["squeeze",*[r["phase"] for r in report["steps"]]],
                   approach_index=0,high_index=0,lower_index=len(samples),diagnostics={})
        other=coordinate(session,side,sweep)
        report["other_hand"]=other
        if other is not None and not other["clear"]:report.update(possible=False,reason="other_load_blocked")
    if "place_world_m" in intent and report["possible"]:
        pose=now.copy();pose[:3,3]=intent["place_world_m"]
        view=terminal_proxy(session,c,solver,q)
        choices=[]
        for yaw in [0.,*intent.get("alternative_yaws_rad",[])]:
            w=pose.copy()
            w[:3,:3]=Rotation.from_rotvec([0.,0.,yaw]).as_matrix()@pose[:3,:3]
            item=transfer(view,c,w,offset,intent.get("place_clearance_m",.06),
                          requested_retreat=intent.get("retreat_world_m"))
            choices.append(dict(yaw_offset_rad=yaw,requested_world_T_object=w.tolist(),**item))
        report["placement"]=choices[0]
        report["alternatives"]=choices[1:]
        if not choices[0]["kinematic"]:report.update(possible=False,reason=choices[0]["reason"])
    report["elapsed_s"]=perf_counter()-t0
    return report


def preview_held(session,arguments):
    from .placement_binding import selected_for_read
    with selected_for_read(session,arguments["side"]):
        return _preview_active(session,arguments)


def _preview_active(session,arguments):
    from .placement_binding import bind_offers
    from .release_review import annotate, parse
    review=parse(arguments,session.runtime.get('simulation_space')=='vision') if 'support_review' in arguments else None
    from . import palm_option
    option=palm_option.intent(session,arguments,review)
    side=arguments["side"]
    held=getattr(session.robot,"held_object_reference",None) or {}
    require(held.get("stable_hold") and held.get("side")==side and
            held.get("candidate_id")==session.candidate_reference and "hand_T_object" in held,
            "stable_visual_binding_required","stale_observation")
    c=next((p for p in session.catalog["candidates"] if p["id"]==session.candidate_reference),None)
    require(c and c["side"]==side,"unknown_grip","stale_observation")
    c=session.planning_candidate(c)
    poses=arguments["world_T_objects"]
    require(isinstance(poses,list) and 1<=len(poses)<=6,"placement_options")
    offset=np.linalg.inv(rigid(held["hand_T_object"]))
    clearance=float(arguments.get("approach_clearance_m",.06))
    require(.0<=clearance<=.4,"clearance")
    from .preview_batch import PlacementBatch
    batch=PlacementBatch(arguments)
    options=[]
    for i,(value,w) in enumerate(batch.poses):
        def evaluate(w=w):
            return transfer(session,c,w,offset,clearance,palm=True) if option else transfer(session,c,w,offset,clearance)
        r=batch.evaluate(i,evaluate)
        neighbor=(r.get("withdraw") or {}).get("adjacent_cad") or {}
        worst=neighbor.get("worst") or {}
        r["registered_clearance"]=dict(status=neighbor.get("status","unknown"),
              margin_m=worst.get("gap_m"),link=worst.get("body"),phase=worst.get("phase"),
              object_id=worst.get("object_id"),advisory=True)
        if arguments.get("require_neighbor_clearance") and neighbor.get("clear") is not True:
            r.update(kinematic=False,reason="insufficient_registered_clearance" if neighbor else r.get("reason"))
        if r["kinematic"]:
            r["place_arguments"]=dict(action="place",side=side,
                    placement=dict(world_T_object=value,acceptance=arguments.get("acceptance","pose")),
                    approach_clearance_m=clearance)
        palm_option.offer(option,r)
        row=dict(index=i,**r)
        if review is not None:
            annotate(session,dict(arguments,world_T_objects=[value]),[row],review)
        options.append(row)
        if batch.stop(row):break
    return batch.receipt(dict(completed=True,physics_advanced=False,status="preview_only",candidate_id=c["id"],
                binding=bind_offers(session,side,options),assessments=options,measured_support=None,selected_index=None))
