"""Reproject the unloaded hand along its approved entry normal before leaving.

No change of the carried pose, object target or leg anchors. This computation
uses only the selected candidate, observed offset and the robot model.
"""
from pathlib import Path

import numpy as np

from .common import frame, unit, rigid, require
from .geometry import Surface


def ingress_origin(candidate):
    """First approved pregrasp frame, not the last sample before contact.

    Trajectories may carry many interpolation samples in this phase. Its
    endpoint can be within millimetres of closure even for a long approach.
    Use only the actual authorized origin. Never fabricate an offset to pass
    the 8 mm threshold or skip the swept-volume checks.
    """
    return frame(candidate["pregrasp"][0])


def exit_vector(candidate, end):
    before=ingress_origin(candidate)
    closed=frame(candidate["squeeze"][-1])
    local=closed[:3,:3].T@(before[:3,3]-closed[:3,3])
    # The installed hand may have settled since contact. Use the current
    # orientation of the hand at touchdown to rotate the approach back out.
    return np.asarray(end)[:3,:3]@local


def open_sweep(hand,surface,candidate,closed,world_T_object,clearance,*,unload_knots=3):
    """Use the commanded offset and registered surface. Never sample a private physics pose.

    Scheduled thumb opposition lags flexion on wraps. Predict loss of finger/palm
    contact and test a family of outward paths, preserving the requested set-down.
    Vertical clearance is assessed against the object's nominal support plane.
    """
    require(type(unload_knots) is int and unload_knots in (2,3),"invalid_unload_knots")
    from .short_unload import SHORT_FRACTION
    fraction=.15625 if unload_knots==3 else SHORT_FRACTION
    p=hand.profile
    q=p.vector(candidate["squeeze"][-1]["joints_rad"])
    cloud,ids=hand.samples(32)
    links=np.asarray(hand.links)[ids]
    palm=np.asarray(hand.parts)[ids]=="palm"
    offset=rigid(closed)
    up=rigid(world_T_object)[2,:3]
    support_z=float(np.min((surface.vertices@up)))
    baseline=ingress_origin(candidate)[:3,3]-frame(candidate["squeeze"][-1])[:3,3]
    axis=offset[:3,:3]@frame(candidate["squeeze"][-1])[:3,:3].T@baseline
    retreat=unit(axis)
    radial=offset[:3,3]-np.asarray(surface.center)
    radial-=up*(radial@up)
    choices=[retreat]
    if np.linalg.norm(radial)>.005 and candidate["grasp_type"]=="power_wrap":
        radial=unit(radial)
        choices.extend([unit(retreat+w*radial) for w in (.28,.70,1.25)])
    candidates=[]
    phases=[]
    wrap=candidate["grasp_type"]=="power_wrap"
    # Match the controller's 40-tick opening. Initial contact is expected.
    for i in (2,5,8,11,15,20,24,30,36,40):
        flex=max(0.,1.-i/(20. if wrap else 40.))
        v=q*flex
        if wrap:v[0]=q[0]*min(1.,(40.-i)/20.)
        hand.fk(v)
        pts=hand.at(cloud,ids)@offset[:3,:3].T+offset[:3,3]
        phases.append((i,pts))
    for direction in choices:
        direction=direction-up*min(0.,direction@up)
        if np.linalg.norm(direction)<.15:continue
        direction=unit(direction)
        shift=direction*min(.047,np.linalg.norm(axis))
        narrow=1.;min_palm=1.;min_gap=1.;limit=None;recontacts=0;separated=False
        min_ground=1.
        for frame_number,pts in phases:
            # Delay the small wrist motion while opposing fingers unload.
            blend=np.clip((frame_number-7.)/9.,0.,1.)
            translated=pts+shift*(fraction*blend if wrap else 0.)
            gap=surface.sdf(translated)[0]
            min_ground=min(min_ground,float((translated@up).min()-support_z))
            if frame_number>=15:narrow=min(narrow,float(gap.min()))
            if frame_number==40:
                min_gap=float(gap.min())
                min_palm=float(gap[palm].min())
                limit=links[gap.argmin()]
                separated=min_gap>.0008
        first=unload_knots+1 if wrap else 1
        for j in range(first,21):
            a=min(1.,j/12.)
            b=max(0.,(j-7.)/13.)
            delta=shift*a*a*(3.-2.*a)+up*max(.05,clearance)*b*b*(3.-2.*b)
            translated=phases[-1][1]+delta
            min_ground=min(min_ground,float((translated@up).min()-support_z))
            d=surface.sdf(translated)[0]
            minimum=float(d.min())
            min_palm=min(min_palm,float(d[palm].min()))
            if minimum<min_gap:min_gap=minimum;limit=links[d.argmin()]
            if minimum<=.0001 and separated:recontacts+=1
            separated |= minimum>.0008
        score=min(min_palm,.005)+min(min_gap,.005)+.5*min(narrow,.001)
        score-=recontacts*.009+.0009*(1.-direction@retreat)
        candidates.append(dict(direction_object=direction.tolist(),score_m=float(score),distance_m=float(np.linalg.norm(shift)),
            nominal_support_gap_m=min_ground,lowest_open_gap_m=min_gap,palm_open_gap_m=min_palm,
            worst_relief_gap_m=narrow,limiting_link=str(limit),predicted_recontacts=recontacts))
    require(candidates,"no_departure_direction","no_solution")
    best=max(candidates,key=lambda x:x["score_m"])
    return dict(selected=candidates.index(best),alternatives=candidates,wrap=wrap,
            no_extra_contact_predicted=bool(best["predicted_recontacts"]==0 and best["lowest_open_gap_m"]>.0001),
            source="registered_mesh_and_requested_offset",measured=False,
            approach_reference="pregrasp[0]",approach_length_m=float(np.linalg.norm(axis)))


def plan_exit(session,side,path,end,clearance,*,support=None,world_T_object=None,palm=False):
    """Preflight and append an explicit lateral escape and then a vertical leg."""
    from rsi_metatron.online_placement import _Planner,_pose
    c=next((v for v in session.catalog["candidates"] if v["id"]==session.candidate_reference
         and v["side"]==side),None)
    if c is None or c["grasp_type"] not in ("power_wrap","tip_pinch","tripod","plate_rim","hook"):
        return {"clear":False,"reason":"no_selected_exit"}
    c=session.planning_candidate(c)
    world=rigid(world_T_object) if world_T_object is not None else end@np.linalg.inv(frame(c["grasp"][-1]))
    name=c["binding"]["identity"]["object_id"]
    base=Path(session.runtime_directory).resolve()
    mesh=(base/session.runtime["grasp_registry"][name]["scene_directory"]/"shape.obj").resolve()
    require(mesh.is_relative_to(base),"invalid_mesh","source_mismatch")
    surface=Surface.read(mesh,c["binding"]["identity"]["mesh_sha256"])
    prediction=open_sweep(session.planning_hand(side),surface,c,np.linalg.inv(world)@end,world,clearance)
    best=prediction["alternatives"][prediction["selected"]]
    delta=world[:3,:3]@np.asarray(best["direction_object"])*best["distance_m"]
    if best["predicted_recontacts"] or best["lowest_open_gap_m"]<-.0007:
        return dict(clear=False,reason="post_open_interference",sweep=prediction)
    if np.linalg.norm(delta)<.008:return {"clear":False,"reason":"insufficient_departure_clearance"}
    diag=path['diagnostics']
    planner=_Planner(session,side,diag["high_target"],diag["low_target"],support)
    from .clearance import configure,trace_envelope
    configure(planner,c)
    k=path['lower_index']
    seed=planner.q0.copy()
    seed[planner.columns]=path['q'][k]
    planner.data.qpos[:]=seed
    planner.kinematics()
    root=_pose(planner.data,planner.root_body)
    # Open command is a physical controller target, not an assumption of
    # separation. Measured release and departure are evaluated after tracking.
    hand=session.hands[side]
    seed[hand.qadr]=hand.profile.expand(hand.profile.lower)
    q=seed.copy()
    samples=[];loss=[];goals=[]
    if prediction["wrap"]:
        # At least five 35 ms timeline knots. Keep the original approach
        # and allow a short unload *before* backing off the palm.
        samples.extend([path["q"][k]]*5)
        goals.extend([np.array(end)[:3,3].tolist()]*5)
    for i in range(1,21):
        obj=np.array(end,copy=True)
        # Start at a shallow upward slope. Finger-palm clearance has priority
        # before the main rise on side grasps, particularly at a rim.
        x=min(1.,i/12.)
        z=max(0.,(i-7.)/13.)
        obj[:3,3]+=delta*(x*x*(3.-2.*x))
        obj[2,3]+=max(.05,clearance)*z*z*(3.-2.*z)
        q,err,over=planner.fit(q,root,planner.feet_hand(obj),seed[planner.q],1.)
        loss.append([float(err[:2,0].max()),float(err[2,0]),float(err[2,1]),float(over)])
        if not np.isfinite(q).all() or not np.isfinite(err).all() or not np.isfinite(over) or \
            err[:2,0].max()>.003 or err[2,0]>.02 or err[2,1]>.1 or over>.003:
            return {"clear":False,"reason":"post_open_ik","sample":i,"errors":loss[-1],
                    "shift_m":delta.tolist()}
        goals.append(obj[:3,3].tolist())
        samples.append(q[planner.columns].tolist())
    start_index=len(path["q"])
    path["q"].extend(samples)
    opening=8 if prediction["wrap"] else 0
    if opening:path["palm_unload_index"]=start_index+opening-1
    path["phase"].extend(["open"]*opening+["withdraw"]*(len(samples)-opening))
    path["withdraw_index"]=len(path["q"])-1
    path["withdraw_shift_m"]=delta.tolist()
    result={"clear":True,"shift_m":delta.tolist(),"endpoint":obj.tolist(),
            "samples":len(samples),"xyz_m":goals,"worst_foot_m_hand_m_rad_envelope_m":np.max(loss,0).tolist(),
            "support_checked":support is not None,"candidate_id":c["id"],
            "payload_path_unchanged":True,"measured_detachment":None,"open_sweep":prediction,
            "unload_m":float(np.linalg.norm(delta)*.15625 if opening else 0.)}
    result["visible_worktop"]=trace_envelope(planner,path)
    from .registered_sweep import show_clearance
    result["adjacent_cad"]=show_clearance(session,planner,path)
    if result["visible_worktop"]["clear"] is False:
        result.update(clear=False,reason="visible_worktop_intersection")
    diag["planned_departure"]=result
    if palm and result["clear"]:
        from .palm_option import review
        detail=review(session,planner,path,c,surface,end,world,result)
        if detail.get("clear") is False and detail.get("reason") in ("palm_exit_arm_reach","palm_exit_joint_step"):
            from .short_unload import compare
            shorter,why=compare(session,planner,path,c,surface,end,world,clearance,result,detail)
            if shorter is not None:
                return shorter
            detail={**detail,"short_unload_denied":why}
        result["palm_exit"]=detail
        if not detail["clear"]:
            result.update(clear=False,reason=detail["reason"])
    return result
