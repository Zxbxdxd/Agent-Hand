"""Registered object adapter for the pinned Metatron worker; no scene-truth fallback."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import PHASES,SIDES,preview_scope,plan_entry
from .catalog import binding_for,check_timing
from .common import Rejection,canonical,digest,require,seal
from .geometry import Scene,Surface
from .intent import configure_api
from .release import make_provider,provider_name


def configure(runtime):
    from . import FAMILIES
    from . import FINGERS
    require(provider_name(runtime)=="agent_hand","provider_package_mismatch","invalid_deployment")
    return dict(provider="agent_hand",families=list(FAMILIES),
                hand_contact_ids=[d+".pad" for d in FINGERS]+["palm.center"])


def tools(api,runtime):
    result=configure_api(api,configure(runtime))
    preview_scope.extend(result)
    plan_entry.extend(result)
    if "prepare_grasp" in result:
        result["prepare_grasp"]["description"] += (
          " A feasible declared lift may report continuation.lift_camera.neighbors for other registered objects. "
          "Negative margin_px predicts cropping. This advisory assumes a stationary scene and ignores occlusion. "
          "Reobserve and confirm identity after motion. It grants no motion or support permission.")
    from .support_query import NAME,schema
    if runtime.get('simulation_space')=='vision':
        result[NAME]=schema()
        from .release_review import extend
        extend(result['preview_held_placement'])
        from .palm_option import extend as extend_open
        extend_open(result)
    profile=result["lift_grasp"]["parameters"]["properties"]
    if "lift_profile" in profile:
        profile["lift_profile"]=dict(type="string",enum=["vertical"],
            description="Lift vertically. No previously calibrated candidate is used. Check stable_hold.")
    from .submission import mode,api as frame_api
    if mode(runtime)=="frames":return frame_api(result)
    return result


def initialize(session):
    runtime=session.runtime
    configure(runtime)
    folder=Path(session.runtime_directory)/"hands"
    session._agent_hand=make_provider(runtime,directory=folder,output=session.output)
    for side,h in session._agent_hand.hands.items():
        require(canonical(h.spec)==canonical(runtime["profiles"][side]),"runtime_profile","source_mismatch")
    session.catalog={"request":{"grasp_type":None},"candidates":[]}
    session.agent_hand_state=session._agent_hand.archive.checkpoint()
    session.agent_hand_misses={}
    session.agent_hand_frames={}
    session.agent_hand_guard=None
    session.grasp_type=None


def checkpoint(session):
    session.agent_hand_state=session._agent_hand.archive.checkpoint()


def binding(session,side):
    from rsi_vision.identity import truth_enabled
    oid=session.registered_observation
    key=session.manipulation_id
    require(oid and key in session.visual_objects,"register_current_object","stale_observation")
    supports=set(session.runtime.get("synthesis_supports",{}))
    supports.update(session.runtime.get("grasp_executor",{}).get("support_surfaces",{}))
    return binding_for(side,session.visual_objects,key,oid,supports,
                       space="full_truth" if truth_enabled() else "vision")


def verified_candidate(session,candidate):
    return session._agent_hand.verify(candidate,binding(session,candidate["side"]))


def scene_for(session,side,args,observation=None):
    from rsi_metatron.support_surface import observed_grasp_table
    from rsi_vision.grasp_regions import resolve_region
    b=binding(session,side)
    key=session.manipulation_id
    view=session.visual_objects[key]
    entry=session.runtime["grasp_registry"][key]
    root=Path(session.runtime_directory).resolve()
    path=(root/entry["scene_directory"]/"shape.obj").resolve()
    require(path.is_relative_to(root) and path.name=="shape.obj","unregistered_mesh_path","source_mismatch")
    regions=deepcopy(entry.get("regions",{}))
    if not regions:
        patch=resolve_region(entry,args.get("object_region"),side=side)
        if patch:regions[patch["name"]]=patch
    surface=Surface.read(path,b["identity"]["mesh_sha256"],regions=regions)
    plane=[]
    t=np.asarray(b["world_T_object"])
    try:
        table=observed_grasp_table(view)
    except (ValueError,KeyError,OSError):
        table=None
    if observation is not None:
        observation["table"]=table
    if table is not None:
        info=dict(id="observed_support",normal_object=t[2,:3].tolist(),
                  offset_m=float(table.height-t[2,3]),source=table.source,
                  observation_id=b["observation_id"])
        from .clearance import tabletop_geometry
        info["footprint"]=tabletop_geometry(table,session.robot.position)
        top=np.asarray(table.top)
        if top.ndim==2 and top.shape[1] in (2,3) and len(top):
            xyz=np.c_[top[:,:2],np.full(len(top),table.height)]
            local=(xyz-t[:3,3])@t[:3,:3]
            info["bounds_object_m"]=[(local.min(0)-.001).tolist(),(local.max(0)+.001).tolist()]
        plane.append(info)
    shoulder=session.robot.body_tf(side+"_shoulder_pitch_link")[:3,3]
    h=session.hands[side]
    command=dict(zip(h.profile.active,h.state["command"].tolist()))
    return Scene(surface,b,shoulder.tolist(),session.hand_tf(side).tolist(),command,
        support_planes=plane,loads=deepcopy(entry.get("load_estimate",{})),
        pelvis_yaw=float(session.robot.yaw),frame_time_s=float(view.get("time_s",0.)))


def miss_record(session,c):
    """Keep just the stages required to back out after an incomplete close.

    Sensor queries can replace reference_feedback even when no time passes.
    This record gives no lift permission and cannot survive a new finger,
    wrist or foot state. Candidate hashes stay scoped to the active branch.
    """
    rows=deepcopy(session.reference_feedback.get("stages",[]))
    stages=[{k:r[k] for k in ("name","target_world_T_hand","held_finger_target_rad") if k in r}
        for r in rows if r.get("name") in ("pregrasp","squeeze")]
    return dict(candidate_id=c["id"],object_id=session.manipulation_id,time_s=float(session.data.time),
      observation_id=session.registered_observation,stages=stages,
      physical_digest=digest(grip_snapshot(session)))


def fresh_miss(session,side,now):
    """Eligible for explicit unload only. A failed pinch is never a lift probe."""
    mark=getattr(session,"agent_hand_misses",{}).get(side)
    if not mark or mark.get("time_s")!=now:return False
    if side!=session.active_side or mark["candidate_id"]!=getattr(session,"candidate_reference",None):return False
    if session.manipulation_id!=mark["object_id"] or session.registered_observation!=mark["observation_id"]:return False
    if mark.get("physical_digest")!=digest(grip_snapshot(session)):return False
    if mark["candidate_id"] not in session._agent_hand.archive.allowed:return False
    if not mark["stages"] or mark["stages"][-1]["name"]!="squeeze":return False
    if getattr(session.robot,"held_object_reference",None) or getattr(session,"grasp_contact_geoms",None):
        return False
    if session.measurements.get("floor_contact") or not session.measurements.get("source_supported"):return False
    from rsi_hybrid.hold_evidence import hand_resources
    resource=hand_resources(session)[side]
    return not (resource.get("stable_hold") or resource.get("transport"))


def grip_snapshot(session):
    """Fingerprint robot proprioception and both hand bindings, never private object states."""
    from rsi_hybrid.hold_evidence import hand_resources
    stance={name:session.robot.body_tf(name).tolist() for name in
            ("pelvis","left_ankle_roll_link","right_ankle_roll_link","torso_link",
             "left_wrist_yaw_link","right_wrist_yaw_link")}
    hands={}
    for s,r in hand_resources(session).items():
        hands[s]={k:r.get(k) for k in ("object_id","state","stable_hold","occupied","transport")}
        hands[s]["command"]=session.hands[s].state["target"].tolist()
        hands[s]["actual"]=session.data.qpos[session.hands[s].qadr].tolist()
    return stance,hands


def body_args(args):
    keys=("body_adjustment","body_positions_world_m","support_assistance","idle_hand",
          "support_surface_observation_id","support_mode")
    return {k:args[k] for k in keys if k in args}


def action(args):
    return {**body_args(args),"clearance_m":args.get("clearance_m",args.get("approach_clearance_m",.12))}


def assess(result,c):
    advice=result.get("advice") or {}
    g=advice.get("grounded_grasp") or {}
    diag=g.get("diagnostics") or {}
    blocked=(advice.get("entry_clearance") or {}).get("status")=="blocked"
    stability=diag.get("dynamic_balance") or {}
    margin=stability.get("minimum_capture_margin_m")
    # Restrict this guard to the unsupported, planted preview. A registered
    # assisting palm has its own load and support contract.
    lacks_support=bool(margin is not None and margin<=0 and not advice.get("support_candidates")
        and not diag.get("support_assistance"))
    executable=bool(result.get("completed") and not blocked and not lacks_support and
                    (g.get("feasible") if g else advice.get("body_motion") or advice.get("support_candidates")))
    return dict(candidate_id=c["id"],executable=executable,status="ready" if executable else "blocked",
                reason="outside_predicted_support" if lacks_support else result.get("error") or
                    ("entry_blocked" if blocked else None) or g.get("reason"),
                predicted_margin_m=margin,change_stance=lacks_support,
                grounded_grasp=g,diagnostics=diag,entry_clearance=advice.get("entry_clearance"),
                hand_preview=c["preview"],continuation=advice.get("continuation"))


def save_generation(session,scene,request,result):
    payload=dict(binding=scene.binding,request=request,inputs=scene.evidence(),result=result)
    seal(Path(session.output)/"hand-audit"/(digest(payload)+".json"),canonical(payload))
    existing={c["id"] for c in session.catalog["candidates"]}
    session.catalog["candidates"].extend(deepcopy(c) for c in result["candidates"] if c["id"] not in existing)
    session.synthesis_status={k:result[k] for k in ("status","solve_ms","starts","rank") if k in result}
    checkpoint(session)


def generation_scene(session,args,observation=None):
    from rsi_hybrid.hold_evidence import hand_resources
    from rsi_vision import truth_registration
    from rsi_vision.identity import truth_enabled
    key=args["object_id"]
    side=args["side"]
    require(key==session.manipulation_id and session.registered_observation and
            args.get("observation_id")==session.registered_observation,
            "register_current_object","stale_observation")
    if truth_enabled():
        require(truth_registration.same_target(session.visual_objects.get(key),truth_registration.snapshot(session,key)),
                "target_moved_reregister","stale_observation")
    require(not hand_resources(session)[side]["occupied"],"hand_occupied","hand_unavailable")
    return scene_for(session,side,args,observation)


def generate(session,args,*,scene=None):
    if scene is None:
        scene=generation_scene(session,args)
    result=session._agent_hand.generate(args,scene)
    save_generation(session,scene,args,result)
    return result


def authorized_raise(session,args):
    """Only move on explicit opt-in. Recompute from the new physical frame every time."""
    query=dict(args,auto_raise=False)
    start=float(session.data.time)
    history=[]
    result=prepare(session,query)
    last=None
    for _ in range(4):
        correction=result.get("hand_correction") or {}
        if result.get("ready") or correction.get("next_skill")!="move_hand":break
        if not result.get("assessments"):break
        entry=next((row["entry_clearance"] for row in result["assessments"] if
                    (row.get("entry_clearance") or {}).get("hand_correction")==correction),{})
        gap=(entry.get("measured_hand") or {}).get("lift_deficit_m")
        if gap is None or last is not None and gap>last-.001:break
        last=gap
        from rsi_hybrid.hold_evidence import hand_resources
        require(not hand_resources(session)[result["query"]["side"]]["occupied"],
                "hand_occupied","hand_unavailable")
        step=session.skill("move_hand",correction["move_hand_arguments"])
        history.append(dict(lift_deficit_m=gap,arguments=correction["move_hand_arguments"],
                status=step.get("status"),completed=step.get("completed"),error=step.get("error"),
                time_s=float(session.data.time)))
        if not step.get("completed"):
            result=dict(completed=False,ready=False,reason="authorized_raise_failed",
                        status="raise_interrupted",next_skill="observe",error=step.get("error"))
            break
        try:
            result=prepare(session,query)
        except Rejection as exc:
            result=exc.receipt()
            break
    return dict(result,auto_raise_history=history,physics_advanced=float(session.data.time)>start)


def prepare(session,args):
    from .edge_balance import advise
    from rsi_metatron.paired_grasp import MIN_SUPPORT_MARGIN_M
    if args.get("precheck_start") is True:
        from .support_window import scope
        with scope(session,args) as state:
            result=advise(_prepare(session,args),MIN_SUPPORT_MARGIN_M)
            if state is not None and result.get("start_check"):
                result["start_check"]["table_reads"]=state["reads"]
                result["start_check"]["table_reuses"]=state["hits"]
            return result
    return advise(_prepare(session,args),MIN_SUPPORT_MARGIN_M)


def _prepare(session,args):
    """Return executable options, with a separate explicit wrist-lift authority."""
    from rsi_vision.grasp_regions import region_advice
    from rsi_hybrid.hold_evidence import hand_resources
    plan_entry.validate_request("prepare_grasp",args,session.runtime)
    scope=preview_scope.requested(args)
    if args.get("intent")=="push":
        entry=session.runtime["grasp_registry"][args["object_id"]]
        info=region_advice(entry,session.visual_objects.get(args["object_id"]),args.get("object_region"))
        feasible=bool(info and info.get("push_point_world_m"))
        return dict(status="push_target_available" if feasible else "unsupported_push_region",
                    completed=feasible,region_advice=info,physics_advanced=False,next_skill="push_object" if feasible else "prepare_grasp")
    if args.get("auto_raise"):
        return authorized_raise(session,args)
    query={k:v for k,v in args.items() if k not in
           (preview_scope.KEY,"precheck_start","clearance_m","current_stance_only","auto_raise","follow_through_world_m","pull_opening_rad")}
    from .hinge import requested_motion
    key=args["object_id"]
    requested_motion(query,args,session.runtime["grasp_registry"].get(key,{}),session.visual_objects.get(key) or {})
    if "side" not in query:
        free=[s for s,r in hand_resources(session).items() if not r["occupied"]]
        require(free,"no_free_hand","hand_unavailable")
        center=np.asarray(session.visual_objects[args["object_id"]]["world_T_object"])[:3,3]
        query["side"]=min(free,key=lambda s:np.linalg.norm(session.hand_tf(s)[:3,3]-center))
    gate=None
    if args.get("precheck_start"):
        out,gate=plan_entry.prepare(session,args,query,generation_scene,generate)
        if gate["status"]!="proceed_to_preview":return out
        if not out["completed"]:return dict(out,start_check=gate)
    else:
        out=generate(session,query)
    if not out["completed"]:return out
    clearance=args.get("clearance_m",.12)
    rows=[]
    for c in out["candidates"]:
        ref=dict(candidate_id=c["id"],observation_id=args["observation_id"])
        result=session.skill("plan_grasp_approach",dict(ref,clearance_m=clearance))
        row_info=result.get("provider_preview") or assess(result,c)
        row_info["candidate"]=c
        if row_info["executable"]:
            row_info["grasp_arguments"]=result.get("frame_arguments") or dict(ref,side=c["side"],approach_clearance_m=clearance)
        rows.append(row_info)
        if preview_scope.resolved(scope,query,row_info):
            break
    ready=[r for r in rows if r["executable"]]
    ready.sort(key=lambda r: (r.get("continuation") or {}).get("possible") is False)
    base=dict(assessments=rows,registration_confirmed=True,observation_id=query["observation_id"],
              approach_clearance_m=clearance,object_id=query["object_id"],grip_options=[dict(id=r["candidate_id"],status=r["status"],
                rank_score=r["hand_preview"]["rank_score"],reason=r["reason"],
                predicted_capture_margin_m=r.get("predicted_margin_m"),
                continuation_possible=(r.get("continuation") or {}).get("possible"),grasp_arguments=r.get("grasp_arguments")) for r in rows],
              rank=out["rank"],ready=bool(ready),completed=True,physics_advanced=False,
              synthesis_timing_s=dict(agent_hand=out["solve_ms"]*.001),query=query)
    if gate is not None:base["start_check"]=gate
    if scope==preview_scope.FAST:
        base["preview_coverage"]=preview_scope.receipt(scope,out["candidates"],rows)
    if ready:
        return dict(**base,status="ready",candidate_id=ready[0]["candidate_id"],
                    grasp_arguments=ready[0]["grasp_arguments"],next_skill="grasp_object")
    recover=next((r["entry_clearance"].get("hand_correction") for r in rows
                 if r.get("entry_clearance") and r["entry_clearance"].get("hand_correction")),None)
    if recover and recover.get("next_skill")=="move_hand":
        return dict(**base,status="raise_hand_required",next_skill="move_hand",
                    hand_correction=recover,move_hand_arguments=recover.get("move_hand_arguments"),
                    reason="measured_hand_below_clearance",retry_after="raise_hand_and_recheck")
    unstable=any(r.get("change_stance") for r in rows)
    if unstable:
        return dict(**base,status="closer_stance_recommended",next_skill="build_move_reference",
                    reason="outside_predicted_support",retry_after="choose_new_stance_restore_two_foot_load_then_replan")
    return dict(**base,status="no_executable_approach",next_skill="prepare_grasp",
                hand_correction=recover,reason="review_stance_clearance_or_contact_preferences")


def by_id(session,args):
    candidate=next((c for c in session.catalog["candidates"] if c["id"]==args.get("candidate_id")),None)
    require(candidate is not None,"unknown_or_unbound_id","stale_observation")
    require(args.get("side",candidate["side"])==candidate["side"],"wrong_hand")
    require(args.get("observation_id")==candidate["binding"]["observation_id"],"observation_changed","stale_observation")
    verified_candidate(session,candidate)
    return candidate


from .instrumentation import PhysicalAudit


class ProviderSession(PhysicalAudit):
    """Wrap the release worker. Do not replace its body, arm, lift or goal controllers."""
    def tick(self,*args,**kwargs):
        result=super().tick(*args,**kwargs)
        if getattr(self,"agent_hand_guard",None) is not None:
            from .submission import sample
            sample(self,self.agent_hand_guard)
        return result

    def checkpoint_groups(self):
        groups=super().checkpoint_groups()
        groups["session"][1].add("_agent_hand")
        return groups

    def capture(self):
        checkpoint(self)
        return super().capture()

    def restore(self,state,native):
        result=super().restore(state,native)
        self._agent_hand.archive.restore(self.agent_hand_state)
        from rsi_metatron import grounded_grasp_preview
        grounded_grasp_preview._plans.pop(self,None)
        for c in self.catalog.get("candidates",[]):
            self._agent_hand.verify(c,c["binding"])
        return result

    def planning_candidate(self,c):
        self._agent_hand.verify(c,c["binding"])
        return c

    def planning_hand(self,side):
        return self._agent_hand.hands[side]

    def conventions(self):
        result=super().conventions()
        result["synthesis"]="AgentHand from registered geometry, separate execution gate. No offline load proof."
        return result

    def skill(self,name,arguments):
        start=float(self.data.time)
        try:
            from rsi_vision import hand_bindings as bindings
            from .submission import mode
            explicit=mode(self.runtime)=="frames"
            from . import gaze
            if name in ("prepare_grasp","synthesize_grasps"):
                gaze.request(self,arguments)
            plan_entry.validate_request(name,arguments,self.runtime)
            if preview_scope.KEY in arguments:
                require(name=="prepare_grasp","unexpected_preview_scope")
                preview_scope.requested(arguments)
            if name=='estimate_placement_surface':
                require(self.runtime.get('simulation_space')=='vision','vision_session_required','source_mismatch')
                from .support_query import query
                return query(self,arguments)
            from .placement_binding import authorize
            from .palm_option import protect
            protect(name,arguments)
            arguments=authorize(self,name,arguments)
            if name in ("prepare_grasp","grasp_object") and arguments.get("preserve_existing_grasp") is True:
                require(not explicit,"paired_frames_unsupported")
                from .dual_edge import run
                return run(self,name,arguments)
            if name=="grasp_object" and explicit and arguments.get("action","grasp")=="grasp":
                from .submission import execute
                return execute(self,arguments)
            if name=="grasp_object":
                require("frames" not in arguments and "dry_run" not in arguments,"wrong_frame_submission_mode")
            if name in ("synthesize_grasps","inspect_grasp","edit_grasp","plan_grasp_approach","grasp_object"):
                arguments=bindings.route(self,name if name not in ("inspect_grasp","edit_grasp") else "plan_grasp_approach",arguments)
            if name=="lift_grasp":
                from rsi_hybrid.hold_evidence import hand_resources
                side=arguments.get("side",getattr(self,"active_side",None))
                if side in SIDES:
                    resource=hand_resources(self)[side]
                    require(resource.get("state") not in ("free","lost") and
                            resource.get("candidate_contact_at_squeeze") is not False,
                            "missing_required_contact_reobserve","contact_incomplete",hand=resource)
            if name=="preview_held_placement":
                from .continuation import preview_held
                return preview_held(self,arguments)
            if name=="synthesize_grasps":
                return dict(**generate(self,arguments),observation=self.observe())
            if name in ("inspect_grasp","edit_grasp"):
                c=by_id(self,arguments)
                if name=="inspect_grasp":
                    return dict(completed=True,candidate=deepcopy(c),physics_advanced=False)
                view=scene_for(self,c["side"],c)
                result=self._agent_hand.edit(c,view,arguments["edits"])
                save_generation(self,view,arguments,result)
                return result
            if name=="plan_grasp_approach":
                c=by_id(self,arguments)
                gaze.from_candidate(self,c,arguments)
                result=super().skill(name,arguments)
                preview=assess(result,c)
                if preview["executable"]:
                    self._agent_hand.archive.permit(c,*grip_snapshot(self),action(arguments),preview)
                    if explicit:
                        from .submission import offer
                        result["frame_arguments"]=offer(self,c,action(arguments),preview)
                else:self._agent_hand.archive.approvals.pop(c["id"],None)
                checkpoint(self)
                record=dict(phase="preview",time_s=start,request=arguments,preview=preview,
                            permit=self._agent_hand.archive.approvals.get(c["id"]))
                seal(self.output/"hand-audit"/("preview-"+digest(record)+".json"),canonical(record))
                result["provider_preview"]=preview
                if preview.get("change_stance"):
                    result.update(status="closer_stance_recommended",reason=preview["reason"],ready=False,
                        next_skill="build_move_reference",physics_advanced=False)
                return result
            if name=="grasp_object" and arguments.get("action","grasp")=="grasp":
                c=by_id(self,arguments)
                gaze.from_candidate(self,c,arguments)
                check_timing(c,self.hands[c["side"]].profile,arguments.get("time_scale",1.))
                if c["id"] not in self._agent_hand.archive.approvals:
                    req=dict(candidate_id=c["id"],observation_id=arguments["observation_id"],**action(arguments))
                    result=self.skill("plan_grasp_approach",req)
                    require((result.get("provider_preview") or {}).get("executable"),
                            "preview_blocked","no_solution",preview=result.get("provider_preview"))
                self._agent_hand.archive.check_permit(c,*grip_snapshot(self),action(arguments))
                selection=dict(candidate_id=c["id"],submitted=deepcopy(arguments),
                      order=self.synthesis_status.get("rank"),intent_sha256=c["request_sha256"],
                      compiled={p:c[p] for p in PHASES},time_s=start)
                seal(self.output/"hand-audit"/("selected-"+digest(selection)+".json"),canonical(selection))
                result=super().skill(name,arguments)
                seen=set(self.measurements.get("contact_bodies") or [])
                expected=c["constraints"]["required_contact_groups"]
                result.update(contact_observation=dict(stage="end_of_command",time_s=float(self.data.time),
                    measured_bodies=sorted(seen),required_groups=expected,
                    missing_groups=[g for g in expected if not seen.intersection(g)]))
                self.agent_hand_misses.pop(c["side"],None)
                if result.get("completed") and result.get("contact_established") is False:
                    self.agent_hand_misses[c["side"]]=miss_record(self,c)
                    result["continuation"]=dict(lift_allowed=False,reason="missing_required_contacts",
                               recovery_arguments=dict(side=c["side"]) if fresh_miss(self,c["side"],float(self.data.time)) else None)
                feedback=getattr(self,"reference_feedback",{})
                if c["constraints"].get("encoder_closure"):
                    result["encoder_closure"]=deepcopy(feedback.get("encoder_closure",
                                dict(samples=0,reason="correction_not_executed",verified_contact=None)))
                result["selected_id"]=c["id"]
                result["grasp_provider"]="agent_hand"
                return result
            result=super().skill(name,arguments)
            if name=="locate_visible_object" and self.runtime.get("simulation_space")=="vision":
                from .surface_instance import register
                register(self,result)
                gaze.offer(self,result)
            return result
        except Rejection as e:
            return {**e.receipt(),"physics_advanced":float(self.data.time)>start,
                    "error":e.reason,"failed_phase":name,"observation":self.observe()}
