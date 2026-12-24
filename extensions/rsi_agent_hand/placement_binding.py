"""State-bound preview arguments for both providers. An observation change voids the preview."""
from contextlib import contextmanager
from copy import deepcopy

from . import SIDES
from .common import digest,require,rigid


@contextmanager
def selected_for_read(session,side):
    """A preview may inspect the other grip, but cannot silently switch the live control slot."""
    from rsi_vision import hand_bindings as mux
    require(side in SIDES,"placement_side")
    slot=getattr(session,"_other_grasp",None)
    changing=bool(slot and slot["side"]==side)
    if changing:
        missing=object()
        saved={name:getattr(session,name,missing) for name in mux.FIELDS}
        candidates=session.catalog["candidates"]
        held=session.robot.held_object_reference
    try:
        if changing:mux.select(session,side)
        yield
    finally:
        if changing:
            for name,val in saved.items():
                if val is not missing:setattr(session,name,val)
                elif hasattr(session,name):delattr(session,name)
            session.catalog["candidates"]=candidates
            session._other_grasp=slot
            session.robot.held_object_reference=held


def registrations(session):
    from rsi_vision.identity import verified_pose
    output={}
    for key,view in sorted(session.visual_objects.items()):
        if key==session.manipulation_id or not view:continue
        oid=view.get("observation_id")
        if not verified_pose(view,key,oid):continue
        output[key]=dict(observation_id=oid,identity=deepcopy(view["identity"]),
                         world_T_object=rigid(view["world_T_object"]).tolist(),source=view["source"])
    return output


def signature(session,side):
    """Only validated registration, controller bindings and robot encoders. No object truth query."""
    held=getattr(session.robot,"held_object_reference",None) or {}
    require(held.get("side")==side and held.get("candidate_id")==session.candidate_reference
        and held.get("stable_hold") and "hand_T_object" in held,"placement_grip_changed","stale_preview")
    hands={}
    for arm,h in session.hands.items():
        hands[arm]=dict(actual=session.data.qpos[h.qadr].tolist(),command=h.state["command"].tolist(),
                  target=h.state["target"].tolist(),palm=session.hand_tf(arm).tolist())
    other=getattr(session,"_other_grasp",None) or {}
    poses={name:session.robot.body_tf(name).tolist() for name in
          ("pelvis","left_ankle_roll_link","right_ankle_roll_link","torso_link")}
    return dict(side=side,candidate_id=session.candidate_reference,object_id=session.manipulation_id,
         time_s=float(session.data.time),stance=poses,hands=hands,
         relative=rigid(held["hand_T_object"]).tolist(),other_candidate=other.get("candidate_reference"),
         other_object=other.get("manipulation_id"),registrations=registrations(session))


def bind_offers(session,side,rows):
    snapshot=signature(session,side)
    state=digest(snapshot)
    offers=dict(getattr(session,"_observed_place_offers",{}))
    for row in rows:
        cmd=row.get("place_arguments")
        if not cmd:continue
        from .surface_instance import TOKEN
        condition=row.pop(TOKEN,None)
        material=dict(command=cmd,snapshot=state)
        if condition is not None:material["surface_review"]=condition
        code=digest(material)
        offers[code]=dict(request=digest(cmd),state=state,side=side)
        if condition is not None:
            offers[code]["surface_review"]=condition
        if "support_review" in row:
            from .held_cad import proof
            offers[code]["reviewed_payload"]=proof(session)
        cmd["placement_preview_id"]=code
    # At most 8 full previews. Keep rollback sessions independent.
    session._observed_place_offers=dict(list(offers.items())[-48:])
    return dict(state=state,registered={k:v["observation_id"] for k,v in snapshot["registrations"].items()},
        capture_is_current=None,refresh="A new observation, stance, hand state or simulation time requires a fresh preview.")


def authorize(session,name,arguments):
    """An unguarded explicit target retains the original direct-placement protocol."""
    if "placement_preview_id" not in arguments:return arguments
    require(name=="grasp_object" and arguments.get("action")=="place",
            "placement_preview_requires_place","invalid_request")
    command=dict(arguments)
    token=command.pop("placement_preview_id")
    require(type(token) is str and len(token)==64,"invalid_placement_id","source_mismatch")
    record=getattr(session,"_observed_place_offers",{}).get(token)
    require(record,"unknown_placement_preview","stale_preview")
    require(command.get("side")==record["side"] and digest(command)==record["request"],
            "placement_command_changed","source_mismatch")
    with selected_for_read(session,record["side"]):
        if "surface_review" in record:
            from .surface_instance import recheck
            recheck(session,record["surface_review"])
        if "reviewed_payload" in record:
            from .held_cad import proof
            require(proof(session)==record["reviewed_payload"],"held_payload_changed","stale_preview")
        require(record["state"]==digest(signature(session,record["side"])),
                "placement_scene_changed","stale_preview",next_skill="preview_held_placement")
    return command
