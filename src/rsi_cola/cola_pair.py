"""Optional host-side adapter for a separate MAIN cola_cap deployment.

Use the original skill schema for both sides. The caller owns the lifecycle of
PairSolver. No new exposure, actuation, model or recovery is exposed here.
"""
from copy import deepcopy
from math import isfinite, pi

def schema(hand_candidates):
    result = {
        "description": "Generate two same-frame B74 geometric candidate lists. "
                       "Select both IDs and request bimanual preview separately.",
        "parameters": {
            "type":"object", "additionalProperties":False, "required":["left","right"],
            "properties":{side:deepcopy(hand_candidates["parameters"]) for side in ("left","right")},
        },
    }
    for spec in result["parameters"]["properties"].values():
        spec["properties"]["continuation"] = {
            "type": "object", "additionalProperties": False,
            "description": "For role=turn on the cap only. Object-frame spindle direction and "
                           "signed intended angle in radians. Geometry planning only.",
            "required": ["rotation_axis_object", "rotation_rad"],
            "properties": {
                "rotation_axis_object": {"enum": [[0,0,1],[0,0,-1]]},
                "rotation_rad": {"type":"number", "minimum":-8*pi, "maximum":8*pi,
                                 "not":{"const":0}},
            },
        }
    return result


def check_axis(args):
    """Do not silently reinterpret a turn as a generic three-finger grasp."""
    from rsi_agent_hand.common import require

    turn = (args.get("contact_intent") or {}).get("role") == "turn"
    if not turn:
        require("continuation" not in args, "turn_intent_required")
        return
    require(args.get("object_id") == "cap" and args.get("object_region") == "skirt"
            and args.get("grasp_type") in ("tripod","tip_pinch"), "cap_grip_required")
    c = args.get("continuation")
    require(isinstance(c,dict) and set(c)=={"rotation_axis_object","rotation_rad"},
            "explicit_turn_axis_and_angle_required")
    axis, angle = c["rotation_axis_object"], c["rotation_rad"]
    require(isinstance(axis,list) and all(type(x) in (int,float) for x in axis)
            and axis in ([0,0,1],[0,0,-1]), "cap_spindle_mismatch")
    require(type(angle) in (int,float) and isfinite(angle) and 0<abs(angle)<=8*pi,
            "invalid_turn_angle")


def generate(plant, solver, requests):
    from cola_cap.planning import scene_for
    from rsi_agent_hand.common import digest, require
    from rsi_cola.motion import summary

    require(plant.solver is solver.provider, "wrong_pair_session", "source_mismatch")
    require(set(requests) == {"left","right"}, "two_requests_required")
    require(plant.stamp is not None and plant.command_count == plant.stamp and not plant.host.failure,
            "capture_required", "stale_observation")
    bound = plant.observed
    stamp = plant.stamp
    registrations = {}
    queries = deepcopy(requests)
    for side, args in queries.items():
        check_axis(args)
        name = args["object_id"]
        require(name in ("cap","bottle") and args.get("side") == side, "pair_assignment")
        require(args["observation_id"] == bound.last_id, "wrong_observation", "stale_observation")
        require(name in plant.registrations, "missing_registration", "stale_observation")
        registrations[name] = deepcopy(plant.registrations[name])
    require(len(registrations)==2, "distinct_parts_required")

    def current():
        require(plant.observed is bound and plant.stamp == stamp == plant.command_count
                and not plant.host.failure and bound.capture_time == bound.d.time
                and all(digest(plant.registrations.get(k)) == digest(v) for k,v in registrations.items()),
                "pair_observation_changed", "stale_observation")
        return bound.last_id, bound.capture_time

    def plan():
        current()
        jobs = {side:scene_for(bound, plant.solver, registrations[args["object_id"]], args)
                for side,args in queries.items()}
        answer = solver.generate(jobs,current)
        for side in ("left","right"):
            plant.events.append({"type":"b74","query":jobs[side][1],"answer":answer["sides"][side],
                                 "time":bound.capture_time})
        return answer

    # Use MAIN's existing clock so hold ticks, elapsed planning time and
    # any failure raised during a hold stay visible to the caller.
    answer = plant.during("generate",plan)
    current()
    if answer["completed"] is not True:
        return {"found":False, "status":answer["status"], "sides":answer["sides"]}
    require(answer["frame_id"]==bound.last_id, "stale_pair_answer", "stale_observation")
    return {"found":True, "status":"geometry_only", "observation_id":bound.last_id,
            "joint_preview_required":True, "pair_compute_ms":answer["wall_ms"],
            "sides":{k:summary(plant,answer["sides"][k]) for k in ("left","right")}}
