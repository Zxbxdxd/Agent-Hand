"""Closed request vocabulary. Only IDs and intent may cross from a task into the host."""
from __future__ import annotations

from functools import lru_cache

from . import VERSION, REVISION, SIDES, DIGITS
from .common import canonical, check, clone, digest

ID = {"type": "string", "minLength": 1, "maxLength": 192, "pattern": r"^[^\s\x00-\x1f]+$"}
N = {"type": "number", "minimum": -10000, "maximum": 10000}
POS = {"type": "number", "minimum": 0, "maximum": 10000}
BOOL = {"type": "boolean"}
SIDE = {"enum": list(SIDES)}
DIGIT = {"enum": [*DIGITS, "palm"]}
PHASES = ("approach", "pregrasp", "grasp", "squeeze", "lift", "carry", "hold", "pull",
          "rotate", "push", "insert", "place", "release", "withdraw", "transfer", "adjust")
ROLES = ("free", "manipulate", "hold", "carry", "stabilize", "receive", "support", "push")
RELATIONS = ("co_carry", "symmetric", "stabilize_manipulate", "carry_manipulate",
             "handover", "palm_support")


def obj(properties, required=None):
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": list(properties if required is None else required)}


def arr(items, low=1, high=32, unique=False):
    return {"type": "array", "items": items, "minItems": low, "maxItems": high, "uniqueItems": unique}


def nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


IDS = arr(ID, 1, 24, True)
V3 = arr(N, 3, 3)
OBJECT = obj(dict(object_id=ID, observation_id=ID, region=ID))
ROLE = obj(dict(role={"enum": list(ROLES)}, grip_ref=ID, keep_upright=BOOL, support_ref=ID,
                max_tilt_rad=POS), ["role"])
CONSTRAINTS = obj(dict(left=ROLE, right=ROLE, avoid=IDS, clearance_m=POS,
                       forbidden_contacts=IDS, preserved_contacts=IDS,
                       max_tilt_rad=POS, require_visibility=BOOL), ["left", "right"])
STEP = obj(dict(phase={"enum": list(PHASES)}, side=SIDE, object_ref=OBJECT,
                axis_ref=ID, rotation_rad=N, path_ref=ID, support_ref=ID,
                frame={"enum": ["object", "world", "palm"]}, direction=V3,
                distance_m=POS, tolerance_rad=POS, tolerance_m=POS, duration_s=POS),
           ["phase"])
CONTINUATION = arr(STEP)
HAND = obj(dict(side=SIDE, candidate_ids=arr(ID, 0, 24, True), object_ref=OBJECT, role={"enum": list(ROLES)},
                grip_ref=ID, support_ref=ID), ["side", "object_ref", "candidate_ids", "role"])
GOAL = obj(dict(kind={"enum": ["turn", "shift_contacts", "handover", "adjust"]},
                rotation_rad=N, target_digits=arr(DIGIT, 1, 6, True),
                receiver_grip_ref=ID, wrist_ref=ID, other_grip_ref=ID),
           ["kind"])
BOUND = obj(dict(drive=ID, lower_rad=N, upper_rad=N))
OPERATIONS = {
    "evaluate_grasp": ("Evaluate a bound candidate through the requested stages. Unknown remains unchecked.",
                       dict(candidate_id=ID, continuation=CONTINUATION, constraints=CONSTRAINTS)),
    "inspect_grip": ("Read measured finger, hand and object evidence for this grasp epoch.",
                     dict(side=SIDE, object_ref=OBJECT, feedback_ref=ID, baseline_ref=nullable(ID))),
    "inspect_slip": ("Compare measured palm-relative poses, preserving clock and registration gaps.",
                     dict(side=SIDE, object_ref=OBJECT, grasp_epoch=ID, evidence_refs=arr(ID, 2, 64, True))),
    "refine_grasp": ("Propose bounded changes to named active drives. A fresh preview is required.",
                     dict(candidate_id=ID, grip_ref=ID, allowed_drives=arr(ID, 1, 6, True),
                          adjustment_bounds=arr(BOUND, 1, 6, True))),
    "plan_regrasp": ("Describe guarded contact transitions without dispatch.",
                     dict(object_ref=OBJECT, grip_ref=ID, preserved_contacts=arr(DIGIT, 1, 6, True),
                          support_ref=nullable(ID), goal=GOAL)),
    "generate_bimanual_grasps": ("Pair two explicitly requested B74 candidate sets. Require a joint preview.",
                                  dict(left_request=HAND, right_request=HAND,
                                       relation={"enum": list(RELATIONS)}, continuation=CONTINUATION)),
    "evaluate_release": ("Check support or receiver evidence, opening and withdrawal.",
                         dict(grip_ref=ID, target_ref=ID, support_ref=nullable(ID), withdrawal=ID,
                              release_mode={"enum": ["place", "handover", "articulated", "palm"]})),
    "explain_grasp_failure": ("Explain recorded evidence and missing checks. No retry.",
                              dict(request_ref=ID, candidate_refs=arr(ID, 0, 24, True),
                                   preview_ref=nullable(ID), execution_ref=nullable(ID))),
}


def tools():
    return clone({name: dict(description=description, parameters=obj(props))
                  for name, (description, props) in OPERATIONS.items()})


def request_schema(name):
    return obj(dict(schema={"const": VERSION}, operation={"const": name}, request_id=ID,
                    **OPERATIONS[name][1]))


def capabilities():
    return dict(schema=VERSION, revision=REVISION, operations=list(OPERATIONS),
                tool_contract=digest(tools()), required_host=["binding", "monotonic_budget"],
                optional_sources=["verified_b74", "confirmed_writes", "paired_encoders", "palm_fk",
                                  "same_frame_registration", "calibrated_tactile", "body_preview"],
                writes=False, capture=False, motion_authorized=False, signs_plans=False,
                simulation_only=True, production_selected=False)


def negotiate(required, optional, available):
    known = set(OPERATIONS)
    enabled = set(available) & known
    missing = sorted(set(required) - enabled)
    return dict(status="unsupported_capability" if missing else "completed",
                missing=[dict(name=name, owner="AgentHand/Toolkit" if name in known else "host")
                         for name in missing],
                optional_missing=sorted(set(optional) - enabled),
                available=sorted((set(required) | set(optional)) & enabled),
                motion_authorized=False)


@lru_cache(maxsize=8)
def validator(name):
    from jsonschema import Draft7Validator
    return Draft7Validator(request_schema(name))


def validate(req):
    check(type(req) is dict, "object_required")
    name = req.get("operation")
    check(type(name) is str and name in OPERATIONS, "unsupported_capability", "unsupported_capability")
    check(len(canonical(req)) <= 65536, "oversize_request")
    error = next(validator(name).iter_errors(req), None)
    check(error is None, "schema_mismatch", path=list(error.path) if error else [],
          rule=error.validator if error else None)
    if name == "generate_bimanual_grasps":
        for hand in (req["left_request"],req["right_request"]):
            check(hand["candidate_ids"] or (hand["role"] in ("carry","hold","stabilize")
                  and hand.get("grip_ref")), "missing_candidate_or_hold")
    for i, step in enumerate(req.get("continuation", [])):
        check(("direction" in step) == ("distance_m" in step)
              and ("direction" not in step or "frame" in step), "direction_frame", segment_index=i)
        check(("axis_ref" in step) == ("rotation_rad" in step), "axis_rotation", segment_index=i)
        check("direction" not in step or "axis_ref" not in step, "ambiguous_motion", segment_index=i)
        check("path_ref" not in step or not ({"direction", "axis_ref"} & step.keys()),
              "ambiguous_motion", segment_index=i)
    return name
