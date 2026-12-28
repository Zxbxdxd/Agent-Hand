"""Derive the isolated draft-07 hand contracts. No production catalog writes."""
from .. import DIGITS, VERSION
from ..contract import (
    ID, N, POS, BOOL, SIDE, OBJECT, V3, CONTINUATION, OPERATIONS, obj, arr, nullable, request_schema,
)

DRAFT = "http://json-schema.org/draft-07/schema#"
INT = {"type": "integer", "minimum": 0}
FLOAT = {"type": "number"}
NONNEG = {"type": "number", "minimum": 0}
TEXT = {"type": "string"}
LIST = arr(TEXT, 0, 4096)
NO = {"const": False}
YES = {"const": True}
UNKNOWN = {"type": "null"}
Q = arr(N, 4, 4)
Q6 = arr(N, 6, 6)
DEVICE = arr(ID, 6, 6, True)
M4 = arr(arr(N, 4, 4), 4, 4)
STATUS = {"enum": ["pass", "fail", "unknown", "not_applicable"]}
STABILITY = {"enum": ["unknown", "stable_hold", "slip_suspected", "slipping"]}
GRIP = {"enum": ["unknown", "no_contact", "contact_likely", "grasp_established", "load_verified", "contact_lost"]}
PHASE = {"enum": ["open", "approaching", "closing", "holding", "releasing", "released", "unknown"]}
HOST_ROLE = obj(dict(role=ID, verified=BOOL, grip_ref=ID), ["role","verified"])
REGEX = "^[A-Za-z0-9_\\-.:/]+$"


def fields(schema, names):
    return {key: schema for key in names.split()}


def mapping(value, name=REGEX):
    return {"type": "object", "patternProperties": {name: value}, "additionalProperties": False}


def struct(required, **optional):
    return obj(dict(required, **optional), required)


def ref(key):
    return {"$ref": "#/definitions/"+key}


def requests():
    return {"$schema": DRAFT, "title": VERSION+" compute request",
            "oneOf": [request_schema(name) for name in OPERATIONS]}


def outputs():
    drive = obj(dict(residual_rad=nullable(N), blocked=nullable(BOOL), paired_error_ns={"type": "integer"},
                     margin_rad=nullable(N), valid_ns=INT))
    digit = obj(dict(drives=arr(ID, 1, 6), gap_m=nullable(N), expected=BOOL))
    base = dict(schema={"const": VERSION}, request_id=nullable(TEXT), operation=nullable(ID),
                motion_authorized=NO, physics_advanced=NO, missing=LIST, unchecked=LIST, elapsed_ms=NONNEG,
                budget_ms=NONNEG, budget_remaining_ms=NONNEG, deadline_exceeded=BOOL)
    term = obj(dict(raw=FLOAT, scale=FLOAT, normalization=TEXT, weight=FLOAT, source=TEXT, contribution=FLOAT))
    rank = obj(dict(version=ID, terms=mapping(term), total=FLOAT))
    check = struct(dict(domain=ID, status=STATUS, side=ID, source=TEXT, segment_index=INT,
                        reason=nullable(TEXT), measured=nullable(FLOAT), limit=nullable(FLOAT),
                        unit=nullable(TEXT), margin=nullable(FLOAT), direction=nullable(TEXT), evidence_refs=LIST),
                   obstacle=TEXT, at_rotation_rad=N, interval=arr(N, 2, 2), adjustable=LIST, tick=INT,
                   link=TEXT, raw_code=TEXT, segment_label=TEXT, axis=TEXT, at_time_s=NONNEG,
                   phase=ID, candidate_id=ID)
    stage = obj(dict(phase=ID, segment_index=INT, status=STATUS, missing=LIST,
                     world_T_palm_hypothesis=M4, checks=arr(ref("check"), 0, 512)))
    feasibility = obj(dict(**fields(STATUS, "local_contact approach continuation other_hand body_preview release overall"),
                           first_failure=nullable(ref("check")), unchecked=LIST, not_applicable=mapping(TEXT)))
    pair = dict(pair_id=ID, left=ID, right=ID, left_source=ID, right_source=ID, left_T_right=M4, palm_separation_m=NONNEG, score=FLOAT,
                terms=obj(dict(left=FLOAT, right=FLOAT)), issued_plan=NO)
    issue = obj(dict(stage=TEXT, reason=TEXT, source=TEXT, side=nullable(TEXT), object_ref=nullable(OBJECT),
                     candidate_id=nullable(ID), segment_index=nullable(INT), original_segment=nullable({"type":["string","integer"]}),
                     tool_sequence=nullable(INT), measured=nullable(FLOAT), limit=nullable(FLOAT), unit=nullable(TEXT),
                     margin=nullable(FLOAT), evidence_refs=LIST, missing=LIST, alternatives=LIST, adjustable=LIST,
                     budget_remaining=NONNEG, raw_code=nullable({"type":["string","integer"]}), obstacle=nullable(TEXT)))
    reach = obj(dict(segment_index=INT, side=SIDE, fixed_shoulder=obj(dict(scope=ID, measured_start_m=POS,
           maximum_distance_m=POS, maximum_at_rad=N, reach_m=POS, margin_m=N, first_unreachable_rad=nullable(N),
           motion_authorized=NO, arm_ik_checked=NO, minimum_3d_shift_m=POS)),
           horizontal=struct(dict(scope=ID,no_yaw_or_height_change=YES,tolerance_m=POS,motion_authorized=NO,
           unchecked=LIST,status=ID,constraints=INT),reason=ID,shift_world_xy_m=arr(N,2,2),
           lower_bound_m=POS,worst_residual_m=N)))
    successful = {
        "evaluate_grasp": dict(candidate_id=ID, reach_hints=arr(reach,0,32), feasibility=feasibility, failures=arr(ref("check"), 0, 512),
            stages=arr(stage, 0, 32), minimum_margins=mapping(FLOAT), full_previews=INT, preview_ref=nullable(ID),
            suggestions=LIST, ranking=rank, search_complete=BOOL),
        "inspect_grip": dict(side=SIDE, object_id=ID, grasp_epoch=ID, phase=PHASE, grip=GRIP, stability=STABILITY,
            digits=obj({d: {"enum": ["unknown", "no_residual", "obstructed", "contact_likely"]} for d in DIGITS}),
            digit_evidence=mapping(digit), drives=mapping(drive), opposition=nullable(BOOL),
            contact_group_satisfied=nullable(BOOL), object_following=nullable(BOOL), load_verified=nullable(BOOL),
            measured_force_N=nullable(NONNEG), measured_lift_m=nullable(N), obstructed=LIST,
            evidence_refs=LIST, submission=nullable(INT), command_refs=LIST, duration_ns=INT, last_paired_ns=INT,
            valid_until_ns=INT, recommended_action=ID, evidence_ref=ID),
        "inspect_slip": dict(stability=STABILITY, span_ns=INT, translation_m=POS, rotation_rad=nullable(POS),
            peak_translation_m=POS, peak_rotation_rad=nullable(POS), delta_palm_m=V3, translation_limit_m=POS,
            rotation_limit_rad=POS, object_following=nullable(BOOL), first_excess=nullable(INT), unobservable=LIST,
            detection_span_ns=nullable(INT), measured_lift_m=N, side=SIDE, grasp_epoch=ID,
            evidence_refs=LIST, contact_lost=BOOL),
        "refine_grasp": dict(candidate_id=ID, parent_id=ID, delta_rad=mapping(N), coupling_delta_rad=mapping(N),
            preserved_digits=LIST, unchanged_drives=LIST, other_hand=HOST_ROLE, duration_delta_s=POS,
            minimum_margin_rad=N, preview_required=YES, requirements=LIST, evidence_refs=LIST),
        "plan_regrasp": dict(kind=ID, steps=arr(obj(dict(step=ID, preconditions=LIST, completion=LIST,
            on_failure=ID, motion_authorized=NO)), 0, 16), support=ID, rotation=nullable(obj(dict(
            requested_rad=N, available_rad=POS, proposed_rad=N, requires_another_review=BOOL))),
            preserved_contacts=LIST, proposed_unload=LIST, proposed_contacts=LIST, preview_required=YES,
            other_hand=HOST_ROLE, evidence_refs=LIST),
        "generate_bimanual_grasps": dict(relation=ID, pairs=arr(obj(dict(pair, joint_status=STATUS, missing=LIST,
            preview_required=BOOL)), 0, 576), rank=LIST, failures=arr(struct(dict(pair, reason=ID, segment_index=INT),
            margin_m=N, conflicts=arr(ref("check"))), 0, 576), search_complete=BOOL, searched=INT, unsearched=INT,
            full_previews=INT, stop_reason=ID, simultaneous=nullable(obj(dict(duration_ns=INT, verified=BOOL))),
            source_release_allowed=NO, preserved_grips=LIST, preview_required=BOOL),
        "evaluate_release": dict(release_mode=ID, eligible_for_host_review=YES, physically_released=UNKNOWN,
            opening_clearance_m=N, withdrawal_clearance_m=N, evidence_refs=LIST, pending=LIST),
        "explain_grasp_failure": dict(first_failure=nullable(ref("issue")), failures=arr(ref("issue"), 0, 512),
            solver_called=nullable(BOOL), dispatch=ID, completed_prefix=nullable(INT), terminal_known=nullable(BOOL),
            raw_code=nullable({"type":["string","integer"]}), locked=BOOL, automatic_retry=NO, alternatives=LIST),
    }
    alternatives = []
    for name, data in successful.items():
        declaration = dict(base, operation={"const": name}, request_id=ID, status={"const":"completed"}, **data)
        required = set(declaration)
        if name == "plan_regrasp":
            required -= {"rotation", "preserved_contacts", "proposed_unload", "proposed_contacts", "other_hand"}
        alternatives.append(obj(declaration, sorted(required)))
    errors = dict(base, status={"enum": ["unsupported_capability", "invalid_request", "stale_binding",
                       "insufficient_evidence", "budget_exhausted", "blocked", "source_mismatch"]}, reason=TEXT)
    alternatives.append(struct(errors, details=struct({}, path={"type":"array"}, rule=nullable(TEXT),
        drive=ID, unit=ID, measured=N, limit=N, margin=N, segment_index=INT, gaps=arr(arr(INT,2,2),0,512)),
        search_complete=NO, searched=INT, unsearched=INT, full_previews=INT, failures={"type":"array"}))
    return {"$schema": DRAFT, "title": VERSION+" computation receipt", "definitions": {
            "check": check, "issue": issue}, "oneOf": alternatives}


def objects():
    cmd = obj(dict(side=SIDE, drive_names=DEVICE, grasp_epoch=ID, submitted=BOOL, submit_seq=INT,
                   write=ID, delivered=BOOL, clock=ID, sent_ns=INT, sent_rad=Q6, speed_rad_s=Q6,
                   direction={"enum": ["opening", "closing"]}))
    sample = obj(dict(side=SIDE, drive_names=DEVICE, grasp_epoch=ID, hand_profile_ref=ID, sample_seq=INT,
                      command_ref=nullable(ID), measured_rad=nullable(arr(nullable(N), 6, 6)), validity=ID,
                      source=ID, source_clock=ID, source_ns=INT, paired_ns=INT, received_ns=INT))
    identity = obj(dict(side=SIDE, device_id=ID, hardware=ID, firmware=ID,
                        maintenance_epoch=INT, model_sha256=ID, profile_sha256=ID,
                        drive_names=DEVICE, device_order=DEVICE))
    win = struct(dict(side=SIDE, drive_names=DEVICE, grasp_epoch=ID, samples=arr(sample,1,512), commands=mapping(cmd),
           device=identity, hand_profile_ref=ID, baseline_ref=nullable(ID), domain={"enum":["fixture","simulation"]},
           now_ns=INT, frame_id=ID, object_ref=OBJECT, state=INT, instance_id=ID, source_clock=ID, source=ID,
           history=arr(ID,0,63,True), candidate_id=ID, sync=obj(dict(paired_clock=ID, max_gap_ns=INT,
           max_age_ns=INT, max_pair_skew_ns=INT)), grasp_type=ID, phase=PHASE, dispatch=ID,
           terminal_known=BOOL, fault=nullable({"type":["boolean","string"]}), contact_mode=ID,
           expected_digits=LIST, relative_mode=ID),
           palm_clock=ID, palm_ns=INT, palm_fk=nullable(M4), fk_source=ID, position_error_m=POS,
           angle_error_rad=POS, digit_gaps_m=mapping(nullable(N)), opposing_geometry=nullable(BOOL),
           other_hand=HOST_ROLE, separation_measured=BOOL, empty_closure_observed=BOOL,
           bar_captured=BOOL, palm_contact_observed=BOOL, palm_in_region=BOOL,
           tactile=obj(dict(valid=BOOL, calibration_sha256=ID, side=SIDE, device_id=ID,
                            clock=ID, paired_ns=INT, force_N=NONNEG)),
           load_test=obj(dict(criterion_ref=ID, unassisted=BOOL, clear_of_support=BOOL, minimum_lift_m=POS,
                              epoch=ID, instance_id=ID)))
    wp = obj(dict(stage={"enum":["pregrasp","grasp","squeeze"]}, time_s=POS, xyz_m=V3,
                  orientation_xyzw=Q, drive_names=DEVICE, joints_rad=Q6))
    candidate = obj(dict(candidate_id=ID, side=SIDE, effector_frame={"const":"hand_base"},
                         reference_frame={"const":"object"}, waypoints=arr(wp,3,96),
                         required_contacts=arr(LIST), forbidden_contacts=LIST, preserved_contacts=LIST,
                         object_ref=OBJECT, evaluated_state=ID, trajectory_digest=ID))
    binding = obj(dict(**fields(ID, "session program tools solver scene left_model right_model left_calibration "
                       "right_calibration feedback frame observation world"), state=INT, generation=INT))
    return {"$schema":DRAFT, "title":"Host-only data objects", "definitions": {
        "Binding":binding, "ObjectRef":OBJECT, "HandIdentity":identity, "FeedbackWindow":win,
        "Command":cmd, "Sample":sample, "Waypoint":wp, "PreviewInput":candidate,
        "Continuation":CONTINUATION, "PreviewCheck":outputs()["definitions"]["check"]}}


def calibration():
    group = obj(dict(baseline_rad=Q6, noise_rad=Q6, delay_ns=arr(INT,6,6), speed_min=Q6, speed_max=Q6))
    geometry = obj(dict(wrist_T_palm=M4, palm_T_marker=M4, housing_m=V3,
                    contact_regions_m=obj({d: V3 for d in DIGITS}), side=SIDE, source_ref=ID, order={"const":"xyzw"}))
    stats = obj(dict(p50=Q6, p95=Q6, maximum=Q6))
    metrics = obj(dict(mapping_rad=stats, residual_rad=stats, latency_ns=stats))
    validation = obj(dict(passed=BOOL, train_n=INT, validation_n=INT, train_digest=ID, validation_digest=ID,
        config={"type":"object"}, independent_geometry=ID, worst_distance_m=POS, worst_angle_rad=POS,
        errors=obj(dict(opening=metrics, closing=metrics))))
    record = dict(objects()["definitions"]["HandIdentity"]["properties"], schema={"const":"revo2-evidence-profile/2"},
        domain={"enum":["fixture","simulation","field"]}, digits=obj({d:arr(ID,1,6) for d in DIGITS}),
        joint_limits=mapping(arr(N,2,2)), coupling=mapping(obj(dict(joint=ID, multiplier=N, offset=N))),
        lower_rad=Q6, upper_rad=Q6, max_speed_rad_s=Q6, qualified=BOOL, missing=LIST, geometry=geometry,
        zero_rad=Q6, span_rad=Q6, valid_low=Q6, valid_high=Q6, directions=arr({"enum":[1,-1]},6,6),
        dynamic=obj(dict(opening=group, closing=group)), hysteresis_rad=Q6, calibration_version=ID,
        generated_ns=INT, valid_until_ns=INT, previous=nullable(ID), source=TEXT, validation=validation)
    tactile = obj(dict(calibration_sha256=ID, start_ns=INT, end_ns=INT, max_N=NONNEG))
    return {"$schema":DRAFT, **obj(dict(sha256=ID, profile=struct(record, tactile=tactile)))}
