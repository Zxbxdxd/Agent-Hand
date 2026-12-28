"""Synthetic, non-deployable metrology fixtures. Never load these as a field calibration."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .. import DIGITS, SIDES
from ..calibration import fit, geometry_profile, DEVICE_KEYS
from ..common import digest
from ..preview import bundle, check_row, record_preview
from ..planning import phase_requirements
from ..registry import Registry, Binding
from ..service import Service

ROOT = Path(__file__).resolve().parents[4]
HANDS = ROOT / "data/validation/compact-grip-20261224/deploy/allowlist/hands"


def T(x=0., y=0., z=0., angle=0.):
    t = np.eye(4)
    t[:3, 3] = x, y, z
    t[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    return t.tolist()


def measurement_inputs(side):
    raw = json.loads((HANDS/side/"profile.json").read_bytes())
    base = geometry_profile(raw)
    identity = dict(side=side, device_id="fixture-"+side, hardware="mock-1", firmware="mock-1",
                    maintenance_epoch=1, **{k: base[k] for k in ("drive_names", "device_order", "model_sha256",
                                                                 "profile_sha256")})
    def records(label, values):
        cases = []
        for direction in ("opening", "closing"):
            for j, value in enumerate(values):
                rad = np.asarray(base["upper_rad"])*value
                t = (j+1)*40_000_000
                cases.append(dict(sample_ref=label+direction+str(j), device_id=identity["device_id"],
                                  side=side, drive_names=base["drive_names"], device_order=base["device_order"],
                                  unloaded=True, write="confirmed", direction=direction,
                                  normalized=[value]*6, reference_rad=rad.tolist(), sent_rad=rad.tolist(),
                                  measured_rad=(rad-(.002 if direction == "closing" else -.002)).tolist(),
                                  sent_ns=t, response_ns=[t+10_000_000]*6, speed_rad_s=[.2]*6))
        return cases
    geometry = dict(wrist_T_palm=T(.03), palm_T_marker=T(.01), housing_m=[.02, 0, 0],
                    contact_regions_m={d: [.04, .01*i, 0.] for i, d in enumerate(DIGITS)},
                    side=side, source_ref="synthetic-geometry", order="xyzw")
    reference = dict(geometry, source_ref="synthetic-validation")
    config = dict(source="math_fixture", domain="fixture", calibration_version="fixture-1",
                  generated_ns=10, valid_until_ns=1_000_000_000_000, directions=[1]*6, minimum_travel=.9,
                  limits=dict(mapping_rad=.001, residual_rad=.002, latency_ns=500_000,
                              geometry_m=.001, geometry_rad=.01))
    return (base, identity, records("fit", [0., .25, .75, 1.]),
            records("validate", [.1, .5, .9]), geometry, reference, config)


@lru_cache(maxsize=2)
def profile(side):
    return fit(*measurement_inputs(side))["profile"]


def rules(p, family="tripod"):
    return dict(validation_ref="synthetic-only", profile_sha256=digest(p),
                grasp_type=family, side=p["side"], min_window_ns=60_000_000,
                min_contact_ns=20_000_000, max_pose_gap_ns=300_000_000, gap_m=.002,
                limit_rad=.005, drift_m=.003, drift_rad=.025, min_move_m=.004,
                min_move_rad=.04, slip_duration_ns=50_000_000, enter_rad=[.02]*6, exit_rad=[.012]*6,
                correction={k: dict(increment_rad=.006, maximum_rad=.012, covered_gap_m=.004,
                                    source_ref="synthetic-only") for k in p["drive_names"]})


def register(store, name="cup", region="body", t=None, hand_frames=SIDES, frame_ns=None):
    b = store.binding
    stamp = frame_ns if frame_ns is not None else 1_000_000_000+b.state*100_000_000
    row = dict(instance_id=name+"-first", object_id=name, frame_id=b.frame, observation_id=b.observation,
               world_T_object=t or T(), regions={region: digest(name+region)}, cad_sha256=digest(name+"cad"),
               source="sam3_wapr_rgbd", calibration="current", pose_source="current",
               depth_ns=stamp, frame_ns=stamp, clock="fixture_clock", rotation_observable=True,
               position_error_m=.0005, angle_error_rad=.001, hand_frames={s: b.frame for s in hand_frames})
    store.publish("object", name, row)
    return dict(object_id=name, observation_id=b.observation, region=region)


def session(*, tools_digest=None):
    b = Binding("test-session", digest("v2"), tools_digest or digest("test-tools"), digest("solver"), digest("room"),
                *(profile(s)["model_sha256"] for s in SIDES), *(digest(profile(s)) for s in SIDES),
                digest("fixture-feedback"), "F0", "O0", 0, "same_world")
    s = Registry(b, domain="fixture")
    for side in SIDES:
        s.publish("rules", side+"-rules", rules(profile(side)))
    advance(s, 0)
    return s


def advance(store, state):
    if state:
        store.transition(state=state, frame="F"+str(state), observation="O"+str(state))
    for side in SIDES:
        store.publish("profile", side, profile(side))


def fixture_candidate(s, cid, obj, side="right", *, distance=.1):
    # A trusted test double for the planner's input. Not passed to a B74 archive.
    p = profile(side)
    rows = [dict(stage=k, time_s=(i+1)*.5, xyz_m=[0, distance, 0], orientation_xyzw=[0, 0, 0, 1],
                 drive_names=p["drive_names"], joints_rad=[.4]*6)
            for i, k in enumerate(("pregrasp", "grasp", "squeeze"))]
    c = dict(candidate_id=cid, side=side, object_ref=obj, instance_id=obj["object_id"]+"-first",
             binding=s.binding.key(), contact_groups=[["thumb"], ["index", "middle"]],
             path=rows, parent_id=None, local_checked=True, score=.62, margin_rad=.04,
             source="synthetic", profile_ref=side, grasp_type="tripod", contacts=["thumb", "index", "middle"])
    s.publish("candidate", cid, c)
    return c


def request(name, **kw):
    return dict(schema="agent-hand/2", request_id="r-"+name, operation=name, **kw)


def evaluate(cid, side="right", continuation=None, other=None):
    partner = "left" if side == "right" else "right"
    return request("evaluate_grasp", candidate_id=cid, continuation=continuation or [
        dict(phase="lift", side=side, direction=[0., 0., 1.], frame="world", distance_m=.07)],
        constraints={side: {"role": "manipulate"}, partner: other or {"role": "free"},
                     "forbidden_contacts": ["forearm"], "preserved_contacts": ["thumb", "index"]})


def preview(store, req, extra=(), omit=()):
    d = bundle(store.view(), req)
    side = d["side"]
    other = d["constraints"]["left" if side == "right" else "right"]
    rows = []
    for i, step in enumerate(d["continuation"]):
        for k in sorted(phase_requirements(step, other)-set(omit)):
            rows.append(check_row(k, "pass", side="both", source="synthetic_kinematics", segment=i))
    rows.extend(extra)
    return record_preview(store, req, dict(d, checks=rows, evidence_refs=["synthetic-preview"]))


def feedback(s, obj, *, side="right", candidate="cup-R", digits=("thumb", "index", "middle"),
             phase="holding", history=(), palm=None, epoch=None, separated=False):
    p = profile(side)
    b = s.binding
    stamp = 1_000_000_000+b.state*100_000_000
    common = dict(side=side, drive_names=p["drive_names"], grasp_epoch=epoch or side+"-grip")
    commands, samples = {}, []
    for j in range(5):
        paired = stamp-(4-j)*10_000_000
        r = "command-"+str(j)
        commands[r] = dict(common, sent_rad=[.42]*6, speed_rad_s=[.2]*6, direction="closing",
                           submitted=True, submit_seq=100+j, clock="fixture_clock", sent_ns=paired-10_000_000,
                           write="confirmed", delivered=True)
        measured = [.418-(.05 if d in digits else 0.) for d in ("thumb", *DIGITS)]
        samples.append(dict(common, hand_profile_ref=side, sample_seq=20+j, command_ref=r, measured_rad=measured,
                            validity="valid", source="synthetic", source_clock="synthetic_hand",
                            source_ns=paired-2000, paired_ns=paired, received_ns=paired+500))
    return dict(common, samples=samples, commands=commands, device={k: p[k] for k in DEVICE_KEYS},
                hand_profile_ref=side, baseline_ref=side+"-rules", domain="fixture", now_ns=stamp+10_000,
                frame_id=b.frame, object_ref=obj, state=b.state, instance_id=obj["object_id"]+"-first",
                source_clock="synthetic_hand", source="synthetic", history=list(history), candidate_id=candidate,
                sync=dict(paired_clock="fixture_clock", max_gap_ns=12_000_000, max_age_ns=50_000_000,
                          max_pair_skew_ns=2_000_000), grasp_type="tripod", phase=phase,
                dispatch="confirmed", terminal_known=True, fault=False, separation_measured=separated,
                contact_mode="opposition", expected_digits=["thumb", "index", "middle"],
                digit_gaps_m=dict.fromkeys(DIGITS, .001), opposing_geometry=True,
                palm_clock="fixture_clock", palm_ns=stamp, palm_fk=palm or T(), fk_source="measured",
                position_error_m=.0005, angle_error_rad=.001, relative_mode="fixed",
                other_hand=dict(role="free", verified=True), load_test=dict(criterion_ref="synthetic-lift",
                unassisted=True, clear_of_support=True, minimum_lift_m=.052,
                epoch=common["grasp_epoch"], instance_id=obj["object_id"]+"-first"))


def read_grip(store, w, name=None):
    ref = name or w["side"]+"-window-"+str(store.binding.state)
    store.publish("feedback", ref, w)
    req = request("inspect_grip", object_ref=w["object_ref"], side=w["side"], feedback_ref=ref,
                  baseline_ref=w["baseline_ref"])
    return Service(store).compute(req, remaining_ms=500)


def holding():
    s = session()
    before = register(s)
    start = read_grip(s, feedback(s, before))
    advance(s, 1)
    obj = register(s, t=T(z=.07))
    end = read_grip(s, feedback(s, obj, palm=T(z=.07), history=[start["evidence_ref"]]))
    return s, obj, start, end
