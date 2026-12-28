"""T02/03/05/06/07/09/10: compare diagnostics separately from task acceptance."""
from concurrent.futures import ThreadPoolExecutor
import unittest

from ..common import Budget, Decline
from ..pairs import pair_key, simultaneous
from ..planning import rank_batch
from ..preview import ConsumptionGuard, check_row, intent_digest, record_preview, bundle
from ..service import Service
from .fixtures import T, session, holding, register, request, fixture_candidate, evaluate, preview


def door_case(*, crossing=False, limit=False):
    s, _, _, cup = holding()
    door = register(s, "door", "vertical_handle", t=T(.35))
    cid = "door-L"
    fixture_candidate(s, cid, door, side="left")
    axis = dict(frame="world", pivot_m=[0., 0., 0.], direction=[0., 0., 1.], object_ref=door,
                instance_id="door-first", error_m=.001, box=dict(frame_T_box=T(.18), half_m=[.18, .01, .12]))
    s.publish("axis", "door.hinge", axis)
    s.publish("hull", cup["evidence_ref"], dict(stationary=True, instance_id="cup-first", name="held_cup",
              center_m=[.2, -.2 if crossing else .2, .07], frame="world", side="right", radius_m=.035, error_m=.001))
    s.publish("path", "withdraw", dict(candidate_id=cid, side="left", end_world_T_palm=T(.2,-.12,.03)))
    req = evaluate(cid, "left", [dict(phase="pull", object_ref=door, axis_ref="door.hinge", rotation_rad=-1.46),
                   dict(phase="release", side="left"), dict(phase="withdraw", side="left", path_ref="withdraw")],
                   dict(role="carry", grip_ref=cup["evidence_ref"], keep_upright=True))
    extra = [check_row("wrist", "fail", side="left", source="synthetic_kinematics", segment=0,
                       reason="wrist_limit", measured=1.335, limit=1.30, direction="maximum",
                       unit="rad", at_rotation_rad=-.87)] if limit else []
    preview(s, req, extra)
    return s, req


def chair_case(*, conflict=False, bilateral=True, paired=True):
    s = session()
    ref = register(s, "back", "top", hand_frames=("left", "right") if bilateral else ("right",))
    for side, distance in (("left", -.15), ("right", .15)):
        fixture_candidate(s, side+"-pick", ref, side, distance=distance)
    s.publish("pair_policy", "symmetric", dict(minimum_separation_m=.09, maximum_separation_m=.55,
              minimum_overlap_ns=30_000_000, max_pairs=8))
    req = request("generate_bimanual_grasps", relation="symmetric",
                  continuation=[dict(phase=phase) for phase in ("approach", "pregrasp", "grasp", "squeeze", "hold")],
                  **{s+"_request": dict(side=s, candidate_ids=[s+"-pick"], object_ref=ref, role="hold")
                     for s in ("left", "right")})
    if paired:
        key = pair_key(s.view(), req, "left-pick", "right-pick")
        checks = [check_row(name, "pass", side="both", source="synthetic_dual", segment=i)
                  for i in range(5) for name in ("arms", "body", "joint_pair", "visibility", "environment",
                  "support_geometry", "self_collision", "hand_path", "other_hand", "contact")]
        if conflict:
            checks.append(check_row("joint_pair", "fail", side="left", source="synthetic_dual", segment=2,
                                    reason="pair_collision", measured=-.01, limit=.003, direction="minimum", unit="m"))
        s.publish("joint_preview", key, dict(pair_id=key, evaluated_state=s.binding.key(),
                  intent_sha256=intent_digest(req), checks=checks, evidence_refs=["test-only"]))
    return s, req


class Continuation(unittest.TestCase):
    def test_single_grasp_missing_and_complete(self):
        s = session()
        obj = register(s)
        fixture_candidate(s, "cup", obj)
        req = evaluate("cup")
        host = Service(s)
        r = host.compute(req, remaining_ms=100)
        self.assertEqual(r["feasibility"]["overall"], "unknown")
        self.assertIn("arms", r["missing"])
        preview(s, req)
        r = host.compute(req, remaining_ms=100)
        self.assertEqual(r["feasibility"]["overall"], "pass")
        self.assertFalse(r["motion_authorized"])
        req["continuation"][0]["distance_m"] = .09
        self.assertEqual(host.compute(req, remaining_ms=100)["feasibility"]["overall"], "unknown")

    def test_no_unilateral_body_pass_or_missing_motion(self):
        s = session()
        fixture_candidate(s, "cup", register(s))
        r = evaluate("cup")
        preview(s, r, extra=[check_row("arms","pass",side="left",segment=0,source="one_arm")],
                omit={"arms"})
        result = Service(s).compute(r,remaining_ms=300)
        self.assertEqual(result["feasibility"]["overall"], "unknown")
        self.assertIn("arms", result["missing"])
        r = evaluate("cup", continuation=[dict(phase="lift")])
        preview(s, r)
        result = Service(s).compute(r, remaining_ms=300)
        self.assertEqual(result["feasibility"]["overall"], "unknown")
        self.assertIn("hand_path", result["missing"])

    def test_wrist_limit_and_held_object_conflicts(self):
        for crossing, limit in ((False, False), (True, False), (False, True), (True, True)):
            s, req = door_case(crossing=crossing, limit=limit)
            r = Service(s).compute(req, remaining_ms=200)
            f = r["feasibility"]
            self.assertEqual(f["approach"], "pass")
            if not crossing and not limit:
                self.assertEqual(f["overall"], "pass")
                continue
            self.assertEqual(f["overall"], "fail")
            self.assertEqual(f["unchecked"], ["release", "withdraw"])
            self.assertEqual(f["release"], "unknown")
            self.assertEqual(f["first_failure"]["segment_index"], 0)
            self.assertEqual(len(r["failures"]), int(crossing)+int(limit))
            if crossing:
                self.assertEqual(f["first_failure"]["reason"], "held_object_conflict")
                self.assertEqual(f["first_failure"]["side"], "right")
                self.assertGreater(f["first_failure"]["at_rotation_rad"], -.87)
            else:
                self.assertEqual(f["first_failure"]["reason"], "wrist_limit")
                self.assertEqual(f["first_failure"]["side"], "left")
                self.assertAlmostEqual(f["first_failure"]["margin"], -.035)

    def test_earliest_failed_segment_and_hard_gating(self):
        s = session()
        obj = register(s)
        cases = []
        for cid in ("pass", "missing", "collision"):
            fixture_candidate(s, cid, obj)
            req = evaluate(cid, continuation=[
                dict(phase="lift", direction=[0,0,1], frame="world", distance_m=.1),
                dict(phase="carry", direction=[0,1,0], frame="world", distance_m=.2), dict(phase="hold")])
            cases.append(req)
            if cid == "missing":
                preview(s, req, omit=["arms"])
            elif cid == "pass":
                preview(s, req)
            else:
                preview(s, req, [check_row("environment", "fail", side="right", source="fixture",
                                segment=1, reason="sweep_hit", obstacle="door_panel")])
        r = rank_batch(s.view(), cases, Budget(500))
        self.assertEqual(r["rank"], ["pass"])
        self.assertEqual(r["rejected"], ["collision"])
        self.assertEqual(r["needs_preview"], ["missing"])
        self.assertEqual(r["reasons"]["sweep_hit"], 1)
        self.assertEqual(rank_batch(s.view(), cases, Budget(0))["unsearched"], ["pass", "missing", "collision"])

    def test_old_identity_and_repeat_capture(self):
        s = session()
        o = register(s)
        fixture_candidate(s, "old", o)
        with self.assertRaises(Decline):
            s.transition(state=0, frame="repeated", observation="O1")
        s.transition(state=1, frame="F0", observation="O0")
        with self.assertRaises(Decline):
            register(s)
        r = Service(s).compute(evaluate("old"), remaining_ms=100)
        self.assertEqual(r["status"], "stale_binding")
        s.transition(state=1, frame="F1", observation="O1")
        register(s)
        req = evaluate("old")
        self.assertEqual(Service(s).compute(req, remaining_ms=100)["status"], "stale_binding")

    def test_partial_registration_current_state_and_no_cad_fallback(self):
        s = session()
        ref = register(s, hand_frames=())
        fixture_candidate(s, "R", ref)
        r = Service(s).compute(evaluate("R"), remaining_ms=100)
        self.assertEqual(r["reason"], "hand_not_registered")
        self.assertEqual(r["missing"], ["right_hand"])
        self.assertFalse(r["physics_advanced"])
        with self.assertRaises(Decline):
            s.view().object(dict(ref, region="unknown"))

    def test_chair_requires_joint_preview(self):
        for conflict, bilateral, paired in ((False, True, True), (True, True, True),
                                             (False, True, False), (False, False, False)):
            s, req = chair_case(conflict=conflict, bilateral=bilateral, paired=paired)
            r = Service(s).compute(req, remaining_ms=300)
            if not bilateral:
                self.assertEqual(r["reason"], "hand_not_registered")
                continue
            self.assertFalse(r["motion_authorized"] or r["source_release_allowed"])
            self.assertEqual(len(r["rank"]), int(paired and not conflict))
            if conflict:
                self.assertEqual(r["failures"][0]["segment_index"], 2)
            if not paired:
                self.assertEqual(r["pairs"][0]["joint_status"], "unknown")
        template = dict(clock="a", grip="grasp_established", stability="stable_hold", phase="holding",
                        conflict=False, last_paired_ns=200, duration_ns=80)
        self.assertFalse(simultaneous(template, dict(template, last_paired_ns=300), 40)["verified"])
        self.assertTrue(simultaneous(template, dict(template, last_paired_ns=220), 40)["verified"])

    def test_preview_revision_and_wrong_state(self):
        s = session()
        c = fixture_candidate(s, "R", register(s))
        req = evaluate("R")
        d = bundle(s.view(), req)
        for key in ("trajectory_digest", "evaluated_state", "intent_sha256", "candidate_id"):
            with self.subTest(key=key), self.assertRaises(Decline):
                record_preview(s, req, dict(d, **{key: "changed"}))


class Protocol(unittest.TestCase):
    def test_atomic_single_attempt(self):
        s = session()
        guard = ConsumptionGuard()
        b = s.binding
        args = {"observation_id": b.observation}
        reply = dict(args, completed=True, status="completed", plan_id="p", assessment={"feasible": True})
        guard.replace(b, ["c"], args, reply, "approval")
        def consume(_):
            return guard.compare_once(b, ["c"], {"plan_id": "p"}, "approval", permission=True, control=True)
        with ThreadPoolExecutor(max_workers=4) as ex:
            self.assertEqual(sum(ex.map(consume, range(16))), 1)
        with self.assertRaises(Decline):
            guard.replace(b, ["c"], args, reply, "approval")

    def test_dual_protocol_clear_segments_duration_and_permissions(self):
        s = session()
        b = s.binding
        guard = ConsumptionGuard()
        x = [{"duration_s": .2}]
        y = [{"duration_s": .3}]
        reply = dict(completed=True, status="completed", assessment={"feasible": True}, clear_segments=y)
        for i, (mode, segments, allowed, expected) in enumerate([
               ("approach", x, True, False), ("retract", y, True, True), ("direct", y, True, False),
               ("direct", x, False, False), ("direct", x, True, True)]):
            guard.replace(b, ["c"], dict(segments=x, clearance_mode=mode), reply, str(i))
            self.assertEqual(guard.compare_once(b, ["c"], {"segments": segments}, str(i),
                             permission=allowed, control=True), expected)
        for i, changed in enumerate(("candidate", "binding", "stop")):
            guard.replace(b, ["c"], dict(segments=x), reply, "q"+str(i))
            if changed == "stop":
                guard.invalidate()
            key = s.transition(state=1, frame="F1", observation="O1") if changed == "binding" else b
            self.assertFalse(guard.compare_once(key, ["d" if changed == "candidate" else "c"],
                             {"segments": x}, "q"+str(i), permission=True, control=True))
