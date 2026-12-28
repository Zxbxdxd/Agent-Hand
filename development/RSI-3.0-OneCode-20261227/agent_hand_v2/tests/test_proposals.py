"""T04, T06–T12: no action can be smuggled through an evidence or adjustment request."""
import unittest
from unittest.mock import patch

from ..common import digest
from ..contract import negotiate, capabilities
from ..service import Service
from .fixtures import (T, session, holding, advance, read_grip, register, request, feedback, fixture_candidate,
                       profile, evaluate, preview)


def weak():
    s = session()
    obj = register(s)
    fixture_candidate(s, "cup-R", obj)
    w = feedback(s, obj, digits=["thumb", "index"])
    g = read_grip(s, w)
    ax = profile("right")["drive_names"][3]
    req = request("refine_grasp", candidate_id="cup-R", grip_ref=g["evidence_ref"], allowed_drives=[ax],
                  adjustment_bounds=[dict(drive=ax, lower_rad=0., upper_rad=.008)])
    return s, req


def support(store, ref="surface", verified=True):
    store.publish("support", ref, dict(frame_id=store.binding.frame, target_id="cup", instance_id="cup-first",
                  registered=True, verified_support=verified, evidence_ref="test-load", surface_id="tray"))


def release_case(*, verified=True, mode="place", gap=.02):
    s, obj, a, b = holding()
    support(s, verified=verified)
    s.publish("target", "dest", dict(instance_id="cup-first", side="right", mode=mode, within_tolerance=True,
              surface_id="tray"))
    s.publish("path", "return", dict(side="right", candidate_id="cup-R", target_ref="dest", grip_ref=b["evidence_ref"],
              opening_checked=True, preview_ref="fixture-reviewed", full_preview_passed=True,
              opening_clearance_m=.01, withdrawal_clearance_m=gap, required_clearance_m=.005))
    req = request("evaluate_release", grip_ref=b["evidence_ref"], target_ref="dest",
                  support_ref="surface" if mode == "place" else None, withdrawal="return", release_mode=mode)
    return s, req


def failure_case(delivery="unknown", terminal=False, protected=False):
    s = session()
    obj = register(s)
    s.publish("request", "q", dict(object_ref=obj, side="right", candidate_refs=["a", "b"],
              evaluated_state=s.binding.key(), intent_sha256=digest("intent"), solver_called=True,
              alternatives=["b"], unsearched=["c"], failures=[]))
    s.publish("execution", "x", dict(request_ref="q", preview_ref=None, dispatch=delivery,
              raw_code="native-17", terminal_known=terminal, completed_prefix=2, blocked_index=2,
              tool_sequence=7, status="obstructed", control=True, protected=protected))
    s.invalidate("transport")
    return s, request("explain_grasp_failure", request_ref="q", candidate_refs=["a"],
                      preview_ref=None, execution_ref="x")


class Proposals(unittest.TestCase):
    def test_minimal_revision_passive_coupling_and_repreview(self):
        s, req = weak()
        before = s.view().get("candidate", "cup-R")
        preview(s, evaluate("cup-R"))
        r = Service(s).compute(req, remaining_ms=500)
        self.assertEqual(r["parent_id"], "cup-R")
        self.assertEqual(len(r["delta_rad"]), 1)
        self.assertEqual(len(r["unchanged_drives"]), 5)
        self.assertAlmostEqual(r["coupling_delta_rad"]["right_middle_distal_joint"], .006*1.155)
        self.assertEqual(before, s.view().get("candidate", "cup-R"))
        self.assertFalse(r["motion_authorized"])
        self.assertNotIn("plan_id", r)
        self.assertTrue(r["preview_required"])
        pr = Service(s).compute(evaluate(r["candidate_id"]), remaining_ms=500)
        self.assertEqual(pr["feasibility"]["overall"], "unknown")
        self.assertIsNone(pr["preview_ref"])

    def test_limits_and_wrong_drive(self):
        s, req = weak()
        req["adjustment_bounds"][0]["upper_rad"] = .0001
        r = Service(s).compute(req, remaining_ms=500)
        self.assertEqual(r["reason"], "correction_limit")
        req["allowed_drives"] = ["right_index_proximal_joint"]
        req["adjustment_bounds"][0]["drive"] = req["allowed_drives"][0]
        r = Service(s).compute(req, remaining_ms=500)
        self.assertEqual(r["reason"], "coupled_drive_conflict")

    def test_release_modes_and_no_blind_release(self):
        for kwargs, code in [({}, None), (dict(mode="handover"), "receiver_unverified"),
                             (dict(mode="articulated"), "release_unverified"),
                             (dict(verified=False), "unsupported_load"), (dict(gap=-.001), "retreat_blocked")]:
            with self.subTest(kwargs=kwargs):
                s, req = release_case(**kwargs)
                r = Service(s).compute(req, remaining_ms=500)
                self.assertEqual(r.get("reason"), code)
                self.assertFalse(r["motion_authorized"])
                if code:
                    self.assertNotIn("eligible_for_host_review", r)
                else:
                    self.assertTrue(r["eligible_for_host_review"])
                    self.assertIsNone(r["physically_released"])
        s, req = release_case()
        req["support_ref"] = None
        self.assertEqual(Service(s).compute(req, remaining_ms=100)["reason"], "support_unregistered")

    def test_regrasp_requires_support_and_preservation(self):
        s, o, a, b = holding()
        req = request("plan_regrasp", object_ref=o, grip_ref=b["evidence_ref"], support_ref="surface",
                      preserved_contacts=["thumb", "index"], goal={"kind": "shift_contacts"})
        r = Service(s).compute(req, remaining_ms=500)
        self.assertEqual(r["reason"], "support_unregistered")
        support(s)
        r = Service(s).compute(req, remaining_ms=500)
        self.assertEqual(r["proposed_unload"], ["middle"])
        self.assertEqual(len(r["steps"]), 5)
        for step in r["steps"]:
            self.assertFalse(step["motion_authorized"])
            self.assertTrue(step["preconditions"] and step["completion"] and step["on_failure"])
        req["preserved_contacts"] = ["pinky"]
        self.assertEqual(Service(s).compute(req, remaining_ms=500)["reason"], "contact_group_lost")

    def test_turn_subset_carrier_and_wrist_budget(self):
        s = session()
        l0 = register(s, "carrier")
        r0 = register(s, "cap")
        left = read_grip(s, feedback(s, l0, side="left", candidate="body-L"))
        right = read_grip(s, feedback(s, r0, candidate="cap-R"))
        advance(s, 1)
        l = register(s, "carrier", t=T(.1))
        r = register(s, "cap", t=T(.1))
        carrier = read_grip(s, feedback(s, l, side="left", candidate="body-L", palm=T(.1),
                            history=[left["evidence_ref"]]))
        w = feedback(s, r, candidate="cap-R", palm=T(.1), history=[right["evidence_ref"]])
        w.update(other_hand=dict(role="stabilize", verified=True, grip_ref=carrier["evidence_ref"]))
        turning = read_grip(s, w)
        s.publish("support", "neck", dict(frame_id="F1", target_id="cap", instance_id="cap-first",
                  registered=True, verified_support=True, evidence_ref="test-attached", surface_id="neck"))
        s.publish("wrist", "range", dict(side="right", grip_ref=turning["evidence_ref"], positive_rad=.3, negative_rad=.4))
        q = request("plan_regrasp", object_ref=r, grip_ref=turning["evidence_ref"], support_ref="neck",
                    preserved_contacts=["thumb", "index"], goal=dict(kind="turn", rotation_rad=1.2,
                    wrist_ref="range", other_grip_ref=carrier["evidence_ref"]))
        result = Service(s).compute(q, remaining_ms=100)
        self.assertTrue(result["rotation"]["requires_another_review"])
        self.assertAlmostEqual(result["rotation"]["proposed_rad"], .3)
        self.assertFalse(result["motion_authorized"])


class Contracts(unittest.TestCase):
    def test_unknown_dispatch_protection_and_known_prefix(self):
        for kwargs, code in [({}, "unknown_dispatch"), (dict(protected=True), "protection"),
                             (dict(delivery="confirmed", terminal=True), "obstructed")]:
            s, req = failure_case(**kwargs)
            r = Service(s).compute(req, remaining_ms=500)
            self.assertEqual(r["first_failure"]["reason"], code)
            self.assertEqual(r["raw_code"], "native-17")
            self.assertEqual(r["completed_prefix"], 2)
            self.assertFalse(r["automatic_retry"] or r["motion_authorized"])
            self.assertEqual(r["alternatives"], ["b"] if code == "obstructed" else [])
            self.assertEqual(Service(s).compute(evaluate("a"), remaining_ms=500)["status"], "stale_binding")

    def test_stage_attribution_before_generation(self):
        s = session()
        s.publish("request", "initialization", dict(solver_called=False, candidate_refs=[],
                  failures=[dict(reason="not_visible", stage="entry", raw_code="S", tool_sequence=1)]))
        req = request("explain_grasp_failure", request_ref="initialization", candidate_refs=[],
                      preview_ref=None, execution_ref=None)
        r = Service(s).compute(req, remaining_ms=500)
        self.assertFalse(r["solver_called"])
        self.assertEqual(r["dispatch"], "not_observed")
        self.assertIsNone(r["completed_prefix"])

    def test_schema_rejects_unknown_truth_and_privileged_fields(self):
        s, req = weak()
        host = Service(s)
        for key in ("motion_authorized", "measured_force_N", "calibration", "plan_id", "scene_truth",
                    "success", "gain", "command", "target_q"):
            with self.subTest(key=key):
                result = host.compute(dict(req, **{key: True}), remaining_ms=100)
                self.assertEqual(result["status"], "invalid_request")
                self.assertFalse(result["motion_authorized"])
                self.assertIn("budget_remaining_ms", result)
        q = evaluate("cup-R")
        q["constraints"]["right"]["confirmed"] = True
        self.assertEqual(host.compute(q, remaining_ms=100)["status"], "invalid_request")
        self.assertEqual(host.compute(dict(req, operation="move_bimanual"), remaining_ms=100)["status"],
                         "unsupported_capability")
        self.assertEqual(host.call("inspect_grip", {"schema": 1}, request_id="h", remaining_ms=100)["status"],
                         "invalid_request")

    def test_deadline_and_zero_external_io(self):
        s, req = weak()
        host = Service(s)
        with patch("subprocess.Popen", side_effect=AssertionError), patch("socket.socket.connect",
              side_effect=AssertionError), patch("builtins.open", side_effect=AssertionError):
            r = host.compute(req, remaining_ms=0)
            self.assertEqual(r["status"], "budget_exhausted")
            self.assertEqual(host.compute(req, remaining_ms=200)["status"], "completed")
        ticks = iter((0, 5, 20, 25, 2000, 2100))
        host = Service(s, deadline_ns=1000, clock=lambda: next(ticks))
        r = host.compute(req, remaining_ms=100)
        self.assertEqual(r["status"], "budget_exhausted")
        self.assertNotIn("candidate_id", r)

    def test_registration_is_explicit(self):
        s = session()
        ops = list(Service(s).api())
        self.assertEqual(len(ops), 8)
        self.assertEqual(Service(s, enabled=[]).api(), {})
        r = negotiate(ops, ["tactile"], ops[:3])
        self.assertEqual(len(r["missing"]), 5)
        self.assertEqual(r["optional_missing"], ["tactile"])
        self.assertEqual(r["status"], "unsupported_capability")
        self.assertFalse(capabilities()["production_selected"])
