"""Adversarial timing and evidence combinations. All measurements below are fixture-only."""
import unittest

from ..common import Decline, clone
from ..legacy import prove_preview
from ..review.history import FILES, receipts
from ..service import Service
from .fixtures import (T, advance, session, holding, register, read_grip, feedback, request)
from .test_evidence import slip


class Conservative(unittest.TestCase):
    def test_no_initial_contact_no_load(self):
        s = session()
        initial = read_grip(s, feedback(s, register(s), digits=[]))
        advance(s, 1)
        obj = register(s, t=T(z=.08))
        r = read_grip(s, feedback(s, obj, palm=T(z=.08), history=[initial["evidence_ref"]]))
        self.assertTrue(r["object_following"])
        self.assertNotIn(r["grip"], ("grasp_established", "load_verified"))
        self.assertIsNone(r["load_verified"])
        self.assertEqual(r["stability"], "unknown")

    def test_missing_drive_not_a_zero(self):
        s = session()
        w = feedback(s, register(s))
        w["samples"][-1]["measured_rad"][2] = None
        r = read_grip(s, w)
        self.assertEqual(r["digits"]["index"], "unknown")
        self.assertIsNone(r["drives"][w["drive_names"][2]]["residual_rad"])
        self.assertFalse(r["contact_group_satisfied"])
        self.assertEqual(r["stability"], "unknown")

    def test_hold_continuity_not_a_second_lift(self):
        s, obj, start, held = holding()
        advance(s, 2)
        obj = register(s, t=T(z=.07))
        result = read_grip(s, feedback(s, obj, palm=T(z=.07), history=[held["evidence_ref"]]))
        self.assertEqual(result["stability"], "stable_hold")
        self.assertEqual(result["grip"], "grasp_established")
        self.assertIsNone(result["load_verified"])
        self.assertIsNone(result["object_following"])

    def test_reset_hysteresis_when_sync_missing(self):
        s = session()
        obj = register(s)
        for i in range(2):
            w = feedback(s, obj)
            for row in w["samples"][1:]:
                row["measured_rad"][2] = .402
            if i == 1:
                w["samples"][2]["command_ref"] = None
            result = read_grip(s,w,"window"+str(i))
            self.assertEqual(result["drives"][w["drive_names"][2]]["blocked"], i == 0)

    def test_cannot_attribute_an_unconfirmed_command(self):
        s = session()
        w = feedback(s, register(s))
        w["commands"]["command-4"]["submitted"] = False
        r = read_grip(s, w)
        self.assertIsNone(r["submission"])
        self.assertEqual(r["grip"], "unknown")
        self.assertIn("write_unconfirmed", r["missing"])

    def test_conflicting_sequence_and_cross_epoch(self):
        s = session()
        w = feedback(s, register(s))
        w["commands"]["command-4"]["submit_seq"] = w["commands"]["command-3"]["submit_seq"]
        self.assertEqual(read_grip(s, w)["reason"], "conflicting_submission")
        s, obj, a, b = holding()
        advance(s, 2)
        w = feedback(s, register(s), epoch="replacement", history=[b["evidence_ref"]])
        self.assertEqual(read_grip(s, w)["status"], "stale_binding")

    def test_uncertain_measurement_does_not_confirm_stability(self):
        s = session()
        before = read_grip(s, feedback(s, register(s)))
        advance(s, 1)
        obj = register(s, t=T(z=.07))
        w = feedback(s, obj, palm=T(z=.07), history=[before["evidence_ref"]])
        w["position_error_m"] = .01
        after = read_grip(s, w)
        self.assertIn("pose_uncertainty", after["missing"])
        self.assertEqual(after["stability"], "unknown")
        self.assertIsNone(after["load_verified"])
        self.assertIsNone(after["object_following"])

    def test_spin_visible_but_translation_zero(self):
        s, _, _, held = holding()
        advance(s, 2)
        obj = register(s, t=T(z=.07, angle=.13))
        w = feedback(s, obj, palm=T(z=.07), history=[held["evidence_ref"]])
        r = read_grip(s,w)
        self.assertEqual(r["stability"], "slip_suspected")
        measured = slip(s, obj, [held, r])
        self.assertAlmostEqual(measured["rotation_rad"], .13)
        self.assertAlmostEqual(measured["translation_m"], 0.)

    def test_clock_discontinuity_and_comparable_world(self):
        s, _, _, held = holding()
        advance(s, 2)
        obj = register(s)
        w = feedback(s, obj, history=[held["evidence_ref"]])
        w["source_clock"] = "other"
        for row in w["samples"]:
            row["source_clock"] = "other"
        r = read_grip(s, w)
        self.assertIn("clock_mismatch", r["missing"])
        self.assertEqual(r["stability"], "unknown")
        self.assertEqual(slip(s, obj, [held, r])["reason"], "clock_mismatch")
        s.transition(state=3, frame="F3", observation="O3", world="relocalized")
        with self.assertRaises(Decline):
            s.view().get("grip", held["evidence_ref"], history=True)

    def test_positive_handover_requires_receiver_interval(self):
        s = session()
        obj = register(s)
        old = {side: read_grip(s, feedback(s,obj,side=side,candidate=side)) for side in ("left","right")}
        advance(s, 1)
        obj = register(s,t=T(.07))
        current = {side: read_grip(s, feedback(s,obj,side=side,candidate=side,palm=T(.07),
                    history=[old[side]["evidence_ref"]])) for side in old}
        giver, taker = (current[k]["evidence_ref"] for k in ("left","right"))
        s.publish("target", "receive", dict(instance_id="cup-first", side="left", mode="handover",
                  receiver_grip_ref=taker))
        s.publish("path", "withdraw", dict(side="left", candidate_id="left", target_ref="receive",
                  grip_ref=giver, opening_checked=True, preview_ref="test-preview", full_preview_passed=True,
                  opening_clearance_m=.01, withdrawal_clearance_m=.02, required_clearance_m=.005))
        req = request("evaluate_release", grip_ref=giver, release_mode="handover", target_ref="receive",
                      support_ref=None, withdrawal="withdraw")
        result=Service(s).compute(req,remaining_ms=100)
        self.assertTrue(result["eligible_for_host_review"])
        self.assertFalse(result["motion_authorized"])
        self.assertIsNone(result["physically_released"])


class OriginalPaths(unittest.TestCase):
    def test_current_deployed_oven_candidate_proof(self):
        r = receipts(FILES["lift-83"])
        preview, before = r[10], r[9]["output"]["observation"]
        args, out = preview["args"], preview["output"]
        explained = prove_preview(args, out, before)
        self.assertEqual(explained["candidates"], [args["segments"][0]["right"]["candidate"]])
        self.assertFalse(explained["feasible"])
        self.assertEqual(explained["first_failure"]["segment_index"], 0)
        self.assertIn("environment_clearance", explained["host_issues"])
        self.assertEqual(len(explained["path"]), 2)
        self.assertFalse(explained["motion_authorized"])
        changed = clone(args)
        changed["segments"][0]["seconds"] += .04
        with self.assertRaises(Decline):
            prove_preview(changed, out, before)
        changed = clone(out)
        changed["registration_bindings"][0]["right"]["instance_id"] = "other"
        with self.assertRaises(Decline):
            prove_preview(args, changed, before)

    def test_chair_no_explicit_b74_arguments(self):
        original = receipts(FILES["g0001"])
        x = original[3]
        before = original[2]["output"]["observation"]
        record = prove_preview(x["args"], x["output"], before)
        self.assertEqual(record["mode"], "plan_id")
        self.assertFalse(record["candidates"])
        self.assertIn("chair_internal_candidate_ids", record["missing"])
        bad = clone(before)
        bad["vision"]["registration_frames"]["left"]="old"
        with self.assertRaises(Decline):
            prove_preview(x["args"], x["output"], bad)
