"""T02–04, T06 and T08. Independent truth is deliberately not available to the service."""
import json
from pathlib import Path
import tempfile
import unittest

from ..calibration import fit, read_profile, to_radians, inverse_audit, limits, DEVICE_KEYS
from ..common import Decline, digest, pose, xyzw
from ..service import Service
from .fixtures import (T, measurement_inputs, profile, session, read_grip, advance, register,
                       request, feedback, holding)


class Metrology(unittest.TestCase):
    def test_round_trip_both_hands_and_heldout(self):
        for side in ("left", "right"):
            p = profile(side)
            self.assertTrue(p["qualified"])
            self.assertEqual(p["validation"]["validation_n"], 6)
            self.assertEqual(p["dynamic"]["closing"]["delay_ns"], [10000000]*6)
            x = [.7, .4, .15, .27, .93, .26]
            rad = to_radians(p, x, order=p["device_order"])
            self.assertAlmostEqual(rad[0], .4*1.57)
            self.assertAlmostEqual(rad[1], .7*1.03)
            back = inverse_audit(p, dict(zip(p["drive_names"], rad)))
            for a, b in zip(back, x):
                self.assertAlmostEqual(a, b)
            with self.assertRaises(Decline):
                to_radians(p, x, order=p["drive_names"])
            with self.assertRaises(Decline):
                to_radians(p, [1.1]+x[1:], order=p["device_order"])
            expanded, room = limits(p, dict(zip(p["drive_names"], rad)))
            self.assertEqual(len(expanded), 11)
            self.assertGreater(min(room.values()), 0.)

    def test_read_only_profile_expiration_and_device_binding(self):
        p = profile("left")
        d = {k: p[k] for k in DEVICE_KEYS}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"profile.json"
            path.write_text(json.dumps(dict(profile=p, sha256=digest(p))))
            before = path.read_bytes()
            self.assertEqual(read_profile(path, digest(p), d, 20, domain="fixture"), p)
            self.assertEqual(before, path.read_bytes())
            for key in DEVICE_KEYS:
                with self.subTest(key=key), self.assertRaises(Decline):
                    read_profile(path, digest(p), dict(d, **{key: "other"}), 20, domain="fixture")
            for sha, now, domain in [(digest(0), 20, "fixture"), (digest(p), p["valid_until_ns"], "fixture"),
                                     (digest(p), 20, "field")]:
                with self.assertRaises(Decline):
                    read_profile(path, sha, d, now, domain=domain)

    def test_wrong_transforms_and_validation_outlier(self):
        for t in (T(), T()):
            t[0][0] = -1
            with self.assertRaises(Decline):
                pose(t)
        with self.assertRaises(Decline):
            xyzw([1, 0, 0, 0], "wxyz")
        with self.assertRaises(Decline):
            xyzw([1, 0, 0, 1])
        case = measurement_inputs("right")
        case[3][0]["measured_rad"][1] += .03
        result = fit(*case)
        self.assertFalse(result["profile"]["qualified"])
        self.assertIn("opening_residual_rad", result["profile"]["missing"])
        case[3][0]["sample_ref"] = case[2][0]["sample_ref"]
        with self.assertRaises(Decline):
            fit(*case)


def slip(store, obj, rows):
    req = request("inspect_slip", side="right", object_ref=obj, grasp_epoch="right-grip",
                  evidence_refs=[r["evidence_ref"] for r in rows])
    return Service(store).compute(req, remaining_ms=300)


class Feedback(unittest.TestCase):
    def test_empty_partial_conflict_and_unknown(self):
        s = session()
        obj = register(s)
        for i, (digits, extras, expected) in enumerate([
              ([], {}, "unknown"), ([], {"empty_closure_observed": True}, "no_contact"),
              (["thumb"], {}, "contact_likely"),
              (["index", "thumb", "middle"], {"separation_measured": True}, "unknown")]):
            w = feedback(s, obj, digits=digits)
            w.update(extras)
            r = read_grip(s, w, "w"+str(i))
            self.assertEqual(r["grip"], expected)
            self.assertIsNone(r["load_verified"])
            self.assertIsNone(r["object_following"])
            self.assertIsNone(r["measured_force_N"])
            self.assertEqual(r["stability"], "unknown")
        self.assertIn("evidence_conflict", r["missing"])

    def test_unobserved_or_off_target_obstruction(self):
        s = session()
        obj = register(s)
        w = feedback(s, obj, digits=["index"])
        w["digit_gaps_m"]["index"] = .02
        r = read_grip(s, w)
        self.assertEqual(r["digits"]["index"], "obstructed")
        self.assertEqual(r["grip"], "unknown")

    def test_lift_no_pressure_and_no_hidden_force(self):
        s, obj, a, b = holding()
        self.assertIsNone(a["measured_force_N"])
        self.assertEqual(a["grip"], "contact_likely")
        self.assertTrue(b["object_following"])
        self.assertTrue(b["load_verified"])
        self.assertEqual(b["grip"], "load_verified")
        self.assertIsNone(b["measured_force_N"])
        self.assertEqual(b["stability"], "stable_hold")
        self.assertEqual(slip(s, obj, [a, b])["stability"], "stable_hold")
        self.assertFalse(b["motion_authorized"] or b["physics_advanced"])

    def test_stationary_object_and_contact_loss(self):
        s, obj, a, b = holding()
        advance(s, 2)
        obj = register(s, t=T(z=.07))
        w = feedback(s, obj, palm=T(z=.13), history=[b["evidence_ref"]], digits=[], separated=True)
        end = read_grip(s, w)
        self.assertFalse(end["object_following"])
        self.assertEqual(end["grip"], "contact_lost")
        self.assertEqual(end["stability"], "unknown")
        self.assertIsNone(end["load_verified"])

    def test_slip_is_separate_from_contact(self):
        s, obj, a, b = holding()
        records = [b]
        for step, z in ((2, .08), (3, .085)):
            advance(s, step)
            obj = register(s, t=T(z=z))
            records.append(read_grip(s, feedback(s, obj, palm=T(z=.07),
                                history=[r["evidence_ref"] for r in records])))
        self.assertEqual(records[1]["stability"], "slip_suspected")
        self.assertEqual(records[2]["stability"], "slipping")
        self.assertEqual(records[2]["grip"], "contact_likely")
        result = slip(s, obj, records)
        self.assertEqual(result["stability"], "slipping")
        self.assertAlmostEqual(result["translation_m"], .015)
        self.assertEqual(result["detection_span_ns"], 100000000)

    def test_hinge_motion_is_not_slip_and_adjustment_is_excluded(self):
        s = session()
        history = []
        for i, a in enumerate([0., .3, .5]):
            if i:
                advance(s, i)
            obj = register(s, "bar", "edge", T(angle=a))
            w = feedback(s, obj, palm=T(angle=a), history=history)
            w.update(contact_mode="hook", bar_captured=True, expected_digits=["index", "middle"])
            if i == 2:
                w["relative_mode"] = "intentional_adjustment"
            r = read_grip(s, w)
            history.append(r["evidence_ref"])
            if i == 1:
                self.assertEqual(r["grip"], "grasp_established")
                self.assertEqual(r["stability"], "stable_hold")
                self.assertIsNone(r["opposition"])
        self.assertEqual(r["stability"], "unknown")
        self.assertIn("relative_motion_not_fixed", r["missing"])

    def test_feedback_faults_no_guess(self):
        mutations = (
            ("clock_mismatch", lambda w: w["samples"][2].update(source_clock="other")),
            ("duplicate_feedback", lambda w: w["samples"][1].update(sample_seq=20)),
            ("feedback_gap", lambda w: w["samples"].pop(1)),
            ("stale_feedback", lambda w: w.update(now_ns=w["now_ns"]+90000000)),
            ("drive_order", lambda w: w["samples"][0].update(drive_names=list(reversed(w["drive_names"])))),
            ("feedback_identity", lambda w: w["samples"][0].update(side="left")),
            ("command_identity", lambda w: w["commands"]["command-2"].update(side="left")),
            ("control_fault", lambda w: w.update(fault="protection")),
            ("unknown_dispatch", lambda w: w.update(dispatch="unknown")),
            ("pose_skew", lambda w: w.update(palm_ns=10)),
            ("device_mismatch_firmware", lambda w: w["device"].update(firmware="changed")),
        )
        for reason, change in mutations:
            with self.subTest(reason=reason):
                s = session()
                w = feedback(s, register(s))
                change(w)
                r = read_grip(s, w)
                self.assertEqual(r.get("reason"), reason, r)
                self.assertFalse(r["motion_authorized"])
                self.assertNotIn("grip", r)

    def test_null_command_missing_encoder_limits_and_unobserved_object(self):
        for case in ("null", "missing", "limit", "unobserved", "delay", "speed"):
            with self.subTest(case=case):
                s = session()
                obj = register(s) if case != "unobserved" else dict(
                    object_id="cup", observation_id="O0", region="body")
                w = feedback(s, obj)
                last = w["samples"][-1]
                if case == "null":
                    last["command_ref"] = None
                if case == "missing":
                    last["measured_rad"] = None
                if case == "limit":
                    last["measured_rad"] = [0.]*6
                if case == "delay":
                    w["commands"][last["command_ref"]]["sent_ns"] -= 10000000
                if case == "speed":
                    w["commands"][last["command_ref"]]["speed_rad_s"] = [.33]*6
                r = read_grip(s, w)
                self.assertIn(r["grip"], ("unknown", "contact_likely"))
                self.assertIsNone(r["load_verified"])
                self.assertIsNone(r["object_following"])
                self.assertTrue(r["missing"])
                self.assertEqual(r["stability"], "unknown")
