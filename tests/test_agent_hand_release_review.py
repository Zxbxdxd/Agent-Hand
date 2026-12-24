"""Active preview review is optional, advisory, and cannot mint a changed command."""

import unittest
from copy import deepcopy
from types import SimpleNamespace as S
from unittest.mock import patch

import numpy as np
from rsi_agent_hand import release_review as subject
from rsi_agent_hand.common import Rejection, digest


def example(air=0.017, gap=0.002, margin=0.016):
    pose = np.eye(4)
    pose[:3, 3] = [0.2, -0.25, 0.9]
    pose[:2, :2] = [[0.0, 1.0], [-1.0, 0.0]]
    unit = {"support_id": "tray", "support_observation_id": "d" * 32, "gap_m": gap}
    req = {
        **unit,
        "world_T_object": pose.tolist(),
        "payload_id": "cup",
        "payload_observation_id": "c" * 32,
    }
    ev = {"request": deepcopy(req), "support_time_s": 2.0}
    result = {
        "evidence": ev,
        "evidence_sha256": digest(ev),
        "completed": True,
        "proposed_gap_m": air,
        "authorizes_motion": False,
        "physics_advanced": False,
    }
    pair = {"object_id": "tray", "observation_id": "d" * 32}
    sweep = {
        "status": "predicted",
        "reserve_m": 0.01,
        "clear": True,
        "registered": [pair],
        "missing": [],
        "by_phase": {
            s: {**pair, "phase": s, "gap_m": v, "body": "sample_wrist"}
            for s, v in zip(
                ("lower", "open", "withdraw"), (0.028, 0.027, margin), strict=True
            )
        },
    }
    row = {
        "kinematic": True,
        "endpoint": pose.tolist(),
        "place_arguments": {"action": "place"},
        "withdraw": {"clear": True, "adjacent_cad": sweep},
    }
    return result, row, req


class Review(unittest.TestCase):
    def test_explicit_and_bounded(self):
        self.assertIsNone(subject.parse({}, False))
        src = {"support_id": "tray", "support_observation_id": "d" * 32, "gap_m": 0.002}
        req = {"support_review": src}
        self.assertEqual(subject.parse(req, True), src)
        with self.assertRaisesRegex(Rejection, "vision_session_required"):
            subject.parse(req, False)
        for bad in (
            {"gap_m": float("nan")},
            {"gap_m": True},
            {"gap_m": 0.016},
            {"side": "right"},
            {"support_id": "../tray"},
            {"support_observation_id": "cafebabe"},
        ):
            with self.subTest(bad=bad), self.assertRaises(Rejection):
                subject.parse({"support_review": {**src, **bad}}, True)

    def test_recommendation_is_only_a_height(self):
        h, r, q = example()
        saved = deepcopy((h, r, q))
        result = subject.classify(h, r, "supported", q)
        self.assertEqual(saved, (h, r, q))
        self.assertEqual(result["status"], "review_only")
        self.assertFalse(
            result["authorizes_motion"]
            or result["executed"]
            or result["physics_advanced"]
            or result["checked_new_path"]
        )
        self.assertIsNone(result["measured_support"])
        self.assertTrue(result["requires_new_preview"])
        d = result["proposal"]
        self.assertAlmostEqual(d["delta_z_m"], -0.006)
        self.assertAlmostEqual(d["predicted_gap_m"], 0.011)
        self.assertEqual(d["use"], "new_preview_only")
        p = np.asarray(d["world_T_object"])
        p[2, 3] += 0.006
        np.testing.assert_allclose(p, q["world_T_object"], atol=1e-10)
        self.assertNotIn("placement_preview_id", d)
        self.assertIsNone(subject.classify(h, r, "pose", q)["proposal"])

    def test_inputs_and_tokens(self):
        for change in (
            "wrong_observation",
            "changed_pose",
            "changed_frame",
            "invalid_digest",
            "premature_action",
        ):
            h, r, q = example()
            if change == "wrong_observation":
                q["support_observation_id"] = "a" * 32
            elif change == "changed_pose":
                r["endpoint"][1][3] += 0.01
            elif change == "changed_frame":
                h["evidence"]["support_time_s"] = 3.0
            elif change == "invalid_digest":
                h["evidence_sha256"] = "b" * 64
            else:
                h["authorizes_motion"] = True
            with (
                self.subTest(test=change),
                self.assertRaisesRegex(Rejection, "source_mismatch"),
            ):
                subject.classify(h, r, "supported", q)

    def test_gaps_do_not_certify_a_route(self):
        for rule in (
            "collision",
            "obsolete",
            "insufficient",
            "phase",
            "unverified",
            "path",
            "lost",
            "not_visible",
            "intersect",
        ):
            h, r, q = example()
            sw = r["withdraw"]["adjacent_cad"]
            if rule == "collision":
                sw["by_phase"]["open"]["gap_m"] = -0.001
            elif rule == "obsolete":
                sw["by_phase"]["lower"]["observation_id"] = "a" * 32
            elif rule == "insufficient":
                sw["by_phase"]["open"]["gap_m"] = 0.0105
            elif rule == "phase":
                del sw["by_phase"]["withdraw"]
            elif rule == "unverified":
                sw["missing"] = ["other"]
            elif rule == "path":
                r["withdraw"]["clear"] = False
            elif rule == "lost":
                r["kinematic"] = False
            elif rule == "not_visible":
                h = {
                    "completed": False,
                    "status": "stale_observation",
                    "reason": "new_frame",
                }
            else:
                h["proposed_gap_m"] = -0.001
            result = subject.classify(h, r, "supported", q)
            with self.subTest(test=rule):
                self.assertIsNone(result["proposal"])
                self.assertIn(result["status"], ("revise", "unknown"))
                self.assertFalse(result["executed"])

    def test_preview_removes_unreviewed_action(self):
        estimate, one, req = example()
        rows = [deepcopy(one) for _ in range(3)]
        args = {
            "world_T_objects": [req["world_T_object"] for _ in rows],
            "acceptance": "supported",
        }
        extra = {k: req[k] for k in subject.FIELDS}
        session = S(manipulation_id="cup", registered_observation="c" * 32)
        with patch.object(
            subject.support_query,
            "query",
            side_effect=[
                estimate,
                {**estimate, "proposed_gap_m": 0.003},
                {"completed": False, "status": "stale_observation"},
            ],
        ) as query:
            subject.annotate(session, args, rows, extra)
        self.assertEqual(query.call_count, 3)
        self.assertEqual(
            [x[subject.FIELD]["status"] for x in rows],
            ["review_only", "observed", "unknown"],
        )
        self.assertEqual(
            [r.get("place_arguments") for r in rows],
            [None, one["place_arguments"], None],
        )


if __name__ == "__main__":
    unittest.main()
