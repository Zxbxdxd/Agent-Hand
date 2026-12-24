"""Sole contact geometry is separate from vertical load and path feasibility."""

import unittest

import numpy as np
from rsi_agent_hand.paired_readiness import classify, explain

PATCH = np.array([[-0.05, -0.03, 0], [0.07, -0.03, 0], [-0.05, 0.04, 0]])


def run_case(**overrides):
    args = {
        "points": [PATCH, PATCH],
        "forces": [105, 210],
        "weight": 330,
        "corridor": 0.1,
        "speed": 0.08,
        "normal_z": [0.995, 1.0],
        "height_gap": 0.004,
        "torso_z": 1,
    }
    return classify(**{**args, **overrides})


class Readiness(unittest.TestCase):
    def test_plane_required_even_if_loaded(self):
        for pts in (
            PATCH[:2],
            PATCH[:0],
            np.vstack([PATCH[:2], PATCH[0] + [0, 0, 0.1]]),
            np.vstack([PATCH[:2], PATCH[0] + [0, 0.0005, 0]]),
        ):
            q = run_case(points=[PATCH, pts])
            self.assertTrue(q["feet"]["left"]["plane_spanned"])
            self.assertFalse(q["feet"]["right"]["plane_spanned"])
            self.assertEqual(q["concerns"], ["sole_patch_incomplete"])
            self.assertEqual(
                q["recovery_action"], "settle_with_grip_then_remeasure_soles"
            )
            self.assertFalse(q["path_verified"] or q["automatic_retry"])
        self.assertFalse(run_case()["concerns"])

    def test_different_advice(self):
        self.assertEqual(
            run_case(corridor=0.099)["recovery_action"], "review_requested_corridor"
        )
        cases = [
            ({"forces": [75, 240]}, "unequal_support"),
            ({"forces": [39, 54]}, "low_sole_load"),
            ({"speed": 0.08001}, "base_moving"),
            ({"torso_z": 0.965}, "torso_inclined"),
            ({"height_gap": 0.00402}, "sole_not_level"),
            ({"normal_z": [0.994, 1.0]}, "sole_not_level"),
        ]
        for args, key in cases:
            with self.subTest(key=key):
                self.assertIn(key, run_case(**args)["concerns"])
        for args in (
            {"points": [PATCH, np.zeros((2, 4))]},
            {"forces": [5, np.nan]},
            {"weight": 0},
            {"points": [PATCH[:1]]},
            {"speed": -1},
            {"forces": [-1, 2]},
            {"normal_z": [1]},
        ):
            with self.assertRaises(ValueError):
                run_case(**args)
        for row in (
            None,
            {"clear": True},
            {"clear": False, "reason": "paired_shoulder_collision"},
        ):
            self.assertIs(explain(row, None, None), row)


if __name__ == "__main__":
    unittest.main()
