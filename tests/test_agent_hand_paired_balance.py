"""Mirrors, frame changes, rejected references and per-finger reserve bounds."""

import unittest
from types import SimpleNamespace

import numpy as np
from rsi_agent_hand.paired_balance import advance, gains, schedule
from rsi_agent_hand.paired_preview import _Overlay


def hand(side="left"):
    limits = np.ones(6)
    names = [side + "_thumb_metacarpal_joint"] + [
        side + "_" + k + "_proximal_joint"
        for k in ("thumb", "index", "middle", "ring", "pinky")
    ]
    return SimpleNamespace(
        profile=SimpleNamespace(active=names, side=side, lower=-limits, upper=limits),
        state={"target": [0.11, 0.975, 0.24, 0.06, 0.37, 0.19]},
    )


def reference(y):
    t = np.linspace(0, 1, 81)
    origin = np.array([0.04, -0.52])
    delta = np.array([0.06, 0.01, 0])
    path = (
        origin
        + t[:, None] * delta[:2]
        + np.sin(2 * t[:, None] * np.pi) * [0.003, 0.038]
    )
    return {
        "time": t,
        "path": path,
        "origin": origin,
        "delta": delta,
        "heading": 0.18,
        "posture": np.array([0.03, -0.06, 0.22]),
        "palms_y": y,
        "descent": 0.041,
        "gate": np.sin(t * np.pi) ** 2,
    }


class Routine(unittest.TestCase):
    def test_frame_covariance(self):
        for y in (0.0, 0.043, 0.125, -0.039, -0.095):
            r = reference(y)
            original = r["path"].copy()
            p, w, h, s = schedule(**r)
            np.testing.assert_array_equal(r["path"], original)
            np.testing.assert_allclose(p[[0, -1]], original[[0, -1]], atol=1e-12)
            np.testing.assert_allclose(
                w[[0, -1]], np.tile(r["posture"][:2], (2, 1)), atol=1e-12
            )
            self.assertLessEqual(np.abs(w[:, 0] - r["posture"][0]).max(), 0.39 + 1e-12)
            self.assertEqual(s, -0.04)
            for theta in (0.27, -1.1, 3.14):
                a, b = np.cos(theta), np.sin(theta)
                m = np.array([[a, b], [-b, a]])
                t = np.array([1.52, -0.7])
                v = reference(y)
                for k in ("path", "origin"):
                    v[k] = v[k] @ m + t
                v["heading"] += theta
                v["delta"][:2] = v["delta"][:2] @ m
                pos, waist, drop, angle = schedule(**v)
                np.testing.assert_allclose(pos, p @ m + t, atol=1e-12)
                np.testing.assert_allclose(w, waist, atol=1e-12)
                self.assertEqual((h, s), (drop, angle))
            v = reference(-y)
            for k in ("path", "origin", "delta"):
                v[k][..., 1] *= -1
            v["heading"] *= -1
            v["posture"][0] *= -1
            pm, wm, hm, sm = schedule(**v)
            np.testing.assert_allclose(pm, p * [1, -1], atol=1e-12)
            np.testing.assert_allclose(wm, w * [-1, 1], atol=1e-12)
            self.assertEqual((h, s), (hm, sm))

    def test_bounded_interpolation(self):
        for x in (0.025, 0.080):
            lo, u = gains(x - 1e-6, 0.048)
            hi, v = gains(x + 1e-6, 0.048)
            self.assertLess(hi - lo, 1e-8)
            np.testing.assert_allclose(u, v, atol=1e-8)
        for k, v in (
            ("palms_y", np.nan),
            ("descent", 0),
            ("descent", 0.101),
            ("time", [0, 0.2, 0.2, 1]),
            ("time", np.linspace(0, 1.005, 81)),
            ("origin", [0, np.inf]),
            ("path", np.zeros((81, 1))),
            ("delta", [0, 0, 0.2]),
            ("heading", np.nan),
            ("posture", [1, 2]),
            ("gate", np.ones(81) * 1.002),
        ):
            r = reference(0.048)
            r[k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                schedule(**r)

    def test_position_slew(self):
        mask = np.array([True, False, True, True, False])
        for side in ("left", "right"):
            h = hand(side)
            base = np.array(h.state["target"])
            for _ in range(13):
                before = np.array(h.state["target"])
                q = advance(h, base, mask)
                np.testing.assert_array_equal(h.state["target"], before)
                self.assertLessEqual(np.max(abs(q - before)), 0.00900000001)
                self.assertTrue(np.all(q >= before))
                np.testing.assert_array_equal(q[[0, 2, 5]], base[[0, 2, 5]])
                self.assertTrue(np.all(q <= h.profile.upper))
                h.state["target"] = q
            np.testing.assert_allclose(q - base, [0, 0.025, 0, 0.085, 0.085, 0])
            for _ in range(12):
                h.state["target"] = advance(h, base, np.zeros(5, bool))
            np.testing.assert_allclose(h.state["target"], base, atol=1e-12)

    def test_invalid_reserve_is_not_written(self):
        for i in range(9):
            h = hand()
            base = np.array(h.state["target"])
            mask = np.ones(5, bool)
            if i == 0:
                mask = np.ones(5, int)
            if i == 1:
                mask = mask[:-1]
            if i == 2:
                h.state["target"][1] = np.nan
            if i == 3:
                base[1] = 1.03
            if i == 4:
                h.profile.active[2], h.profile.active[3] = (
                    h.profile.active[3],
                    h.profile.active[2],
                )
            if i == 5:
                base[0] -= 0.02
            if i == 6:
                base[4] += 0.09
            if i == 7:
                base = base[:-1]
            if i == 8:
                h.state["target"] = [0] * 5
            before = np.array(h.state["target"])
            with self.subTest(i=i), self.assertRaises(ValueError):
                advance(h, base, mask)
            np.testing.assert_array_equal(before, h.state["target"])

    def test_preview_reference_detached(self):
        live = SimpleNamespace(
            precision_step={"duration": 5.0}, side="right", carry_active=False
        )
        tmp = _Overlay(live)
        tmp.carry_active = True
        tmp.precision_step = None
        self.assertEqual(tmp.side, "right")
        self.assertFalse(live.carry_active)
        self.assertEqual(live.precision_step, {"duration": 5.0})


if __name__ == "__main__":
    unittest.main()
