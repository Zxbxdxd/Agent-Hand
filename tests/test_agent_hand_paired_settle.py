"""A paired withdrawal must never fall back onto the two pre-release arms."""

import unittest
from copy import deepcopy
from types import SimpleNamespace as S

import numpy as np
from rsi_agent_hand.paired_settle import ARMS, hold_after_release


def scenario():
    names = [*ARMS] + ["base" + str(i) for i in range(15)]
    names = names[::2] + names[1::2]
    model = S(
        jnt_qposadr=np.arange(29) + 15,
        jnt_range=np.tile([-1.0, 1.0], (29, 1)),
        joint=lambda name: S(id=28 - names.index(name)),
    )
    q = np.linspace(0.003, 0.064, 36).tolist()
    path = {
        "diagnostics": {"source": "measured_paired_stance"},
        "phase": ["hold", "hold"],
        "names": names,
        "waypoint_indices": [1],
        "q": [q, q.copy()],
    }
    st = {
        "action": "grounded_grasp",
        "side": "right",
        "path_stage": "waypoint_0",
        "kinematic_path": path,
    }
    robot = S(shared_wrist=st, support_stage="constrained")
    return S(
        robot=robot,
        model=model,
        hand_tf=lambda side: np.eye(4),
        data=S(time=5.0, qpos=np.arange(64) * 0.01),
        tactile={},
    )


class Settle(unittest.TestCase):
    def test_atomic_references(self):
        s = scenario()
        st = s.robot.shared_wrist
        old = st["kinematic_path"]
        snap = deepcopy(old)
        data = s.data.qpos.copy()
        meta = hold_after_release(s)
        self.assertEqual(old, snap)
        self.assertIsNot(st["kinematic_path"], old)
        new = st["kinematic_path"]
        self.assertEqual(new["q"][0], new["q"][1])
        self.assertEqual(new["q"][0][:7], old["q"][0][:7])
        for i, name in enumerate(old["names"]):
            expect = data[43 - i] if name in ARMS else old["q"][0][7 + i]
            self.assertEqual(new["q"][0][7 + i], expect)
        np.testing.assert_array_equal(data, s.data.qpos)
        self.assertEqual(meta["time_s"], 5.0)
        self.assertNotIn("withdrawal_verified", st)
        self.assertEqual(st["last_goal"], np.eye(4).tolist())

    def test_no_handoff_on_ambiguous_input(self):
        for mutate in (
            lambda s, x, p: s.tactile.update(left=["index"]),
            lambda s, x, p: setattr(s.robot, "carry_active", True),
            lambda s, x, p: setattr(
                s.robot, "paired_command", ([1], [0.1], None, None)
            ),
            lambda s, x, p: x.update(side="left"),
            lambda s, x, p: x.update(action="place"),
            lambda s, x, p: p.update(diagnostics={}),
            lambda s, x, p: p["names"].reverse() or p["names"].pop(),
            lambda s, x, p: p["names"].__setitem__(2, p["names"][1]),
            lambda s, x, p: p["q"][1].__setitem__(0, 1.0),
            lambda s, x, p: setattr(s, "hand_tf", lambda side: np.full((4, 4), np.nan)),
            lambda s, x, p: s.data.qpos.__setitem__(43, 1.1),
            lambda s, x, p: s.data.qpos.__setitem__(43, np.nan),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno):
                s = scenario()
                state = s.robot.shared_wrist
                mutate(s, state, state["kinematic_path"])
                snap = deepcopy(state)
                with self.assertRaises(ValueError):
                    hold_after_release(s)
                self.assertEqual(snap, state)


if __name__ == "__main__":
    unittest.main()
