"""Joint role assignment and refresh across a changed observation."""
import unittest

from ..common import Decline, digest
from ..service import Service
from ..preview import ConsumptionGuard
from .fixtures import T, advance, fixture_candidate, holding, read_grip, feedback, register, request, session


def pair(s, left, right, role):
    s.publish("pair_policy", role, dict(minimum_separation_m=.04, maximum_separation_m=.7,
              minimum_overlap_ns=15_000_000, max_pairs=1))
    return request("generate_bimanual_grasps", relation=role, left_request=left, right_request=right,
                   continuation=[dict(phase="hold")])


class Roles(unittest.TestCase):
    def test_held_cup_across_frame_with_new_grasp(self):
        s, o, _, held = holding()
        door = register(s, "door", "handle", t=T(.28))
        fixture_candidate(s, "L", door, "left")
        q = pair(s, dict(side="left", role="manipulate", object_ref=door, candidate_ids=["L"]),
                 dict(side="right", role="carry", object_ref=o, candidate_ids=[],
                      grip_ref=held["evidence_ref"]), "carry_manipulate")
        out = Service(s).compute(q, remaining_ms=300)
        self.assertEqual(out["pairs"][0]["right_source"], "measured_hold")
        self.assertEqual(out["pairs"][0]["right"], held["evidence_ref"])
        self.assertTrue(out["preview_required"])
        self.assertFalse(out["rank"] or out["motion_authorized"])
        q["right_request"]["candidate_ids"] = ["old-R"]
        self.assertNotEqual(Service(s).compute(q, remaining_ms=300)["status"], "completed")

    def test_multiple_roles_no_hidden_joint_pass(self):
        for mode, left_role, right_role in (("co_carry","carry","carry"), ("palm_support","support","manipulate"),
                                           ("handover","receive","hold"),("stabilize_manipulate","manipulate","stabilize")):
            with self.subTest(mode=mode):
                s, obj, _, held = holding()
                same = mode in ("co_carry", "handover")
                other = obj if same else register(s,"other", t=T(.25))
                fixture_candidate(s, "L", other, "left", distance=-.16)
                left = dict(side="left", role=left_role, candidate_ids=["L"], object_ref=other)
                if mode == "palm_support":
                    left["support_ref"] = "desk"
                    s.publish("support","desk",dict(frame_id=s.binding.frame, registered=True, side="left"))
                if mode in ("handover","stabilize_manipulate"):
                    right = dict(side="right", role=right_role, object_ref=obj, candidate_ids=[],
                                 grip_ref=held["evidence_ref"])
                else:
                    fixture_candidate(s,"R",obj)
                    right = dict(side="right", role=right_role, object_ref=obj, candidate_ids=["R"])
                q = pair(s, left, right, mode)
                r = Service(s).compute(q, remaining_ms=300)
                self.assertEqual(r["status"],"completed")
                self.assertEqual(r["searched"],1)
                self.assertFalse(r["rank"] or r["source_release_allowed"])
                self.assertTrue(r["preview_required"])

    def test_no_second_approval_for_retired_chair_id(self):
        s = session()
        g = ConsumptionGuard()
        a = dict(observation_id=s.binding.observation)
        r = dict(a, status="completed", completed=True, plan_id="old", assessment={"feasible": True})
        g.replace(s.binding, ["L","R"], a, r, "first")
        g.invalidate()
        with self.assertRaises(Decline):
            g.replace(s.binding, ["L","R"], a, r, "second")

    def test_no_object_contact_without_registered_hand(self):
        s = session()
        obj = register(s, hand_frames=())
        r = read_grip(s,feedback(s,obj))
        self.assertEqual(r["grip"], "unknown")
        self.assertIsNone(r["object_following"])
        self.assertTrue("comparable_object_pose" in r["missing"])
