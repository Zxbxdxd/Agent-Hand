"""T01/T09–12: test public receipts, alias compatibility and zero implicit motion."""
import unittest

from ..common import digest
from ..review.baseline import audit, read, ROOT
from ..review.history import FILES, audit_history, receipts
from ..shadow import Observer


class Historical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = audit()

    def test_contracts_are_original(self):
        p = self.pins["packages"]
        self.assertEqual([len(p[k]["public_tools"]) for k in ("g0001", "c0006", "putin_oven2")], [4, 8, 9])
        self.assertNotEqual(p["g0001"]["tool_contract"], p["kinematic_grip"]["tool_contract"])
        self.assertEqual(p["putin_oven2"]["tool_contract"], p["lift_oven"]["tool_contract"])
        self.assertEqual(self.pins["control"]["oven"]["control"], self.pins["control"]["push"]["control"])
        self.assertNotEqual(self.pins["selected_provider"], self.pins["workspace_provider"])
        tools = read(ROOT/p["putin_oven2"]["folder"]/"tools.json")
        keys = tools["generate_grasps"]["parameters"]["properties"]
        self.assertTrue({"observation_id", "grasp_type", "side", "object_id"} <= keys.keys())
        self.assertFalse({"continuation", "agent_hand", "intent"} & keys.keys())

    def test_outcome_counts_and_candidate_gaps(self):
        cases = audit_history()["recordings"]
        self.assertEqual(cases["oven2-25w"]["status_counts"], {"declined": 6, "obstructed": 8})
        self.assertEqual(cases["lift-83"]["linked_previews"], 15)
        self.assertEqual(cases["lift-83"]["linked_moves"], 0)
        self.assertFalse(any(r["physics_advanced"] or r["new_captures"] or r["dispatches"]
                             for r in cases.values()))

    def test_sidecar_does_not_mutate_or_read_judge(self):
        pkg = self.pins["packages"]["putin_oven2"]
        params = ("test", pkg["program"], pkg["tool_contract"], self.pins["selected_provider"],
                  pkg["model"], self.pins["runtime"]["profiles"])
        t = receipts(FILES["lift-83"])
        original = digest(t)
        outputs = []
        for injected in (True, False):
            monitor = Observer(*params)
            prior = {}
            rows = []
            for i, item in enumerate(t, 1):
                raw = dict(item["output"], private_score=injected, scene_truth={"cup": injected})
                now = dict(raw["observation"], task={"success": injected})
                row = monitor.observe(i, item["skill"], item["args"], raw, prior, now, 100.)
                self.assertFalse(row["motion_authorized"] or row["returned_to_program"])
                self.assertEqual(row["v2_status"], "completed")
                row.pop("elapsed_ms")
                if row.get("first_failure"):
                    row["first_failure"].pop("budget_remaining")
                rows.append(row)
                prior = now
            outputs.append(rows)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(digest(t), original)
