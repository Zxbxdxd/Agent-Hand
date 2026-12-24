"""Selection semantics, deferred assessment, and explicit scope validation."""

import itertools
import unittest
from copy import deepcopy

from rsi_agent_hand.common import Rejection
from rsi_agent_hand.preview_scope import (
    DEFAULT,
    FAST,
    extend,
    receipt,
    requested,
    resolved,
)


def candidates(states):
    rows = []
    for i, status in enumerate(states):
        r = {"candidate_id": str(i), "executable": status != "blocked"}
        if r["executable"]:
            r["grasp_arguments"] = {"candidate_id": str(i)}
        if status in ("yes", "no"):
            r["continuation"] = {"possible": status == "yes"}
        rows.append(r)
    return rows


def normal(rows):
    feasible = [r for r in rows if r["executable"]]
    feasible.sort(key=lambda r: (r.get("continuation") or {}).get("possible") is False)
    return feasible[0] if feasible else None


class RankedScope(unittest.TestCase):
    def test_all_orderings_through_six_rows(self):
        for n in range(7):
            for states in itertools.product(
                ("yes", "no", "unknown", "blocked"), repeat=n
            ):
                rows = candidates(states)
                full = normal(rows)
                for query in ({}, {"continuation": {"lift_m": 0.06}}):
                    prefix = []
                    for row in rows:
                        self.assertFalse(resolved(DEFAULT, query, row))
                        prefix.append(row)
                        if resolved(FAST, query, row):
                            break
                    self.assertEqual(full, normal(prefix))
                    if full is None:
                        self.assertEqual(len(prefix), n)

    def test_declared_continuation_requires_positive_evidence_to_stop(self):
        row = candidates(["unknown"])[0]
        self.assertFalse(resolved(FAST, {"continuation": {"lift_m": 0.08}}, row))
        self.assertTrue(resolved(FAST, {}, row))
        row.pop("grasp_arguments")
        self.assertFalse(resolved(FAST, {}, row))

    def test_report_never_turns_deferred_candidates_into_assessments(self):
        ids = [{"id": str(i)} for i in range(4)]
        trial = candidates(["blocked", "yes"])
        previous = deepcopy(trial)
        result = receipt(FAST, ids, trial)
        self.assertEqual(trial, previous)
        self.assertEqual(result["deferred_candidate_ids"], ["2", "3"])
        self.assertEqual(result["assessed"], 2)
        self.assertFalse(result["complete_set"])
        with self.assertRaisesRegex(Rejection, "preview_rank_drift"):
            receipt(FAST, ids, list(reversed(trial)))

    def test_schema_defaults_and_intent(self):
        api = {"prepare_grasp": {"parameters": {"properties": {}}}}
        extend(api)
        field = api["prepare_grasp"]["parameters"]["properties"]["preview_scope"]
        self.assertEqual(field["default"], requested({}))
        for v in (True, 1, None, [], "quick", "first"):
            with self.assertRaises(Rejection):
                requested({"preview_scope": v})
        for bad in (
            {"intent": "pull"},
            {"intent": "push"},
            {"preserve_existing_grasp": True},
        ):
            with self.assertRaises(Rejection):
                requested({**bad, "preview_scope": FAST})
        self.assertEqual(requested({"preview_scope": FAST, "intent": "grasp"}), FAST)


if __name__ == "__main__":
    unittest.main()
