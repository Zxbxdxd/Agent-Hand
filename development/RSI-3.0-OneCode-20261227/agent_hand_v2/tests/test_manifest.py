"""Public shape, frozen controls, application proof and partial-search coverage."""
from pathlib import Path
import unittest

from jsonschema import Draft7Validator

from ..common import Budget, Decline, digest
from ..review.benchmark import cases
from ..review.delivery import verify
from ..review.schemas import outputs, requests
from ..screening import queue
from ..service import Service
from ..planning import rank_batch
from .fixtures import HANDS, session, register, fixture_candidate, evaluate
from .test_planning import door_case


class Contracts(unittest.TestCase):
    def test_all_proposals_and_negative_arguments(self):
        docs = verify()
        self.assertEqual(docs["verified_examples"], 8)
        a, b = Draft7Validator(requests()), Draft7Validator(outputs())
        for store, request in cases(HANDS):
            with self.subTest(operation=request["operation"]):
                a.validate(request)
                service = Service(store)
                good = service.compute(request, remaining_ms=500)
                b.validate(good)
                self.assertEqual(good["status"], "completed")
                self.assertFalse(b.is_valid(dict(good, motion_authorized=True)))
                for modified in (dict(request, privileged_truth=True), dict(request, schema="agent-hand/1.0")):
                    denied = service.compute(modified, remaining_ms=500)
                    self.assertEqual(denied["status"], "invalid_request")
                    b.validate(denied)
                timeout = service.compute(request, remaining_ms=0)
                b.validate(timeout)
                self.assertEqual(timeout["status"], "budget_exhausted")

    def test_before_ranking_hard_failures_and_missing(self):
        def item(name, axis, score, **changes):
            row = dict(id=name, entry_axis=axis, family="wrap", hard="pass", profile="v2",
                       intent="lift", score=score)
            row.update(changes)
            return row
        rows = [item("same-1","x",9),item("same-2","x",8),item("new","z",7),
                item("unknown","z",19,hard="unknown"),item("bad","y",20,hard="fail"),
                item("too-far","y",30,requires_shoulder_review=True)]
        expected = queue(rows, slots=2, profile="v2", intent="lift")
        self.assertEqual(expected["propose_preview"], ["same-1","new"])
        self.assertEqual(expected["deferred"], ["same-2"])
        self.assertEqual(expected["requires_shoulder_review"], ["too-far"])
        self.assertEqual(expected["local_rejected"], ["bad"])
        self.assertEqual(expected["missing_local_evidence"], ["unknown"])
        with self.assertRaises(Decline):
            queue([*rows, item("same-1","q",100)], slots=2, profile="v2", intent="lift")

    def test_incomplete_registration_or_repeated_preview(self):
        s, req = door_case(limit=True)
        advice = rank_batch(s.view(), [req], Budget(500))["review_queue"]
        self.assertFalse(advice["propose_preview"])
        s = session()
        o = register(s)
        fixture_candidate(s, "cup-R", o)
        pick = evaluate("cup-R")
        result = rank_batch(s.view(), [pick, pick], Budget(500))
        self.assertFalse(result["rank"])
        self.assertEqual(result["review_queue"]["propose_preview"], ["cup-R"])
        self.assertEqual(result["evaluated"], 1)

    def test_budget_cannot_be_extended(self):
        s, req = door_case()
        now = [40]
        a = Service(s, deadline_ns=20, clock=lambda:now[0])
        r = a.compute(req, remaining_ms=2000)
        self.assertEqual(r["status"], "budget_exhausted")
        self.assertEqual(r["budget_remaining_ms"],0.)
        self.assertFalse(r["motion_authorized"])
        self.assertEqual(Service(s).compute(req, remaining_ms=float("nan"))["status"], "invalid_request")
