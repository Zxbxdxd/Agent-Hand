"""PublicRobot, helper negotiation and the real restricted RPent cell runtime."""
from pathlib import Path
import tempfile
from time import perf_counter_ns
import unittest

from rsi_code.experiment_access import guard_executor
from rsi_code.executor import OfflineExecutor, RpentExecutor

from ..common import Decline, digest
from ..toolkit import ComputePort, catalog
from ..service import Service
from .fixtures import feedback, session, register, holding, advance
from .test_proposals import weak, release_case

CELL = Path(__file__).parents[1]/"examples/inspect_cell.py"


def bound_example():
    api, _ = catalog({}, ["inspect_grip"])
    s = session(tools_digest=digest(api))
    obj = register(s)
    s.publish("feedback", "window", feedback(s, obj))
    log = []
    port = ComputePort(s, base_tools={}, required=["inspect_grip"], remaining_ms=lambda: 200.,
                       deadline_ns=perf_counter_ns()+10**10, record=log.append)
    args = dict(object_ref=obj, side="right", feedback_ref="window", baseline_ref="right-rules")
    return s, port, log, args


class Port(unittest.TestCase):
    def test_rpent_helper_and_cell_contract(self):
        with tempfile.TemporaryDirectory() as td:
            s, port, log, args = bound_example()
            results = []
            for runtime in (OfflineExecutor(), RpentExecutor(td)):
                result = guard_executor(runtime).run(CELL.read_text(), port, {}, dict(inspect_args=args))
                self.assertIsNone(result.get("exception"))
                evidence = result["context"]["inspection"]
                self.assertEqual(evidence["status"], "reported")
                self.assertEqual(evidence["stability"], "unknown")
                results.append(evidence)
            self.assertEqual(results[0], results[1])
            self.assertEqual(len(log), 2)
            self.assertTrue(all(x["dispatch"] == "none" for x in log))
            failed = guard_executor(RpentExecutor(Path(td)/"invalid")).run(
                CELL.read_text(), port, {}, dict(inspect_args=dict(args, motion_authorized=True)))
            self.assertEqual(failed["context"]["inspection"]["reason"], "schema_mismatch")
            self.assertEqual(len(log), 2)

    def test_unpublished_skills_never_fall_through(self):
        s, port, log, args = bound_example()
        self.assertEqual(set(port.api()), {"inspect_grip"})
        r = port.call("move_bimanual", plan_id="p")
        self.assertEqual(r["status"], "unsupported_capability")
        self.assertFalse(r["motion_authorized"])
        base = port.api()
        self.assertEqual(catalog(base, [])[0], base)
        with self.assertRaises(Decline):
            catalog(base, ["inspect_grip"])
        with self.assertRaises(Decline):
            ComputePort(s, base_tools={}, required=["evaluate_grasp"], remaining_ms=lambda: 100.,
                        deadline_ns=perf_counter_ns()+10**9, record=log.append)

    def test_superseded_and_expired_feedback(self):
        s, req = weak()
        record = s.view().get("grip", req["grip_ref"])
        s.tick(record["clock"], record["valid_until_ns"]+1)
        self.assertEqual(Service(s).compute(req, remaining_ms=500)["reason"], "stale_feedback")
        s, req = release_case()
        before = s.view().get("grip", req["grip_ref"])
        w = feedback(s, before["object_ref"], epoch="new-grip")
        s.publish("feedback", "new", w)
        self.assertEqual(Service(s).compute(req, remaining_ms=500)["reason"], "superseded_feedback")
        with self.assertRaises(Decline):
            s.publish("feedback", "old-again", dict(w, grasp_epoch=before["grasp_epoch"]))

    def test_record_snapshots_and_change_during_review(self):
        s, obj, start, end = holding()
        v = s.view()
        copy = v.get("grip", end["evidence_ref"])
        copy["grip"] = "unknown"
        self.assertEqual(v.get("grip", end["evidence_ref"])["grip"], "load_verified")
        advance(s, 2)
        with self.assertRaises(Decline):
            s.commit(v)
        self.assertEqual(s.view().get("grip", end["evidence_ref"], history=True)["grip"], "load_verified")
        s.transition(state=3, frame="F3", observation="O3", right_calibration=digest("maintenance"))
        with self.assertRaises(Decline):
            s.view().get("grip", end["evidence_ref"], history=True)
