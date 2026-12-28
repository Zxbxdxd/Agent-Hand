"""Stored refusal and versioned early-approach candidate. Never call a dispatcher."""
from copy import deepcopy
import ast
import unittest

import numpy as np

from ..candidate.assemble import verify, build_cell
from ..legacy import reconcile_execution
from ..review.disagreement import FOLDER
from ..review.history import receipts
from ..review.results import D, read, assessment_delta, same_observation, verify_metrology


class TrialProof(unittest.TestCase):
    def test_live_refusal_has_precedence_and_no_assumed_cause(self):
        info = assessment_delta()
        self.assertTrue(info["preview_accepted"])
        self.assertEqual(info["execution_status"],"declined")
        self.assertTrue(info["physical_clock_advanced"])
        self.assertFalse(info["state_changed"])
        self.assertFalse(info["comparison"]["executed"])
        self.assertFalse(info["cause_identified"])
        self.assertTrue(all(info["anchored_recheck_feasible"]))
        self.assertEqual(verify(), info["simulation"]["program"])
        self.assertFalse(info["simulation"]["task_accepted"])
        log = receipts(FOLDER/"tools.json.gz")
        a,b=log[13:15]
        bad = dict(b["output"], physical_state_unknown=True)
        unknown = reconcile_execution(a["args"], a["output"], b["args"], bad)
        self.assertIsNone(unknown["executed"])
        self.assertFalse(unknown["automatic_retry"])
        modified = deepcopy(b["args"])
        modified["segments"][0]["seconds"] += .1
        self.assertFalse(reconcile_execution(a["args"],a["output"],modified,b["output"])["exact_plan"])

    def test_same_frame_and_shortlist(self):
        data = same_observation()
        self.assertEqual(data["prior_previews_matched"],10)
        self.assertEqual(data["unique_trajectories"],3)
        self.assertEqual(data["depth_and_visibility_pass"],0)
        self.assertEqual(data["solve_pair"]["attempts"],108)
        self.assertTrue(data["solve_pair"]["equivalent"])
        self.assertFalse(data["noncontact"]["wrist"]["contact_permission"])
        self.assertTrue(data["source"]["archive_verified"])

    def test_all_retained_unloaded_and_challenge_records(self):
        a = verify_metrology(D/"hand-v2-encoders-20261227")
        b = verify_metrology(D/"hand-v2-terminal-window-20261227", edge=True)
        self.assertEqual(a["model_sha256"],b["model_sha256"])
        self.assertEqual(b["replayed"],36)
        self.assertEqual(sum(a["counts"].values()),120)
        self.assertEqual(sum(b["counts"].values()),180)
        self.assertEqual(b["counts"]["fn"],2)
        self.assertTrue(all(e["digit"] == "pinky" for e in b["failed_examples"]))

    def test_variant_uses_current_frame_no_stored_world_target(self):
        src = build_cell()
        fn = next(n for n in ast.parse(src).body if getattr(n,"name","")=="clear_raised_palm")
        self.assertEqual(sum(isinstance(n,ast.Call) and getattr(n.func,"id","")=="execute"
                             for n in ast.walk(fn)),1)
        self.assertNotIn("seed",ast.get_source_segment(src,fn))
        log = receipts(FOLDER/"tools.json.gz")
        robot = log[10]["output"]["observation"]["robot"]
        base = np.array(robot["base_T"])
        h = np.array(robot["hands"]["right"]["fk"])
        target = log[13]["args"]["segments"][0]["right"]
        direction = np.array([-.30,.50,.45])
        np.testing.assert_allclose(target["delta_m"], base[:3,:3] @ direction*(.085/np.linalg.norm(direction)),
                                   rtol=0.,atol=1e-12)
        np.testing.assert_allclose(target["rotvec"], .22*h[:3,1], rtol=0.,atol=1e-12)
        self.assertEqual(set(target),{"delta_m","rotvec","use_measured","express"})
        self.assertEqual(read(FOLDER/"release.json")["control"]["fingers"], "Revo2")
