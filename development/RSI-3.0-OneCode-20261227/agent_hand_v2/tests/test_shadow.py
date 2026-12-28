"""Host journal dry run with already exposed feedback. This module never opens a scope."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi3_harness import sim_log
from ..common import digest, clone
from ..review.baseline import T, read
from ..review.history import FILES, receipts
from ..review.shadow_trial import JournalWithEvidence, snapshot, trial


class Sidecar(unittest.TestCase):
    def test_same_public_response_as_original_host(self):
        binding = read(T/"runs/r3-m0083-17203/binding.json")
        binding["diagnostic_harness"] = sim_log.contract(expose=True)
        binding["tracking_graph"] = read(T/"runs/r3-m0083-17203/release.json")["graph"]
        manifest = dict(modules=snapshot(), mode="offline_test_only")
        binding["simulation_request"] = dict(source_authority_sha256=trial.data_hash(
            json.dumps(manifest, sort_keys=True).encode()))
        with tempfile.TemporaryDirectory() as temp, patch("subprocess.Popen", side_effect=AssertionError):
            p = Path(temp)
            regular, shadow = p/"original", p/"shadow"
            regular.mkdir()
            shadow.mkdir()
            # Only a test local provenance record. No active grant or emulator configuration.
            (shadow/"scope-open.json").write_text(json.dumps(dict(scoped_authorizations=[
                dict(source_authority=manifest, enabled=False)])))
            (shadow/"release.json").write_bytes((T/"runs/r3-m0083-17203/release.json").read_bytes())
            base = sim_log.SimulationLog(binding, regular)
            observer = JournalWithEvidence(binding, shadow)
            items = receipts(FILES["lift-83"])
            before = {}
            for n, row in enumerate(items, 1):
                reply = row["output"]
                original = clone(reply)
                context = dict(remaining_s=20., budget_current=True, remaining_calls=2)
                args = (n, row["skill"], row["args"], reply, before, reply["observation"], .01)
                one = base.observe(*args, context=context)
                two = observer.observe(*args, context=context)
                self.assertEqual(digest(original), digest(reply))
                self.assertEqual(digest(one), digest(two))
                before = reply["observation"]
            records = [json.loads(line) for line in observer.log.read_text().splitlines()]
            self.assertEqual(len(records), len(items))
            self.assertTrue(all(x["v2_status"] == "completed" and not x["returned_to_program"] for x in records))
