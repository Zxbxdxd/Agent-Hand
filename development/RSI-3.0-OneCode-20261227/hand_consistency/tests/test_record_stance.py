import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import json
import tempfile
import numpy as np
from unittest.mock import Mock

from hand_consistency.record_stance import record
from test_approach import prepare


class SignedWalk(unittest.TestCase):
    def test_scope_and_identity(self):
        h,ref=prepare()
        initial=np.zeros((44,8,3))
        h.workspace=NS(frame=h.frame,sample=lambda scene:initial,ik=Mock())
        h.commands=[{}]
        with tempfile.TemporaryDirectory() as root:
            h.out=Path(root)
            record(h,np.zeros(5),ref)
            info=json.loads((h.out/"nominal-stance.jsonl").read_text())
            self.assertFalse(info["motion_authorized"])
            self.assertEqual(info["call"],2)
            with np.load(h.out/info["file"],allow_pickle=False) as x:
                self.assertEqual(set(x.files),{"markers","rotations","yaw","initial_boxes"})
                for key in x.files:
                    self.assertEqual(info["sha256"][key],hashlib.sha256(x[key].tobytes()).hexdigest())
                np.testing.assert_array_equal(x["rotations"],ref.rotations)
                np.testing.assert_array_equal(x["markers"],ref.markers)
            ref.held=("left",)
            h.commands.append({})
            record(h,np.zeros(5),ref)
            self.assertEqual(len(list(h.out.glob("*.npz"))),1)
