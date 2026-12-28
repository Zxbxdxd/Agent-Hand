import unittest
from hand_consistency.open_path import propose


class TestOpenPath(unittest.TestCase):
    def setUp(self):
        self.ids=dict(observation_id="t",frame_id="t",object_id="cup",instance_id="cup-0")
        self.raw=dict(id="pid",side="right",binding=dict(self.ids,identity=dict(self.ids)))
        self.reg=dict(self.ids,cad="cup")
        self.offer=dict(xyz=[.1,.32,.94],xyzw=[0.,0.,0.,1.],table_gap_m=.02)
        self.result=dict(status="screened_out",reasons=["check_contact_part","visibility_unverified"],
                 path_sha256="b"*64,features=dict(wrist_turn_deg=43.,max_wrist_fraction=.96,minimum_support_m=.018))

    def evaluate(self):
        return propose(self.raw,"right",self.reg,self.offer,self.result)

    def test_only_open_reference(self):
        r=self.evaluate()
        self.assertEqual("needs_original_preview",r["status"])
        self.assertEqual(r["unresolved"],self.result["reasons"])
        self.assertFalse(r["motion_authorized"])
        self.assertTrue(r["full_preview_required"])
        self.assertNotIn("joints_rad",r)
        self.assertNotIn("squeeze",r)
        self.assertEqual(self.raw["id"],r["candidate"])

    def test_other_collision_cannot_be_suggested(self):
        for problem in ("support_clearance","original_object_sweep","shoulder_shift","other_hand_envelope"):
            self.result["reasons"]=["check_contact_part",problem]
            self.assertIsNone(self.evaluate())

    def test_changed_instance_and_bound(self):
        self.reg["instance_id"]="new"
        with self.assertRaises(ValueError): self.evaluate()
        self.reg["instance_id"]="cup-0"
        self.result["features"]["max_wrist_fraction"]=1.00001
        self.assertIsNone(self.evaluate())
        self.result["features"]["max_wrist_fraction"]=1.
        self.offer["table_gap_m"]=.002999
        self.assertIsNone(self.evaluate())
