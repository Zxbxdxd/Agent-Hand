import unittest
from hand_consistency.segment_report import classify


class CheckCoverage(unittest.TestCase):
    def setUp(self):
        self.proof=dict(certified=True,unknown_is_obstacle=True,candidate_exemption=False,
                        checked=986,total=986,motion_authorized=False)
        self.record=dict(frame_id="f",stage="optical_bound",segment=2,side="right",
                         certificate=self.proof,broad={"reason":"foreground_depth"})
        self.env=dict(stale=False,checked=True,frame_id="f",inspection=[self.record],
                     visibility=dict(required=True,hands=["right"],status="unverified",
                         gaps=[dict(segment=1,side="right")]))
        self.answer=dict(environment=self.env)

    def test_closed_stage_does_not_certify_origin(self):
        self.assertTrue(classify(self.answer,2,"squeeze")["covered"])
        self.assertFalse(classify(self.answer,1,"pregrasp")["covered"])
        self.env["stale"]=True
        self.assertFalse(classify(self.answer,2,"squeeze")["covered"])

    def test_residual_or_incomplete_proof_cannot_pass(self):
        for key,change in (("checked",985),("checked",987),("candidate_exemption",True),
                           ("motion_authorized",True),("unknown_is_obstacle",False)):
            self.record["certificate"]=dict(self.proof,**{key:change})
            self.assertFalse(classify(self.answer,2,"squeeze")["covered"])
        self.record["certificate"]=self.proof
        self.record["frame_id"]="previous"
        self.assertFalse(classify(self.answer,2,"squeeze")["covered"])
        self.record["frame_id"]="f"
        self.env["visibility"]["gaps"].append(dict(segment=2,side="right"))
        self.assertFalse(classify(self.answer,2,"squeeze")["covered"])
