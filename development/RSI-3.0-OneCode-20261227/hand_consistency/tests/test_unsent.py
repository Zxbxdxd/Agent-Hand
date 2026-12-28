from types import SimpleNamespace as NS
from time import monotonic
from unittest import TestCase
from unittest.mock import patch,Mock
import sys
import numpy as np

from hand_consistency.unsent import examine,choose
from test_approach import prepare
from rsi3_harness import transit


class Candidate(TestCase):
    def setUp(self):
        patcher=patch.dict(sys.modules,{"rsi_oven2.transit":transit})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.host,ref=prepare()
        self.ref=ref
        self.fn=Mock()
        self.host.workspace=NS(frame=self.host.frame,check_stance=self.fn)
        self.report=[dict(index=i,approval=False,registered=None) for i in range(3)]
        self.ranking=[((0,i),ref,{"id":i})for i in range(3)]

    def choose(self,span=5):
        return choose(self.host,np.zeros(3),self.ranking,self.report,monotonic()+span)

    def test_refused_candidate_excluded(self):
        from copy import deepcopy
        alternate=deepcopy(self.ref)
        alternate.markers[5:,3,0]+=.007
        self.ranking[1]=((0,1),alternate,{"id":1})
        self.fn.side_effect=[ValueError("stance sweep left forearm vs depth, preview retract first"),
                             dict(held_clearance="not_applicable")]
        self.assertFalse(examine(self.host,np.zeros(3),self.ref,self.report[0]))
        index,ref,p=self.choose()
        self.assertEqual(index,1)
        self.assertEqual(self.fn.call_count,2)
        self.assertEqual(self.report[1]["continuous"]["frame_id"],self.host.frame)
        self.assertIs(self.report[1]["continuous"]["motion_authorized"],False)
        self.assertIs(self.report[1]["continuous"]["submitted"],False)

    def test_never_clear_from_sample_alone(self):
        self.fn.side_effect=ValueError("stance sweep right hand vs cup, preview retract first")
        with self.assertRaisesRegex(ValueError,"no clear unsubmitted"):self.choose()
        self.assertEqual(self.fn.call_count,1)
        self.assertFalse(self.report[0]["continuous"]["clear"])
        for row in self.report[1:]:
            self.assertEqual(row["deferred"]["blocked_side"],"right")
            self.assertIs(row["deferred"]["approved"],False)
            self.assertNotIn("continuous",row)

    def test_other_hand_change_does_not_reissue_known_blocker(self):
        from copy import deepcopy
        for i in (1,2):
            other=deepcopy(self.ref)
            other.markers[9:,4,2]+=.008*i
            self.ranking[i]=((0,i),other,{"id":i})
        self.fn.side_effect=ValueError("stance sweep left hand vs depth, preview retract first")
        with self.assertRaisesRegex(ValueError,"no clear unsubmitted"):self.choose()
        self.assertEqual(self.fn.call_count,1)
        self.assertEqual(self.report[2]["deferred"]["first"],0)

    def test_stale_deadline_and_mutation(self):
        with self.assertRaises(ValueError):self.choose(-1)
        self.host.latest["stale"]=True
        with self.assertRaises(ValueError):self.choose()
        self.fn.assert_not_called()
        self.host.latest["stale"]=False
        def mutate(h,q,r):
            r.markers[-1,4,0]+=.01
            return dict(held_clearance="not_applicable")
        self.fn.side_effect=mutate
        with self.assertRaisesRegex(ValueError,"changed empty-hand"):self.choose()
