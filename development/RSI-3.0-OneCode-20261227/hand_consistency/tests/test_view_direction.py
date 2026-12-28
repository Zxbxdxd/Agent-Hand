"""Eligibility and geometry tests for the empty-hand ordering."""
from copy import deepcopy
import sys
from time import monotonic
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from hand_consistency import view_direction as v


class AdvisoryTests(unittest.TestCase):
    def setUp(self):
        k=np.array([[90.,0.,50.],[0.,90.,50.],[0.,0.,1.]])
        a=np.eye(4)
        a[:3,3]=[.0,0.,-.53]
        self.view=NS(depth=np.full((100,100),1.),shape=(100,100),near=.05,
                 sensor=a,rgb=a,K=k,k=k,error=None)
        self.ws=NS(tree=cKDTree([[.061,-.079,.145]]),frame="f",visibility=self.view,
                   groups={("right","hand"):np.array([0]),("right","forearm"):np.array([1])})
        self.host=NS(frame="f",latest=dict(calibration="current",stale=False))
        self.base=np.eye(4)
        self.palm=np.eye(4)
        self.palm[:3,3]=[.15,-.16,.12]
        raw=np.array([[i,j,k] for i in (-.007,.007) for j in (-.006,.006) for k in (-.006,.006)])
        self.start=np.stack([raw+self.palm[:3,3],raw+[.11,-.17,.111]])
        self.end=self.start+[.081,.063,.00]
        self.menu=[[-.025,.082,.044,-.6,-.04,.08],[-.028,.092,.011,-.6,-.04,.08]]
        self.request=[dict(right=dict(candidate="current"))]*2
        self.ref=dict(candidate="current",object_id="cup",instance_id="cup",frame_id="f",observation_id="f",
                 pose_source="current",calibration="current")
        self.report=dict(feasible=False,issues=["view_coverage_insufficient"],
                 environment=dict(checked=True,stale=False,hits=[]))
        dummy=NS(_box_axes=lambda b:(np.stack([np.eye(3)]*len(b)),None))
        m=patch.dict(sys.modules,{"rsi_oven2.palm_geometry":dummy})
        m.start()
        self.addCleanup(m.stop)

    def advice(self):
        return v.suggestion(self.ws,self.host,self.request,[],[{"right":self.ref}]*2,self.report,
                       (self.start,self.end,self.end,self.base,self.palm),self.menu)

    def test_order_is_advisory_only(self):
        before=deepcopy(self.report)
        hint=self.advice()
        self.assertEqual(self.report,before)
        self.assertEqual(len(hint["sorted"]),2)
        self.assertTrue(hint["full_preview_required"])
        self.assertIs(hint["motion_authorized"],False)
        self.assertEqual(hint["table"],self.menu)
        self.assertEqual(sorted(d["index"]for d in hint["sorted"]),[0,1])
        self.assertEqual(hint["candidate"],"current")

    def test_expired_or_inconsistent_frame(self):
        for field,bad in [("frame_id","other"),("object_id","door"),("candidate","old"),
                         ("pose_source","historical"),("calibration","rig")]:
            old=self.ref[field]
            self.ref[field]=bad
            self.assertIsNone(self.advice())
            self.ref[field]=old
        self.host.latest["stale"]=True
        self.assertIsNone(self.advice())
        self.host.latest["stale"]=False
        self.report["feasible"]=True
        self.assertIsNone(self.advice())

    def test_infeasible_box_and_expired_search(self):
        self.assertIsNone(v.footprint(self.view,self.start+[0.,0.,-1.]))
        self.assertIsNone(v.footprint(self.view,self.start+[.8,0.,0.]))
        self.assertFalse(v.compare(self.ws,self.start,self.base,self.palm,self.end,self.end,
                   self.menu,deadline=monotonic()-.1))
        self.ws.tree=cKDTree([self.start[0].mean(0)])
        self.assertEqual(v.risk(self.ws,self.start[None]),(1,1))
