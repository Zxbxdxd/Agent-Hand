"""The task may request a new wrist orientation, never rewrite a registration."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from copy import deepcopy

import numpy as np
from hand_consistency import tangent as t


class Tangent(TestCase):
    def setUp(self):
        self.origin=[-.0052,.001,.0046]
        self.normal=np.array([-.016,.004,1.])
        self.normal/=np.linalg.norm(self.normal)

    def test_bounded_and_parallel(self):
        samples=list(t.choices(self.origin,self.normal,.0014,.009))
        np.testing.assert_array_equal(samples[0][-1],self.origin)
        self.assertEqual(len(samples),8)
        for _,delta,end in samples:
            self.assertLessEqual(np.linalg.norm(end),.009)
            self.assertLess(np.linalg.norm(delta),.000708)
            self.assertAlmostEqual(self.normal@delta,0.,places=12)
            np.testing.assert_allclose(end-delta,self.origin)

    def test_no_extrapolation_or_missing_support(self):
        for z in (0.,-.001,.0031,float("nan")):
            self.assertFalse(list(t.choices(self.origin,self.normal,z,.009)))
        for value in (.0,.0001,.00901):
            self.assertFalse(list(t.choices(self.origin,self.normal,.001,value)))
        self.assertFalse(list(t.choices(self.origin,[1.,0.,0.],.001,.009)))

    def test_disposition_and_object_immutable(self):
        ws=NS(frame="frame",visibility=NS(error=None))
        reg=dict(frame_id="frame",world_T_object=np.eye(4).tolist(),source="sam3_wapr_rgbd",
                  profile=dict(bounds=[[-.03,-.03,-.05],[.03,.03,.05]]),
                  calibration="current",pose_source="current")
        prior=dict(frame_id="frame",delta_m=self.origin,motion_authorized=False)
        source=deepcopy([reg,prior])
        def suggest(seq):
            with patch.object(t,"points",return_value=[]),patch.object(t,"count",side_effect=seq):
                return t.refine(ws,reg,{},None,None,dict(normal_object=self.normal,p90_m=.0014,bounds_object_m=[[-.1,-.1,-.06],[.1,.1,.04]]),prior,.009)
        for values in ([None],[0],[2,None],[1]*8):
            self.assertIsNone(suggest(values)["tangent"])
        moved=suggest([5,3,2,0])
        self.assertNotEqual(moved["delta_m"],prior["delta_m"])
        self.assertEqual([reg,prior],source)
        self.assertTrue(moved["tangent"]["preview_required"])
        self.assertFalse(moved["tangent"]["motion_authorized"])
        self.assertFalse(moved["motion_authorized"])
        ws.frame="expired"
        self.assertIsNone(suggest([])["tangent"])
