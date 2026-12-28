import copy
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import sys
import numpy as np
from hand_consistency import compact_entry as compact


class Entrance(TestCase):
    def setUp(self):
        self.wt=np.eye(4);self.wt[:3,3]=[.4,.2,.73]
        self.reg=dict(world_T_object=self.wt,frame_id="f",cad="cup")
        self.c=dict(side="right",pregrasp=[dict(position_in_object_m=[.02,.04,.03],joints_rad=[2.,3.])],
                    squeeze=[dict(position_in_object_m=[.02,.01,.03],joints_rad=[4.,5.])])
        self.before=copy.deepcopy(self.c)
        self.offset=np.array([-.002,0.,.005])

    def test_only_entry_changes(self):
        def pose(q):
            p=np.eye(4);p[:3,3]=q["position_in_object_m"]
            return p
        with patch.dict(sys.modules,{"rsi_agent_hand.common":NS(frame=pose)}):
            seed=compact.start(self.c,self.reg,np.array([0.,0.,1.]),np.array([.20,.26,1.21]),(.035,-.025,.18))
        def search(inputs,*a,**kw):
            self.assertEqual(inputs["pregrasp"][-1]["joints_rad"],[2.,3.])
            self.assertEqual(inputs["squeeze"][-1]["joints_rad"],[4.,5.])
            np.testing.assert_allclose(inputs["squeeze"][-1]["position_in_object_m"],[.018,.01,.035])
            np.testing.assert_allclose(kw["seed"][:3,3],seed[:3,3]+self.offset)
            return dict(xyz=kw["seed"][:3,3]+self.wt[:3,3])
        new=compact.fit(search,self.c,self.reg,None,None,None,None,None,None,None,None,seed,self.offset)
        self.assertEqual(self.c,self.before)
        np.testing.assert_allclose(new["xyz"],seed[:3,3]+self.wt[:3,3])

    def test_partial_opening_uses_original(self):
        with patch("hand_consistency.coherent.fit",return_value="original"),patch(
                "hand_consistency.view_direction.footprint",return_value=None):
            ws=NS(visibility=NS(error=None),frame="f")
            self.assertEqual(compact.choose(None,self.c,self.reg,None,{},None,None,None,None,
                      NS(world=lambda q:None),None,None,self.offset,ws),"original")
