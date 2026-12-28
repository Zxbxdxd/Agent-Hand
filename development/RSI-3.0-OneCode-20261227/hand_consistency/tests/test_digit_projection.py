from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch
import numpy as np
from hand_consistency.digit_screen import estimate
from hand_consistency.candidate_rank import without_comments
from hand_consistency.candidate_size import source,package


class DigitProjection(unittest.TestCase):
    def test_hand_state_must_match(self):
        raw=np.ones((2,8,3))
        hand=NS(world=lambda h,source:raw+h[source][0])
        sample=dict(encoder_rad=np.zeros(6),command_rad=np.full(6,.015))
        expected=estimate(hand,sample,np.eye(4),raw)
        np.testing.assert_allclose(expected,raw+.015)
        for key,bad in (("command_rad",np.full(6,.09)),("encoder_rad",np.ones(4)),("encoder_rad",np.full(6,np.nan))):
            with self.assertRaises(ValueError):estimate(hand,dict(sample,**{key:bad}),np.eye(4),raw)
        with self.assertRaises(ValueError):estimate(hand,sample,np.eye(4),raw+.005)

    def test_no_string_or_source_line_changes(self):
        text='x=1\n# removed\ny="""test\n# remains\n"""\n'
        compressed=without_comments(text)
        self.assertIn("# remains",compressed)
        self.assertNotIn("# removed",compressed)
        self.assertEqual(text.count("\n"),compressed.count("\n"))

    def test_assembled_ranker_keeps_measured_origin(self):
        prior,experiment=source()
        self.assertEqual(set(prior),set(experiment))
        self.assertLessEqual(package(experiment),package(prior))
        self.assertEqual(prior["rsi_oven2/probe.py"],experiment["rsi_oven2/probe.py"])
        from time import monotonic
        env={"__name__":"rsi_oven2.free_sweep_rank","__package__":"rsi_oven2"}
        exec(compile(experiment["rsi_oven2/free_sweep_rank.py"],"<candidate>","exec"),env)
        seen=[]
        def hit(points,*a,**kw):
            seen.append(points)
            return (0,1)
        def cloud(source,ws):
            return NS(world=lambda trial,source:ws.measured+trial[source][0]*.01)
        m=NS(frame="f",tree=NS(n=5),groups={("right","hand"):np.array([0,1])},
             start=np.zeros(6),measured=np.zeros((2,8,3)),_mesh_gap=lambda *args:0.0)
        actuators=NS(qadr=np.arange(6),active_rows=np.arange(6),profile=NS(vector=lambda v:v))
        app=NS(frame="f",host=NS(hands={"right":actuators}),solver=NS(hands={"right":object()}),
             latest=dict(stale=False,calibration="current"))
        ctx=[(None,{"right":np.full(6,.05)}),None]
        with patch.dict(sys.modules,{
              "rsi_oven2":NS(),"rsi_oven2.entry_geometry":NS(HandCloud=cloud),
              "rsi_oven2.palm_geometry":NS(depth_hit=hit,_arc_margin=lambda x:np.zeros((len(x)-1,2)))}):
            table=[[-.017,.067,.064,-.47,-.085,.235]]
            ranked=[dict(index=0,orientation=.9,nominal_edge_px=11.)]
            args=m,m.measured,np.eye(4),np.eye(4),table,ranked,monotonic()+1.,app,ctx
            got=env['attach'](*args)
            self.assertEqual(len(seen),2)
            for path in seen:
                self.assertEqual(len(path),38)
                np.testing.assert_array_equal(path[0],m.measured)
                np.testing.assert_allclose(path[1],m.measured+.0005)
            self.assertFalse(got[0]["depth_estimate"]["approval"])
            self.assertFalse(got[0]["depth_estimate"]["straight"]["clear"])
            app.latest["stale"]=True
            with self.assertRaises(ValueError):env['attach'](*args)
            self.assertEqual(len(seen),2)
