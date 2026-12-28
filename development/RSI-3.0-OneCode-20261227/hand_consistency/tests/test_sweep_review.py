from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import unittest
import numpy as np

from rsi3_harness import transit
with patch.dict(sys.modules, {
    "rsi_oven2.probe":NS(Workspace=object),
    "rsi_oven2":NS(palm_geometry=NS()),
    "rsi_oven2.forearm_witness":NS(prove=None),
    "rsi_oven2.transit":transit,
}):
    from hand_consistency import sweep_review as sr
    from hand_consistency import incline


class SweepTests(unittest.TestCase):
    def test_robot_coordinates_only(self):
        m=NS(nq=49,njnt=31,body_rootid=np.array([0,1,1,3]),
             jnt_bodyid=np.array([1]+[2]*29+[3]),jnt_qposadr=np.r_[0,7:37])
        self.assertEqual(list(sr.robot_indices(m,1)),list(range(36)))

    def test_binding_identity(self):
        inputs=[{"right":{"candidate":"A"}}]
        for mismatch in ("B",None):
            self.assertFalse(sr.known_candidate(inputs,[{"right":{"candidate":mismatch}}]))
        self.assertFalse(sr.known_candidate(inputs,[{"right":{"candidate":"A"},"rigid":"cup"}]))
        self.assertTrue(sr.known_candidate(inputs,[{"right":{"candidate":"A"}}]))

    def test_reject_subreserve_and_missing_rows(self):
        ws=NS(start=np.zeros(10),tree=NS(n=182))
        args=(ws,dict(knots=[[np.ones(10),np.ones(10)]]),1,"right",np.ones((3,6,8,3)),np.ones((2,6)))
        ok=dict(separated=True,intervals=2,links=6,tests=17,points=182,closest_reserve_mm=.03,padding_mm=3.)
        for changes in ({},{"closest_reserve_mm":.01},{"padding_mm":2.5},{"intervals":1},{"points":181},
                        {"separated":False},{"closest_reserve_mm":None}):
            with patch.object(sr,"prove",return_value=dict(ok,**changes)):
                self.assertEqual(sr.current_proof(*args)["certified"],not bool(changes))


class RollTests(unittest.TestCase):
    def test_relative_wrist_only(self):
        from test_approach import prepare
        h,r=prepare()
        hands=h.sense()["hands"]
        ref,meta=transit.project(r,hands,h.transit_palms,.02)
        new,note=incline.angle_pose(ref,r,meta,hands,.49)
        self.assertTrue(np.array_equal(new.markers[:,:4],ref.markers[:,:4]))
        self.assertTrue(np.array_equal(new.rotations[:,:4],ref.rotations[:,:4]))
        self.assertTrue(np.array_equal(new.markers[0],r.markers[0]))
        self.assertLess(note["fixed_center_error_m"],1e-10)
        self.assertAlmostEqual(note["roll_right_rad"],.49)
        self.assertTrue(note["full_check_required"])
        self.assertFalse(note["motion_authorized"])
        with self.assertRaises(ValueError):incline.angle_pose(ref,r,meta,hands,1.2)

class ElbowTests(unittest.TestCase):
    @staticmethod
    def setup_elbow():
        m=NS(body=lambda b:NS(name="robot_1/right_elbow_link"),
             body_rootid=[0,1,1],geom_bodyid=[2])
        return NS(ik=NS(m=m,root=1),body=[2],groups={("right","elbow"):[0]},
                  links=[0],primitives=[False],geom_ids=[0],vertices=[np.ones((3,3))],
                  tree=NS(n=2),_mesh_gap=lambda k,r,i,p,q:(k,r,i))

    def test_elbow_link_mapping_and_fail_closed(self):
        from hand_consistency.elbow import group
        ws=self.setup_elbow()
        proxy=group(ws,"right")
        self.assertIs(proxy.tree,ws.tree)
        self.assertEqual(proxy._mesh_gap("right","forearm",0,None,None),("right","elbow",0))
        for side,role in (("left","forearm"),("right","elbow")):
            with self.assertRaises(ValueError):proxy._mesh_gap(side,role,0,None,None)
        for key,val in (("groups",{("right","elbow"):[]}),("primitives",[True]),("body",[1])):
            ws=self.setup_elbow()
            setattr(ws,key,val)
            with self.assertRaises(ValueError):group(ws,"right")
        for key,val in (("body",lambda b:NS(name="robot_1/left_elbow_link")),
                        ("body_rootid",[0,1,3]),("geom_bodyid",[1])):
            ws=self.setup_elbow()
            setattr(ws.ik.m,key,val)
            with self.assertRaises(ValueError):group(ws,"right")

    def test_elbow_requires_margin_and_all_points(self):
        ws=self.setup_elbow()
        ws.start=np.zeros(9)
        fake=NS(joint_bow=lambda *a:np.array([[.021],[.006]]))
        boxes=np.ones((3,1,8,3))
        args=(ws,dict(knots=[[np.ones(9),np.ones(9)]]),1,"right",boxes)
        with patch.dict(sys.modules,{"rsi_oven2.forearm_witness":fake}),patch.object(
                sr,"kernel",NS(_arc_margin=lambda b:np.array([[.005],[.014]]))):
            self.assertIsNone(sr.current_proof(*args,None,"elbow"))
            for data,ok in ((dict(separated=False,remaining_mm=-.05),False),
                        (dict(separated=True,tests=0,points=1),False),
                        (dict(separated=True,tests=0,points=2),True)):
                with patch.object(sr,"prove",return_value=dict(data,intervals=2,padding_mm=3.)) as stub:
                    got=sr.current_proof(*args,np.array([[.007],[.012]]),"elbow")
                    self.assertEqual(got["certified"],ok)
                    np.testing.assert_allclose(stub.call_args.args[-1],[[.02101],[.01401]])
