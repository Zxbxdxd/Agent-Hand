"""Check the OneCode side of failed-preview guidance without any robot call."""
import ast
import json
import math
from pathlib import Path
import unittest


class Binding(unittest.TestCase):
    source="h41"
    expected=[4]

    def setUp(self):
        base=Path(__file__).resolve().parents[1]/"variants"/self.source
        tree=ast.parse((base/"putin_oven2.py").read_text())
        selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="preview"]
        code=compile(ast.Module(body=selected,type_ignores=[]),"<read-only-policy>","exec")
        entry=dict(object_id="cup",observation_id="o",frame_id="f",instance_id="m")
        menu=json.loads((base/"profile.json").read_text())["view_menu"]
        self.rows=[dict(right=dict(candidate="id"))]*2
        self.item=dict(entry,side="right",motion_authorized=False,role="free",table=menu,
               full_preview_required=True,schema="empty-reference-rank/1",candidate="id",
               computed_ms=10.,sorted=[dict(index=2,rank=3.,nominal_edge_px=1.,orientation=.94),
                         dict(index=4,rank=4.,nominal_edge_px=20.,orientation=.95)])
        self.result=dict(registration_bindings=self.rows,assessment=dict(
          feasible=False,issues=["view_coverage_insufficient"],
          environment=dict(stale=False,checked=True,frame_id="f",empty_reference=self.item)))
        def stop(msg,locked):
            self.assertTrue(locked)
            raise ValueError(msg)
        self.state=dict(identities={"cup":entry},frames=["f"],moved=False)
        class Host:
            def __call__(self_,name,**kwargs):
                self.assertEqual(name,"preview_bimanual")
                return self.result
        env=dict(state=self.state,math=math,view_menu=menu,call=Host(),stop=stop)
        exec(code,env)
        self.preview=env["preview"]

    def test_still_declined(self):
        self.assertIsNone(self.preview(self.rows))
        self.assertEqual(self.state["empty_reference"]["order"],self.expected)
        self.assertNotIn("bindings",self.state)

    def test_prior_or_unclear_requests_cannot_change_route(self):
        for name,value in [("frame_id","previous"),("observation_id","old"),("candidate","different"),
                             ("side","left"),("motion_authorized",True),("table",[])]:
            old=self.item[name]
            self.item[name]=value
            with self.assertRaises(ValueError):self.preview(self.rows)
            self.item[name]=old
        self.state["moved"]=True
        with self.assertRaises(ValueError):self.preview(self.rows)

    def test_duplicate_or_nonfinite_order(self):
        self.item["sorted"][1]["index"]=2
        with self.assertRaises(ValueError):self.preview(self.rows)
        self.item["sorted"][1].update(index=3,rank=float("nan"))
        with self.assertRaises(ValueError):self.preview(self.rows)

class OriginCut(Binding):
    source="h49"
    # This earlier branch returned the complete soft ranking, including
    # edge cases, even though the preflight itself still refused the plan.
    expected=[2,4]

    def test_blocker_cannot_grant_clearance(self):
        self.item["origin_conflict"]=dict(schema="measured-opening-obstruction/1",frame_id="f",
                 side="right",kind="unassigned_return",negative_only=True,physical_collision=None,
                 at_measured_origin=True,grasp_permission=False,optical_z_m=.31,point_z_m=.35,interior_m=.001)
        self.assertIsNone(self.preview(self.rows))
        self.assertEqual(self.state["origin_cut"]["candidate"],"id")
        self.item["origin_conflict"]["grasp_permission"]=True
        with self.assertRaisesRegex(ValueError,"unbound_measured_origin"):self.preview(self.rows)

class Combined(OriginCut):
    source="h51"
    expected=[4]

class Adaptive(Combined):
    source="h79"

    def test_geometric_risk_before_elevation(self):
        item=self.item["sorted"][1]
        item.update(sampled_overlap=2,sampled_near=7)
        self.item["sorted"].extend([dict(item,index=10),dict(item,index=5,sampled_overlap=0,sampled_near=0)])
        self.assertIsNone(self.preview(self.rows))
        self.assertEqual(self.state["empty_reference"]["order"],[5,10,4])
        self.assertEqual(self.state["empty_reference"]["bends"],[10])

    def test_combined_unloaded_curve_no_replay(self):
        from unittest.mock import Mock
        from types import SimpleNamespace as NS
        import numpy as np
        source=(Path(__file__).resolve().parents[1]/"variants"/self.source/"putin_oven2.py").read_text()
        f=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="clear_raised_palm")
        preview=Mock(return_value=None)
        actual=Mock()
        left=np.eye(4)
        left[:3,3]=[.165,.173,.15]
        env=dict(state=self.state,ctx={},np=np,math=math,preview=preview,execute=actual,
            empty_for_alignment=lambda:True,view_menu=self.item["table"],hand=lambda s:dict(fk=left),
            fingers=lambda s:np.zeros(6),matrix=lambda a:a,
            robo=NS(helper_info=lambda name:dict(effect="read_only"),validate_call=lambda *a:dict(valid=True)))
        exec(compile(ast.Module(body=[f],type_ignores=[]),"<curve>","exec"),env)
        for j in (10,11,12,13):
            self.state.update(transit_checked=True,empty_reference=dict(frame="f",order=[j],bends=[j]))
            self.assertFalse(env["clear_raised_palm"](np.eye(4),None,np.eye(4),np.array([.16,-.18,.166])))
            segments=preview.call_args.args[0]
            desired=env["view_menu"][j]
            self.assertEqual(len(segments),2)
            for side,delta in (("right",desired[:3]),("left",[-.010,.032,.012])):
                a,b=[x[side]for x in segments]
                self.assertTrue(a["use_measured"])
                self.assertNotIn("use_measured",b)
                self.assertFalse((set(a)|set(b))-
                      {"express","delta_m","rotvec","use_measured"})
                np.testing.assert_allclose(np.add(a["delta_m"],b["delta_m"]),delta,atol=1.e-12)
            np.testing.assert_allclose(np.add(*[q["right"]["rotvec"]for q in segments]),desired[3:])
        self.assertEqual(preview.call_count,4)
        actual.assert_not_called()

class Ray(Combined):
    source="h80"

    def setUp(self):
        import numpy as np
        super().setUp()
        self.preview.__globals__["np"]=np
        self.state.update(wrist_aligned=True,pregrasped=True)

    def test_nonbinding_ray_only_on_current_reference(self):
        self.item["lens_ray"]=dict(schema="whole-route-ray/1",frame_id="f",side="right",candidate="id",
                distance_m=.37,unit_world=[0.,0.,1.],motion_authorized=False,full_coverage_required=True)
        self.assertIsNone(self.preview(self.rows))
        self.assertEqual(self.state["lens_route"]["candidate"],"id")
        self.assertNotIn("bindings",self.state)
        for k,v in (("frame_id","other"),("unit_world",[1.,1.,0.]),("motion_authorized",True),
                    ("candidate","other"),("full_coverage_required",False)):
            lens=self.item["lens_ray"]
            old=lens[k]
            lens[k]=v
            with self.assertRaisesRegex(ValueError,"unbound_lens_route"):self.preview(self.rows)
            lens[k]=old
        self.result["assessment"]["environment"]["visibility"]=dict(gaps=[dict(segment=2)])
        self.assertIsNone(self.preview(self.rows))
        self.assertNotIn("lens_route",self.state)

class BothPaths(Ray):
    source="h82"

    def test_path_ranking_is_not_motion_authority(self):
        def estimate(k,straight,curve):
            def profile(clear):
                return dict(samples=37,hit=None if clear else [10,1],clear=clear)
            return dict(self.item["sorted"][1],index=k,sampled_overlap=3,sampled_near=4,
                     depth_estimate=dict(approval=False,frame_id="f",scope="nominal_unloaded_right",
                              straight=profile(straight),bend=profile(curve)))
        self.item["sorted"]=[estimate(10,False,True),estimate(1,True,False),estimate(2,False,False)]
        self.assertIsNone(self.preview(self.rows))
        self.assertEqual(self.state["empty_reference"]["order"],[1,10,2])
        self.assertEqual(self.state["empty_reference"]["bends"],[10])
        self.item["sorted"][0]["depth_estimate"]["approval"]=True
        with self.assertRaisesRegex(ValueError,"unbound_wrist_depth"):
            self.preview(self.rows)

class ControlledYaw(BothPaths):
    source="h84"

    def test_use_less_coupled_pose_only_after_clearance(self):
        self.item["sorted"]=[dict(self.item["sorted"][1],index=k,sampled_overlap=int(k==16),sampled_near=int(k==16))
                             for k in (0,1,10,16,18)]
        self.assertIsNone(self.preview(self.rows))
        self.assertEqual(self.state["empty_reference"]["order"][0],18)
        self.assertEqual(self.state["empty_reference"]["order"][-1],16)
        self.assertNotIn("bindings",self.state)

class DwellPreference(Combined):
    source="h96"

    def test_dwell_band_only_prioritizes_clear_poses(self):
        data=self.item["sorted"][1]
        examples=self.item["table"]
        prior=next(i for i,p in enumerate(examples) if p[3:]==[-.47,-.085,.235] and p[:3]==[-.035,.085,.012])
        option=next(i for i,p in enumerate(examples) if p[:3]==[-.026,.087,.016] and p[3:]==[-.46,-.16,.25])
        for clear in (True,False):
            self.item["sorted"]=[dict(data,index=prior,sampled_overlap=0,sampled_near=0),
                                 dict(data,index=option,depth_estimate=dict(frame_id="f",approval=False,
                                     scope="nominal_unloaded_right",straight=dict(samples=37,clear=clear,hit=None if clear else [12,4])))]
            self.assertIsNone(self.preview(self.rows))
            self.assertEqual(self.state["empty_reference"]["order"][0],option if clear else prior)
            self.assertNotIn("bindings",self.state)
