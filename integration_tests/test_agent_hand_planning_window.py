"""Offline geometry, lifetime and residual-authorization checks, no actions."""
import tempfile
from pathlib import Path
from types import SimpleNamespace as S
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rsi_agent_hand import plan_entry, support_window
from rsi_agent_hand.common import Rejection
from rsi_agent_hand.pair_solver import PairSolver, _inputs
from rsi_agent_hand.preview_batch import PlacementBatch


class EntryTests(TestCase):
    def test_explicit_mode(self):
        query = dict(side="left",precheck_start=True)
        runtime = {"simulation_space":"vision"}
        for changes in ({"side":None},{"intent":"pull"},{"auto_raise":True},
                        {"preserve_existing_grasp":True},{"precheck_start":1}):
            with self.assertRaises(Rejection):
                plan_entry.validate_request("prepare_grasp", dict(query,**changes), runtime)
        with self.assertRaises(Rejection):
            plan_entry.validate_request("grasp_object",query,runtime)
        with self.assertRaises(Rejection):
            plan_entry.validate_request("prepare_grasp",query,{"simulation_space":"full_truth"})
        with self.assertRaises(Rejection):
            plan_entry.validate_request("prepare_grasp",{"placement_scope":"first_ready"},runtime)

    def test_reach_lower_bound_advisory(self):
        m=S(ngeom=1,geom_bodyid=[2],body=lambda name:S(id=1,name="robot_1/h/base"),
            geom_contype=[1],geom_conaffinity=[1],geom_pos=[[0,0,.05]],geom_rbound=[.04],
            body_pos=[[0,0,0],[0,0,0],[0,.4,0]],body_jntadr=[-1,-1,-1],body_jntnum=[0,0,0],
            body_parentid=[0,0,1])
        s=S(model=m,runtime={"mounts":{"right":{"hand_prefix":"h/"}}})
        scene=S(shoulder_world_m=[0.,0.,0.],world=np.eye(4),surface=S(bounds=np.array([[-.1]*3,[.1]*3])))
        scene.world[0,3]=.7
        r=plan_entry.reach_advice(s,"right",scene)
        self.assertAlmostEqual(r["shoulder_displacement_lower_m"],.11)
        self.assertIsNone(r["reachable"])
        scene.world[0,3]=.3
        self.assertEqual(plan_entry.reach_advice(s,"right",scene)["status"],"not_excluded")

    def test_missing_support_or_foot_never_moves(self):
        scene=S(binding={"observation_id":"o","identity":{"frame_id":"f"}},surface=S(regions={}))
        for count,reason in ((1,"both_feet_required"),(2,"observed_support_unavailable")):
            generate=Mock()
            q={"object_id":"cup","side":"right","observation_id":"o"}
            with (patch.object(plan_entry,"normalized"),patch.object(plan_entry,"reach_advice"),
                  patch("rsi_metatron.agent_idle.balance_measurement", return_value={"loaded_foot_count":count})):
                r,_=plan_entry.prepare(S(),q,q,lambda s,q,o: scene,generate)
                self.assertFalse(r["ready"])
                self.assertFalse(r["physics_advanced"])
                self.assertEqual(r["reason"],reason)
                self.assertIsNone(r["next_skill"])
                generate.assert_not_called()

    def test_single_view_lifetime(self):
        with tempfile.TemporaryDirectory() as tmp:
            v={"source":"sam3_wapr_rgbd","artifact_directory":tmp,"frame_id":"a"}
            s=S(data=S(time=1.),visual_objects={"cup":v})
            loader=Mock(side_effect=lambda view:S(top=np.ones((3,3))))
            for change in ("time","frame","depth"):
                with support_window.scope(s,{"object_id":"cup"}) as memo:
                    first=support_window.table(v,loader)
                    self.assertIs(support_window.table(v,loader),first)
                    self.assertIs(support_window.tree(first),support_window.tree(first))
                    self.assertEqual(memo["hits"],1)
                    self.assertFalse(first.top.flags.writeable)
                    if change=="time":s.data.time+=.02
                    if change=="frame":v["frame_id"]="b"
                    if change=="depth":(Path(tmp)/"depth.npy").write_bytes(b"new")
                    with self.assertRaises(RuntimeError):
                        support_window.table(v,loader)
                self.assertFalse(support_window.bound(v))
            self.assertEqual(loader.call_count,3)
            with self.assertRaises(ArithmeticError),support_window.scope(s,{"object_id":"cup"}):
                raise ArithmeticError
            self.assertFalse(support_window.bound(v))

    def test_strips_retain_edges_and_unknowns(self):
        depth=np.ones((132,32))
        depth[63,3]=0.
        depth[64,7]=np.nan
        valid=np.isfinite(depth)&(depth>0)
        rays=np.diag([.01,.01,1.])
        rows,cols=np.where(valid[:-1,:-1]&valid[:-1,1:]&valid[1:,:-1])
        points=np.column_stack([cols*.01,rows*.01,np.ones_like(cols)])
        found,_=support_window.horizontal_pixels(depth,valid,rays,np.eye(4),np.array([[-1]*3,[2]*3]))
        np.testing.assert_array_equal(found,points)


class PlacementTests(TestCase):
    def test_no_cross_call_and_no_pose_rounding(self):
        t=np.eye(4)
        options=[t.tolist(),t.tolist(),t.tolist()]
        options[-1][0][3]=1e-11
        fn=Mock(return_value={"nested":[]})
        for times in (2,4):
            batch=PlacementBatch({"world_T_objects":options,"placement_scope":"all"})
            rows=[batch.evaluate(i,fn) for i in range(3)]
            rows[0]["nested"].append("changed")
            self.assertEqual(rows[1]["nested"],[])
            self.assertEqual(fn.call_count,times)
            self.assertEqual(batch.receipt({"assessments":rows})["preview_coverage"]["reused_indices"],[1])
        baseline=PlacementBatch({"world_T_objects":options})
        for i in range(3):
            baseline.evaluate(i,fn)
        self.assertEqual(fn.call_count,7)

    def test_suffix_validation(self):
        t=np.eye(4).tolist()
        bad=np.eye(4);bad[2,2]=-1
        with self.assertRaises(Rejection):
            PlacementBatch({"world_T_objects":[t,bad.tolist()],"placement_scope":"first_ready"})
        b=PlacementBatch({"world_T_objects":[t,t,t],"placement_scope":"first_ready"})
        self.assertFalse(b.stop({"kinematic":True}))
        self.assertTrue(b.stop({"place_arguments":{"action":"place"}}))
        self.assertEqual(b.receipt({"assessments":[{}]})["preview_coverage"]["deferred_indices"],[1,2])


class PairTests(TestCase):
    def jobs(self):
        jobs={}
        for side in ("left","right"):
            ident=dict(object_id=side,instance_id="x",mesh_sha256="f"*64,frame_id="frame")
            b=dict(identity=ident,side=side,observation_id=side,world_T_object=np.eye(4).tolist(),
                   source="sam3_wapr_rgbd",support_observations={},supports={})
            scene=S(binding=b,frame_time_s=2.,surface=S(sha="f"*64,regions={}))
            jobs[side]=(scene,dict(side=side,object_id=side,observation_id=side))
        return jobs

    def test_mixed_inputs(self):
        for field in ("frame_id","object_id","mesh_sha256"):
            jobs=self.jobs()
            jobs["left"][0].binding["identity"][field]="right" if field!="mesh_sha256" else "e"*64
            with self.assertRaises(Rejection):
                _inputs(jobs,("frame",2.))
        jobs=self.jobs()
        jobs["right"][0].frame_time_s+=.02
        with self.assertRaises(Rejection):
            _inputs(jobs,("frame",2.))

    def test_partial_pair_never_becomes_active(self):
        archive=S(allowed={"old"},approvals={"old":"prior"})
        p=S(archive=archive)
        good=dict(completed=True,rank=["id"],candidates=[{"id":"id"}])
        with PairSolver(p,".") as pair:
            with patch("rsi_agent_hand.pair_solver._compute",side_effect=[good,{"completed":False}]):
                reply=pair.generate(self.jobs(),lambda:("frame",2.))
                self.assertFalse(reply["completed"])
            with patch("rsi_agent_hand.pair_solver._compute",return_value=good),self.assertRaises(Rejection):
                pair.generate(self.jobs(),Mock(side_effect=[("frame",2.),("new",2.)]))
        self.assertEqual(archive.allowed,{"old"})
        self.assertEqual(archive.approvals,{"old":"prior"})



class RegripScreenTests(TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from rsi_agent_hand.hand import Hand
        root=Path(__file__).resolve().parents[1]
        recording=root/"exports/AgentHand-P3-v1/challenge"
        selection=json.loads((recording/"selection.json").read_bytes())
        rec=recording/"provider-archive"/(selection["right"]["id"]+".json")
        cls.candidate=json.loads(rec.read_bytes())["candidate"]
        cls.hand=Hand(root/"data/validation/agent-hand-20261215/hands","right")

    def test_projection_is_constant_for_coupled_meshes(self):
        h=self.hand
        for digit in ("index","middle"):
            i=h.index["right_"+digit+"_touch_link"]
            body=h.model.geom_bodyid[i]
            j=h.model.joint("right_"+digit+"_proximal_joint").id
            values=[]
            for part in (0.,.23,.75,1.):
                q=h.profile.lower + (h.profile.upper-h.profile.lower)*part
                d=h.fk(q)
                xyz=h.meshes[i] @ d.xmat[body].reshape(3,3).T + d.xpos[body]
                values.append(xyz @ d.xaxis[j])
            for later in values[1:]:
                np.testing.assert_allclose(later,values[0],atol=1.e-12,rtol=0.)

    def test_exclusion_is_not_permission(self):
        from scripts.agenthand_pipeline.regrip import fixed_anchor_screen
        args=dict(digits=["thumb","index","middle"])
        h=self.hand
        saved=h.data.qpos.copy()
        short=fixed_anchor_screen(h,self.candidate,return_deg=1.,**args)
        full=fixed_anchor_screen(h,self.candidate,return_deg=98.,**args)
        self.assertFalse(short["motion_authorized"] or full["motion_authorized"])
        self.assertEqual(full["anchors"]["thumb"]["status"],"unknown_axis_geometry")
        for d in ("index","middle"):
            self.assertEqual(short["anchors"][d]["status"],"not_excluded")
            self.assertGreater(full["anchors"][d]["end_excess_lower_mm"],7.)
        np.testing.assert_array_equal(h.data.qpos,saved)
        with self.assertRaises(Rejection):
            fixed_anchor_screen(h,self.candidate,return_deg=-15.,**args)

