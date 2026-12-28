"""Exercise the proposed near-leg reference without simulator, camera or controller."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import sys
import numpy as np
from rsi3_harness import transit

with patch.dict(sys.modules,{"hand_consistency.transit":transit}):
    from hand_consistency import near_transit as near


class Reference:
    def __init__(self, hands):
        self.n=105
        self.land=False
        self.held=()
        self.transfers=2
        self.mode="walk"
        self.yaw=np.linspace(.0,.04,self.n+1)
        self.markers=np.zeros((self.n+1,5,3))
        self.markers[:,0,0]=np.linspace(0,.14,self.n+1)
        self.rotations=np.broadcast_to(np.eye(3),(self.n+1,5,3,3)).copy()
        for i,key in enumerate(("left","right"),3):
            p=hands[key]["fk"]
            self.markers[:,i,:]=p[:3,3]+p[:3,2]*.0785
            self.rotations[:,i]=p[:3,:3]
    def __post_init__(self):
        assert self.n+1==len(self.markers)


def prepare():
    def robot(sign):
        p=np.eye(4)
        p[:3,:3]=np.array([[0,0,1],[-sign,0,0],[0,-sign,0]])
        p[:3,3]=[.16,sign*.15,.163]
        return dict(fk=p,command_rad=np.zeros(6),encoder_rad=np.zeros(6))
    hands=dict(left=robot(1),right=robot(-1))
    m=np.eye(4);m[:3,3]=[.64,-.075,.068]
    item=dict(source="sam3_wapr_rgbd",frame_id="reg",object_id="cup",observation_id="reg",pose_source="current",
              world_T_object=m)
    obs=dict(calibration="current",frame_id="reg",stale=False)
    worktop=dict(object_id="cup",frame_id="reg",observation_id="reg",cup_setback_m=.18,source="same_frame_top_and_front")
    state=dict(hands=hands,base_T=np.eye(4))
    host=NS(frame="reg",registrations={"cup":item},latest=obs,view={"id":"reg","findings":{"worktop":worktop}},
            transit_palms=(.14,.16,.116,.56,1.46),sense=lambda:state)
    return host,Reference(hands)


class TestApproach(unittest.TestCase):
    def setUp(self):
        modules=patch.dict(sys.modules, {"rsi_sim2real.metatron_walk":NS(DT=.02)})
        modules.start()
        self.addCleanup(modules.stop)

    def test_empty_hand_waypoints_only(self):
        h,r=prepare()
        old=transit.triplet(r)
        before=r.markers.copy()
        ref,meta=near.for_approach(h,r)
        self.assertEqual(old,transit.triplet(ref))
        np.testing.assert_array_equal(r.markers,before)
        np.testing.assert_array_equal(ref.markers[0],before[0])
        self.assertEqual(meta["changed_slots"],[3,4])
        self.assertFalse(meta["motion_authorized"])
        self.assertNotEqual(meta["hands_before"],meta["hands_after"])

    def test_rejects_stale_or_loaded(self):
        for problem in ("stale","closed","incorrect_frame","wrong_setback","hands_low"):
            h,r=prepare()
            if problem=="stale":h.latest["stale"]=True
            if problem=="closed":h.sense()["hands"]["right"]["command_rad"][0]=.16
            if problem=="incorrect_frame":h.registrations["cup"]["observation_id"]="stale"
            if problem=="wrong_setback":h.view["findings"]["worktop"]["cup_setback_m"]=0.
            if problem=="hands_low":h.sense()["hands"]["left"]["fk"][2,3]=0.
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                near.for_approach(h,r)
        h,r=prepare()
        r.held=("right",)
        ref,meta=near.for_approach(h,r)
        self.assertIs(ref,r)
        self.assertIsNone(meta)

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
with patch.dict(sys.modules,{"hand_consistency.transit":transit}):
    from hand_consistency import palm_routes


class TestRoutes(unittest.TestCase):
    def setUp(self):
        h,r=prepare()
        scratch=TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        h.out=Path(scratch.name)
        h.workspace=NS(frame=h.frame,check_stance=Mock(),ik=Mock(),sample=Mock())
        early=patch.object(palm_routes,"first_obstruction",return_value=None)
        self.early=early.start()
        self.addCleanup(early.stop)
        self.h,self.r=h,r
        self.hands=h.sense()["hands"]
        self.base,self.meta=transit.project(r,self.hands,h.transit_palms,.02)
        self.meta.update(frame_id=h.frame,observation_id=h.frame)
        self.options=[[.16,.15,.101,.3,1.54],[.123,.154,.104,.2,1.64]]
        self.q=np.zeros(28)

    def select(self):
        return palm_routes.select(self.h,self.q,self.r,self.base,self.meta,self.hands,self.options,1.75)

    def test_consumes_first_screened_reference(self):
        self.h.workspace.check_stance.side_effect=[
            ValueError("stance sweep left forearm vs depth"),dict(held_clearance="not_applicable")]
        ref,meta=self.select()
        self.assertEqual(meta["route_index"],1)
        self.assertEqual(meta["waypoint"],self.options[0])
        self.assertEqual(transit.triplet(ref),transit.triplet(self.r))
        self.assertTrue(all(i.args[1] is self.q for i in self.h.workspace.check_stance.call_args_list))
        self.assertFalse(meta["motion_authorized"])
        self.assertEqual(self.h.workspace.check_stance.call_count,2)

    def test_exhaustion_and_unknown_are_blocking(self):
        self.h.workspace.check_stance.side_effect=ValueError("stance sweep right hand vs depth")
        with self.assertRaisesRegex(ValueError,"no admissible"):
            self.select()
        self.assertEqual(self.h.workspace.check_stance.call_count,3)
        self.h.workspace.check_stance.reset_mock()
        self.h.workspace.check_stance.side_effect=ValueError("unbound")
        with self.assertRaisesRegex(ValueError,"unbound"):
            self.select()
        self.assertEqual(self.h.workspace.check_stance.call_count,1)

    def test_blocked_on_identity_or_stale(self):
        self.h.workspace.frame="another"
        with self.assertRaises(ValueError):self.select()
        self.h.workspace.frame="reg"
        self.h.latest["stale"]=True
        with self.assertRaises(ValueError):self.select()
        self.h.workspace.check_stance.assert_not_called()

    def test_rejection_filter_never_approves(self):
        self.early.side_effect=[dict(side="left",tick=24),None,None]
        self.h.workspace.check_stance.side_effect=[
            ValueError("stance sweep right elbow vs depth"),dict(held_clearance="not_applicable")]
        _,proof=self.select()
        self.assertEqual(proof["route_index"],2)
        self.assertEqual(self.h.workspace.check_stance.call_count,2)
        self.assertEqual(proof["route_checks"][0]["evidence"]["side"],"left")
