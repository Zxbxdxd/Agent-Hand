from unittest import TestCase
from unittest.mock import patch
import sys

import numpy as np
from rsi3_harness import transit
from test_approach import prepare

with patch.dict(sys.modules,{"rsi_oven2.transit":transit}):
    from hand_consistency.free_palm import widen


class FreePalm(TestCase):
    def setup(self):
        h,original=prepare()
        hands=h.sense()["hands"]
        ref,meta=transit.project(original,hands,h.transit_palms,.02)
        return ref,original,hands,meta

    def test_widening_preserves_four_slots_and_timing(self):
        ref,old,hands,proof=self.setup()
        before=ref.markers.copy()
        new,info=widen(ref,old,hands,proof,.22,wait_s=.6)
        self.assertEqual(new.n,ref.n)
        np.testing.assert_array_equal(new.markers[:31],before[:31])
        np.testing.assert_array_equal(new.markers[:,:3],before[:,:3])
        np.testing.assert_array_equal(new.markers[:,4],before[:,4])
        np.testing.assert_array_equal(new.rotations,ref.rotations)
        np.testing.assert_array_equal(ref.markers,before)
        self.assertAlmostEqual(np.linalg.norm(new.markers[-1,3]-ref.markers[-1,3]),.22-proof["waypoint"][1])
        self.assertTrue(info["full_check_required"])
        self.assertFalse(info["motion_authorized"])

    def test_overlong_or_loaded(self):
        x=self.setup()
        with self.assertRaises(ValueError):widen(*x,.20,wait_s=1.8)
        with self.assertRaises(ValueError):widen(*x,.246,wait_s=.5)
        x[0].held=("left",)
        with self.assertRaises(ValueError):widen(*x,.20,wait_s=.5)

    def test_early_entry_is_unloaded_and_left_only(self):
        with patch.dict(sys.modules,{"rsi_oven2.transit":transit}):
            from hand_consistency.early_left import separate
        ref,old,hands,proof=self.setup()
        first=ref.markers.copy()
        waypoint=[.082,.149,.125,.11,1.28]
        new,info=separate(ref,old,hands,proof,waypoint,.209,.64)
        np.testing.assert_array_equal(new.markers[:,4],ref.markers[:,4])
        np.testing.assert_array_equal(new.markers[0],ref.markers[0])
        np.testing.assert_array_equal(new.rotations[:,4],ref.rotations[:,4])
        np.testing.assert_array_equal(ref.markers,first)
        self.assertGreater(np.max(abs(new.markers[:,3]-ref.markers[:,3])),.01)
        self.assertEqual(info["left_waypoint"],[.082,.209,.125,.11,1.28])
        self.assertEqual(info["separate_left"],waypoint)
        self.assertEqual(transit.triplet(old),transit.triplet(new))
        self.assertFalse(info["motion_authorized"])
        old.held=("right",)
        with self.assertRaises(ValueError):separate(ref,old,hands,proof,waypoint,.209,.64)

    def test_right_ingress_keeps_the_arrival(self):
        with patch.dict(sys.modules,{"rsi_oven2.transit":transit}):
            from hand_consistency.ingress import join,angle_pose
        _,r,hands,_=self.setup()
        r.n+=54
        for name in ("markers","rotations","yaw"):
            old=getattr(r,name)
            setattr(r,name,np.concatenate((old,np.repeat(old[-1:],54,axis=0))))
        ref,proof=transit.project(r,hands,[.152,.175,.106,.16,2.45],.02)
        proof["roll_right_rad"]=.10
        ref,proof=angle_pose(ref,r,proof,hands,.10)
        alt,note=join(ref,r,hands,proof,[.082,.149,.125,.11,1.92])
        self.assertTrue(note["arrival_unchanged"])
        self.assertFalse(note["motion_authorized"])
        np.testing.assert_array_equal(alt.markers[0],r.markers[0])
        np.testing.assert_array_equal(alt.rotations[:,:4],ref.rotations[:,:4])
        np.testing.assert_array_equal(alt.markers[:,:4],ref.markers[:,:4])
        np.testing.assert_array_equal(alt.rotations[-1],ref.rotations[-1])
        np.testing.assert_array_equal(alt.markers[-1],ref.markers[-1])
        self.assertGreater(np.max(abs(alt.markers[:,4]-ref.markers[:,4])),.015)
        with self.assertRaises(ValueError):
            join(ref,r,hands,proof,[.082,.149,.125,.11,1.92],delay_s=1.8,span_s=1.7)
