"""Soft geometric filtering must leave the original observations intact."""
from unittest import TestCase
import numpy as np
from test_clear_space import View
from hand_consistency.surface_window import window


class Pair(TestCase):
    def test_excluded_samples_still_exist_as_depth_obstructions(self):
        v=View()
        v.depth[:]=.5
        v.depth[32,40]=.26
        v.own[:]=False
        v.own[33,40]=True
        raw=np.zeros_like(v.depth,dtype=bool)
        raw[31:34,39:42]=True
        start=(v.depth.copy(),v.own.copy(),raw.copy())
        pose=np.eye(4)
        pose[:3,3]=[.0,.0,.5]
        saved=pose.copy()
        selected,record=window(v,raw,pose,[[-.012]*3,[.012]*3])
        self.assertEqual(record["input_count"],8)
        self.assertEqual(record["eligible"],7)
        self.assertFalse(selected[32,40])
        self.assertFalse(record["motion_authorized"])
        self.assertFalse(record["pose_changed"])
        self.assertTrue(record["filter_only_for_soft_score"])
        np.testing.assert_array_equal(saved,pose)
        for field,before in zip((v.depth,v.own,raw),start):
            np.testing.assert_array_equal(field,before)

    def test_wrong_frame_shape(self):
        v=View()
        with self.assertRaises(ValueError):
            window(v,np.ones((55,30),bool),np.eye(4),[[-1]*3,[1]*3])
        with self.assertRaises(ValueError):
            window(v,np.ones_like(v.own),np.eye(4),[[-1]*3,[1]*3],reserve=.014)

    def test_invalid_or_missing_ranges_do_not_affect_the_fit(self):
        v=View()
        v.own[:]=False
        v.depth[30:34,41]=[np.nan,.0,np.inf,5.]
        mask=np.zeros_like(v.own)
        mask[30:34,41]=True
        score,meta=window(v,mask,np.eye(4),[[-1]*3,[1]*3])
        self.assertEqual(meta["input_count"],0)
        self.assertFalse(score.any())
