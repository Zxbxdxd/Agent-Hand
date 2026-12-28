"""Registration risk is only a forward geometric estimate."""
from unittest import TestCase
import numpy as np
from test_clear_space import View
from hand_consistency.reprojection_risk import order


class Lens(TestCase):
    def setUp(self):
        self.v=View()
        self.v.rgb=np.eye(4)

    def test_baseline_can_occlude_distinct_sensor_points(self):
        v=self.v
        # The imager is displaced by 1 cm from native. With f=100,
        # the two rays have disparities of four and two pixels.
        v.rgb[0,3]=.01
        uv=np.array([[48.,32.],[46.,32.],[43.,32.]])
        near,bound,conflict=order(v,uv,[.25,.5,.5])
        self.assertEqual(conflict,1)
        self.assertEqual(near.tolist(),[True,False,True])
        self.assertTrue(bound.all())
        old=near.copy()
        v.rgb[0,3]=0.
        keep,inside,n=order(v,uv,[.25,.5,.5])
        self.assertEqual(n,0)
        self.assertTrue(keep.all())
        np.testing.assert_array_equal(old,near)

    def test_edge_and_invalid_points(self):
        known,FOV,overlap=order(self.v,[[2,3],[80,0]],[.3,.4])
        self.assertEqual(known.tolist(),[True,False])
        self.assertEqual(FOV.tolist(),[True,False])
        self.assertEqual(overlap,0)
        for z in (-.1,0.,.02,float("nan"),float("inf")):
            with self.assertRaises(ValueError):order(self.v,[[1.,2.]],[z])
