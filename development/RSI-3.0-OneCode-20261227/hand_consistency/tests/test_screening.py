import unittest
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial.transform import Rotation
from hand_consistency.optical_order import cost
from hand_consistency.yaw_family import rotated,variations
from hand_consistency.motion_space import merged


class RankingTests(unittest.TestCase):
    def test_optical_cost_cannot_admit_overextension(self):
        def metrics(n):
            return dict(flags=[],minimum_m=.003,wrist_turn_deg=40.,
                   lens=dict(self_shadow=0,other=0,behind=n,target_shadow=45,outside=0))
        good=metrics(10)
        self.assertLess(cost(metrics(0)),cost(good))
        self.assertGreater(cost(dict(metrics(0),minimum_m=-1.e-8)),cost(good))
        self.assertGreater(cost(dict(metrics(0),flags=["bent_wrist"])),cost(good))
        self.assertGreater(cost(dict(metrics(0),wrist_turn_deg=140)),cost(good))

    def test_rotation_roundtrip_keeps_height_and_radius(self):
        p=np.eye(4)
        p[:3,:3]=Rotation.from_rotvec([.2,-.1,.6]).as_matrix()
        p[:3,3]=[.164,-.063,.11]
        center=np.array([.091,-.21,-.084])
        origin=p.copy()
        for angle in np.linspace(-1.54,1.54,33):
            g=rotated(center,angle,p)
            self.assertAlmostEqual(np.linalg.norm(p[:3,3]-center),np.linalg.norm(g[:3,3]-center))
            self.assertAlmostEqual(g[2,3],p[2,3])
            np.testing.assert_allclose(rotated(center,-angle,g),p,atol=1e-13)
        np.testing.assert_array_equal(origin,p)

    def test_occupancy_does_not_bridge_gaps(self):
        self.assertEqual(merged([(1.,2.),(1.5,3.),(3.01,4.)]),[(1.,3.),(3.01,4.)])
        self.assertEqual(merged([]),[])
        for bad in ([(3.,.4)],[(np.inf,np.inf)]):
            with self.assertRaises(ValueError):merged(bad)
