import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from hand_consistency.wrist_difference import difference


class PoseAudit(unittest.TestCase):
    def test_per_knot_translation_and_rotation(self):
        a=np.repeat(np.eye(4)[None],5,axis=0)
        b=a.copy()
        b[3,0,3]=.000025
        b[1,:3,:3]=Rotation.from_rotvec([.0002,0.,0.]).as_matrix()
        sent=difference(a,b)
        self.assertAlmostEqual(sent['max_mm'],.025)
        self.assertAlmostEqual(sent['max_deg'],np.degrees(.0002))
        self.assertEqual(sent["max_index_mm"],3)
        self.assertEqual(sent["max_index_deg"],1)
        self.assertEqual(sent["final_mm"],0.)
        self.assertEqual(sent["final_deg"],0.)

    def test_bad_or_unequal_reference(self):
        a=np.repeat(np.eye(4)[None],5,axis=0)
        for b in (a[:-1],a*np.nan,a*2,a[:0]):
            with self.assertRaises(ValueError):difference(a,b)
