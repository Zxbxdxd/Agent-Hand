"""Keep the diagnostic contact envelope distinct from a continuous proof."""
import unittest
import numpy as np
from hand_consistency.gap_types import classify
from hand_consistency.material_gap import topology,depths


class Diagnostic(unittest.TestCase):
    def test_positive_unobserved_intervals_are_never_merged(self):
        current={1:[(.21,.24),(.226,.25),(.27,.29)]}
        by=lambda a,b:list(classify(1,.20,a,b,current))
        self.assertEqual(by(.21,.25),[])
        self.assertEqual([s[0] for s in by(.19,.3)],["ahead","disjoint","farther"])
        self.assertAlmostEqual(by(.24,.27)[0][1],.02)
        self.assertEqual(next(classify(2,.20,.24,.27,current))[0],"no_anchor")

    def test_unsigned_mesh_does_not_imply_material(self):
        # Consistent ray order does not suffice to close a mesh.
        v=np.array([[0.,0.,.2],[1.,0.,.2],[0.,1.,.2],[0.,0.,.6]])
        f=np.array([[0,2,1],[0,1,3],[1,2,3],[0,3,2]])
        ray=np.array([[.1,.1,1.]])
        self.assertEqual(topology(v,f)["open_edges"],0)
        self.assertEqual(topology(v,f)["unbalanced"],0)
        self.assertGreater(topology(v,f[:-1])["open_edges"],0)
        self.assertEqual(depths(v,f,ray),depths(v,f[:-1],ray))
        self.assertEqual([d for _,d in depths(v,f,ray)[0]],[-1,1])
