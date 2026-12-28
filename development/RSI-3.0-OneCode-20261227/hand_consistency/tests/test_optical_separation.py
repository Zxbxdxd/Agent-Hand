import unittest
import numpy as np

from hand_consistency.optical_separation import subtract,separate,restrictions,project


class Constraints(unittest.TestCase):
    def test_complement_retains_thin_gap(self):
        self.assertEqual(list(subtract(.1,1.,[(.3,.499),(.5,.81),(.2,.4)])),[(.1,.2),(.499,.5),(.81,1.)])
        self.assertEqual(list(subtract(.1,.3,[(.04,.7)])),[])
        self.assertEqual(list(subtract(.1,.3,[(.34,.7)])),[(.1,.3)])

    def test_axes_with_ray_and_measured_hull(self):
        signs=np.array(np.meshgrid(*[[-1.,1.]]*3)).reshape(3,-1).T
        cloud=signs*.025+[.01,.0,.6]
        dirs=np.array([[0.,0.,1.],[0.,0.,1.],[0.,0.,1.],[.2,0.,1.]])
        lo=np.array([.3,.35,.7,.44])
        hi=np.array([.44,.8,.9,.69])
        axes,g=separate(cloud,dirs,lo,hi)
        self.assertGreater(g[0],.1)
        self.assertLessEqual(g[1],0.)
        self.assertGreater(g[2],.07)
        self.assertGreater(g[3],0.)
        for j in (0,2,3):
            p=dirs[j,None]*np.array([lo[j],hi[j]])[:,None]
            test=(p@axes[j]).min()-(cloud@axes[j]).max()
            self.assertLessEqual(abs(g[j]-test),1.e-9)
        A,b=restrictions(cloud,cloud.mean(0),axes[[0,2]],g[[0,2]])
        choice=project(np.array([0,0,1.,0.,0.,0.]),[A],[b])
        self.assertTrue(np.all(A@choice<=b+1.e-7))
        self.assertLess(choice[2],.08)
