import unittest
import numpy as np
from types import SimpleNamespace as NS

from hand_consistency.optical_fit import planes,measured,penalty


class TestOpticalPenalty(unittest.TestCase):
    def setUp(self):
        y,x=np.mgrid[-4:5,-5:6].reshape(2,-1)
        self.raw=np.column_stack([x*.004,y*.004,np.full(len(x),.5)])
        self.eye=np.zeros(3)

    def test_back_shadow_uses_only_penalty(self):
        before=self.raw.copy()
        A,b=planes(self.raw,self.eye)
        d,_=penalty(np.array([[0.,0.,.48],[0.,0.,.5],[0.,0.,.54],[.12,0.,.53]]),A,b)
        self.assertGreater(d[0],.019)
        self.assertAlmostEqual(d[1],0.)
        self.assertLess(d[2],0.)
        self.assertGreater(d[3],0.)
        np.testing.assert_array_equal(self.raw,before)

    def test_analytic_support_gradient(self):
        rng=np.random.default_rng(1003)
        A,b=planes(self.raw,self.eye)
        p=rng.normal(0,.032,(19,3))+[0.,0.,.53]
        _,normals=penalty(p,A,b)
        for vec in np.eye(3):
            finite=(penalty(p+1.e-8*vec,A,b)[0]-penalty(p-1.e-8*vec,A,b)[0])/2.e-8
            np.testing.assert_allclose(finite,normals@vec,rtol=1.e-6,atol=1.e-7)

    def test_excludes_self_and_missing(self):
        view=NS(depth=np.full((10,10),.45),own=np.zeros((10,10),bool),near=.05,
                error=None,sensor=np.eye(4),k=np.diag([80.,80.,1.]))
        mask=np.ones((10,10),bool)
        mask[0]=False
        view.own[1]=True
        view.depth[2]=0
        before=view.depth.copy()
        _,_,proof=measured(view,mask,np.eye(4))
        self.assertEqual(proof["points"],70)
        self.assertFalse(proof["grants_visibility"])
        self.assertFalse(proof["pose_changed"])
        np.testing.assert_array_equal(before,view.depth)
        with self.assertRaises(ValueError): measured(view,~mask,np.eye(4))
