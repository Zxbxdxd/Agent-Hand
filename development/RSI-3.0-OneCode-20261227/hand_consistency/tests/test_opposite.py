from types import SimpleNamespace as NS
from unittest import TestCase
import numpy as np
from hand_consistency.opposite import per_link


class Other(TestCase):
    def setUp(self):
        self.kernel=NS(overlap=lambda a,b,c,d:((b>=c)&(a<=d)).all(-1))
        origin=np.array(np.meshgrid(*[[-1.,1.]]*3)).reshape(8,3)*.005
        self.boxes=np.array([origin-[.017,0.,0.],origin+[.017,0.,0.]])

    def test_no_bridge_over_open_space(self):
        lo=np.array([[[0.,0.,0.],[.012,0,0.],[.0116,0,0.],[-.02,0.,0.]]])
        self.assertTrue(self.kernel.overlap(lo,lo,self.boxes.min((0,1)),self.boxes.max((0,1))).all())
        self.assertEqual(per_link(self.kernel,lo,lo,self.boxes).tolist(),[[False,True,True,True]])

    def test_retains_every_individual_hit(self):
        rng=np.random.default_rng(267)
        for _ in range(100):
            base=rng.uniform(-.035,.035,(16,17,3))
            end=base+rng.uniform(.0001,.009,base.shape)
            result=per_link(self.kernel,base,end,self.boxes)
            for box in self.boxes:
                mark=self.kernel.overlap(base,end,box.min(0),box.max(0))
                self.assertTrue(result[mark].all())

    def test_invalid_never_treated_as_empty(self):
        a=np.ones((1,1,3))
        for p in (self.boxes[:,:5],self.boxes[:0],self.boxes*np.nan):
            with self.assertRaises(ValueError):per_link(self.kernel,a,a,p)
