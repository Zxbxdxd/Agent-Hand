import unittest
from types import SimpleNamespace
import numpy as np

from hand_consistency.shells import unit_rays,raster,score


class RayTests(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[40.,0.,6.],[0.,40.,8.],[0.,0.,1.]])
        self.shape=17,13
        self.p=np.array([[-.1,-.1,1.],[0.,.1,1.],[.1,-.1,1.]])
        self.f=np.array([[0,1,2]],int)
        self.view=SimpleNamespace(k=self.K,depth=np.ones(self.shape),near=.2)

    def test_front_layer_and_pixel_centres(self):
        for specs in [[(3,self.p,self.f),(1,self.p*1.2,self.f)],
                      [(1,self.p*1.2,self.f),(3,self.p,self.f)]]:
            z,index,unit,_=raster(specs,self.K,self.shape,.2)
            self.assertAlmostEqual(z[8,6],1.)
            self.assertEqual(index[8,6],3)
            self.assertTrue(np.isinf(z[8,0]))
            self.assertTrue(np.all(index[4,2:11]==3))
            self.assertTrue(np.all(unit[8,6]==[0.,0.,-1.]))

    def test_exact_vs_per_ray_intersection(self):
        # Compare to independent three-variable ray/plane systems.
        rng=np.random.default_rng(631)
        rays=unit_rays(self.K,self.shape)
        for _ in range(8):
            p=self.p+rng.normal(0,.049,(3,3))
            z,index,_,_=raster([(0,p,self.f)],self.K,self.shape,.15)
            for i,j in np.ndindex(self.shape):
                x,y,t=np.linalg.solve(np.column_stack([p[1]-p[0],p[2]-p[0],-rays[i,j]]),-p[0])
                if min(x,y,1-x-y)>0.:
                    self.assertAlmostEqual(z[i,j],t,places=9)
                else:
                    self.assertLess(index[i,j],0)

    def test_cannot_explain_objects_missing_or_back_faces(self):
        protect=np.zeros(self.shape,bool)
        protect[8,7]=True
        self.view.depth[8,5]=0.
        self.view.depth[7,6]=.995
        pred=raster([(0,self.p,self.f)],self.K,self.shape,.2)
        mask,_=score(self.view,pred,protect)
        self.assertTrue(mask[8,6])
        for i,j in ((8,7),(8,5),(7,6)):
            self.assertFalse(mask[i,j])
        reverse=raster([(0,self.p,self.f[:,::-1])],self.K,self.shape,.2)
        self.assertFalse(score(self.view,reverse,protect)[0].any())

    def test_reject_bad_depth_or_work_limit(self):
        with self.assertRaises(ValueError):raster([(0,self.p,self.f)],self.K,self.shape,1.)
        with self.assertRaises(ValueError):raster([(0,self.p,self.f)],self.K,self.shape,.2,max_pairs=2)
