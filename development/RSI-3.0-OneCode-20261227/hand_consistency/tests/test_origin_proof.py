from types import SimpleNamespace as NS
from unittest import TestCase
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import numpy as np

from hand_consistency.origin_proof import first,line_ball
from hand_consistency.geometry_projection import intersect
from test_clear_space import View


class ObstructionOnly(TestCase):
    def setUp(self):
        self.v=View()
        self.v.own[:]=False
        self.v.own_z=np.zeros_like(self.v.depth)
        self.ws=NS(frame="s",visibility=self.v,groups={("right","hand"):[0]})
        signs=np.array([[i,j,k]for i in (-1.,1.) for j in (-1.,1.)for k in (-1.,1.)])
        self.cloud=signs*np.array([.018,.026,.017])+[0.,0.,.45]
        self.projector=NS(vertices=lambda w,s,i,b:("palm",b))

    def check(self,budget=.105):
        return first(self.v,self.ws,"right",self.cloud[None],self.projector,budget=budget)

    def test_detected_return_never_grants_motion(self):
        self.v.depth[32,40]=.402
        result=self.check()
        self.assertTrue(result["negative_only"])
        self.assertFalse(result["grasp_permission"])
        self.assertIsNone(result["physical_collision"])
        self.assertEqual(result["pixel"],[40,32])
        self.assertAlmostEqual(result["interior_m"],.017,places=6)

    def test_no_guess_from_missing_or_robot(self):
        self.assertIsNone(self.check())
        self.v.depth[32,40]=0.
        self.assertIsNone(self.check())
        self.v.depth[32,40]=self.v.own_z[32,40]=.340
        self.v.own[32,40]=True
        self.assertIsNone(self.check())
        self.v.own[:]=False
        self.assertIsNone(self.check(budget=0.))
        self.ws.frame=None
        self.assertIsNone(self.check())

    def test_random_witness_is_inside_the_current_hull(self):
        rng=np.random.default_rng(4284)
        seen=0
        for trial in range(96):
            rotated=(self.cloud-[0.,0.,.45])@Rotation.random(random_state=rng).as_matrix().T
            self.cloud=rotated+[0.,0.,.45]
            self.v.depth[:]=.69
            v=int(rng.integers(26,39))
            u=int(rng.integers(34,47))
            self.v.depth[v,u]=rng.uniform(.36,.49)
            hit=self.check()
            if hit is None:continue
            seen+=1
            self.assertEqual(hit["pixel"],[u,v])
            ray=np.linalg.inv(self.v.k)@[u,v,1.]
            p=ray*hit["point_z_m"]
            planes=ConvexHull(self.cloud).equations
            self.assertLessEqual(np.max(planes[:,:3]@p+planes[:,3]),-hit["interior_m"])
            self.assertGreater(hit["point_z_m"],self.v.depth[v,u])
            y,x,_,_=intersect(self.v,self.cloud)
            self.assertIn((v,u),set(zip(y,x)))
        self.assertGreater(seen,20)
