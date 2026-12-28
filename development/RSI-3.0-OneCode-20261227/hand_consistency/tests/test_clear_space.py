import unittest
from time import monotonic
from types import SimpleNamespace as NS
import numpy as np
from hand_consistency.clear_space import decline_on_error, strip_visible
from hand_consistency import geometry_projection as geo


class View:
    def __init__(self):
        self.depth=np.full((64,80),.7)
        self.own=np.ones_like(self.depth,bool)
        self.K=self.k=np.array([[100.,0,40.],[0,100.,32.],[0,0,1.]])
        self.rgb=self.sensor=np.eye(4)
        self.near=.05
        self.error=None
        self.shape=self.depth.shape
    @staticmethod
    def _interval(rays,planes,pad):
        q=rays@planes[:,:3].T
        with np.errstate(divide="ignore",invalid="ignore"):
            x=(pad-planes[:,3])/q
        lo=np.where(q<0,x,-np.inf).max(1)
        hi=np.where(q>0,x,np.inf).min(1)
        hi[((q==0)&(pad<planes[:,3])).any(1)]=-np.inf
        return lo,hi


class TestEmpty(unittest.TestCase):
    def setUp(self):
        self.v=View()
        signs=np.array(np.meshgrid(*[[-1.,1.]]*3)).reshape(3,-1).T
        self.cube=signs*.007+[0.,0.,.5]

    def test_no_missing_foreground_or_self_exemption(self):
        for z in (0.,.35,.499,.506995,.507004):
            self.v.depth[32,40]=z
            self.assertFalse(strip_visible(self.v,self.cube,.00001,geo.intersect)[0])
        self.v.depth[32,40]=.509
        self.assertTrue(strip_visible(self.v,self.cube,.00001,geo.intersect)[0])
        self.assertFalse(strip_visible(self.v,self.cube,.003,geo.intersect)[0])

    def test_empty_rectangle_corner_and_outside(self):
        self.v.depth[20,30]=.3
        self.assertTrue(strip_visible(self.v,self.cube,0.,geo.intersect)[0])
        self.assertFalse(strip_visible(self.v,self.cube+np.array([.8,0.,0.]),0.,geo.intersect)[0])
        self.v.sensor=np.eye(4);self.v.sensor[0,3]=.4
        self.assertFalse(strip_visible(self.v,self.cube,0.,geo.intersect)[0])

    def test_moving_hull_blocks_between_knots(self):
        self.v.depth[32,40]=.25
        start=self.cube+[-.04,0.,0.]
        end=self.cube+[.04,0.,0.]
        for q in (start,end):
            self.assertTrue(strip_visible(self.v,q,.00001,geo.intersect)[0])
        self.assertFalse(strip_visible(self.v,np.vstack((start,end)),.00001,geo.intersect)[0])

    def test_all_intervals_required(self):
        ws=NS(groups={("right","hand"):[0,1]})
        points=np.broadcast_to(self.cube,(7,2,8,3)).copy()
        projection=NS(vertices=lambda ws,side,j,box:("example",box),intersect=geo.intersect)
        args=ws,self.v,"right",points,np.zeros((6,2))
        def compute(time=1.):
            return decline_on_error(*args,deadline=monotonic()+time,projection=projection,
                     axis=lambda a:(np.broadcast_to(np.eye(3),(len(a),3,3)),None))
        self.assertTrue(compute()["certified"])
        self.assertEqual(compute()["checked"],12)
        self.assertFalse(compute(-1.)["certified"])
        points[4,1]+=[.04,0.,0.]
        self.v.depth[32,48]=.3
        self.assertFalse(compute()["certified"])
        self.v.depth[32,48]=np.nan
        self.assertFalse(compute()["certified"])

    def test_block_bound_does_not_clear_bad_native_rays(self):
        from hand_consistency.block_bounds import certify
        from scipy.spatial.transform import Rotation
        rng=np.random.default_rng(208517)
        ws=NS(groups={("right","hand"):[0]})
        projection=NS(vertices=lambda ws,side,j,box:("example",box),intersect=geo.intersect)
        positive=0
        for trial in range(44):
            self.v.depth[:]=.8
            count=7+trial%10
            u=np.linspace(0.,1.,count)
            rotations=Rotation.from_rotvec(u[:,None]*rng.uniform(-.7,.7,(1,3))).as_matrix()
            origin=np.array([0.,0.,.5])
            motion=origin+u[:,None]*rng.uniform(-.057,.057,(1,3))
            points=(self.cube-origin)@rotations.swapaxes(1,2)+motion[:,None]
            pad=rng.uniform(.000001,.0002,(count-1,1))
            k=trial%count
            if trial%4:
                centroid=motion[k]@self.v.k.T
                uv=np.rint(centroid[:2]/centroid[2]).astype(int)
                self.v.depth[uv[1],uv[0]]=0. if trial%2 else .42
            axis=lambda q:(rotations,None)
            args=ws,self.v,"right",points[:,None],pad
            cert=certify(*args,axis=axis,projection=projection,deadline=monotonic()+2.)
            slow=decline_on_error(*args,axis=axis,projection=projection,deadline=monotonic()+2.)
            self.assertEqual(cert["certified"],slow["certified"])
            if cert["certified"]:
                self.assertEqual(cert["checked"],count-1)
                positive+=1
            if trial%4:self.assertFalse(cert["certified"])
        self.assertEqual(positive,11)
