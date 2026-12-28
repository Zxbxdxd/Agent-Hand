from time import monotonic
from types import SimpleNamespace as NS
import unittest
import numpy as np
from scipy.spatial import ConvexHull
from hand_consistency import occupied_interval as kernel
from hand_consistency import geometry_projection as projection
from test_clear_space import View


class MeasuredInterval(unittest.TestCase):
    def setUp(self):
        self.view=View()
        self.view.depth[32,40]=.49
        self.view.own_z=self.view.depth.copy()
        self.slots=NS(groups={("right","hand"):[0]})
        self.cube=np.array(np.meshgrid(*[[-1.,1.]]*3)).reshape(3,-1).T*.006+[0.,0.,.5]
        self.proj=NS(intersect=projection.intersect,vertices=lambda w,s,j,b:("right_hand",b))
        self.view._opening=lambda old:[(ConvexHull(old[0]).equations,.0005)]
        self.axes=lambda x:(np.repeat(np.eye(3)[None],len(x),0),None)

    def assess(self,steps,margin=0.,invalid=False,budget=1.):
        q=np.stack([self.cube+v for v in steps])[:,None]
        measured=q[0]+(.001 if invalid else 0.)
        return kernel.certify(self.slots,self.view,"right",q,np.full((len(q)-1,1),margin),
           measured,projection=self.proj,axis=self.axes,deadline=monotonic()+budget)

    def test_measured_coverage_and_backside(self):
        self.view.depth[32,40]=self.view.own_z[32,40]=.495
        down=[[0,0,0],[0,0,-.005],[0,0,-.013]]
        proof=self.assess(down)
        self.assertTrue(proof["certified"])
        self.assertEqual(proof["checked"],2)
        self.assertFalse(self.assess(down,invalid=True)["certified"])
        self.assertFalse(self.assess(down,margin=.001)["certified"])
        self.assertFalse(self.assess(down,budget=-1.)["certified"])
        self.assertFalse(self.assess([[0,0,0],[0,0,.007],[0,0,-.02]])["certified"])
        self.view.own[32,40]=False
        self.assertEqual(self.assess(down)["reason"],"unassigned")
        self.view.own[32,40]=True
        self.view.own_z[32,40]+=.0000001
        self.assertEqual(self.assess(down)["reason"],"unassigned")
        self.view.depth[32,40]=0.
        self.assertEqual(self.assess(down)["reason"],"missing")

    def test_never_fill_a_gap_between_boxes(self):
        y=np.array([32]);x=np.array([40])
        box1=self.cube+[0.,0.,-.0065]
        box2=self.cube+[0.,0.,.0065]
        planes=[(ConvexHull(b).equations,0.) for b in (box1,box2)]
        for a,b,ok in ((.491,.498,True),(.501,.505,True),(.495,.503,False)):
            hits=y,x,np.array([a]),np.array([b])
            self.assertEqual(kernel.covered(self.view,hits,planes)[0],ok)

    def test_foreground_before_opening_and_occlusion(self):
        # Even when the old volume accounts for a static foreground,
        # travel through the unobserved gap before its near face is blocked.
        result=self.assess([[0,0,0],[0,0,-.02]])
        self.assertFalse(result["certified"])
        self.assertEqual(result["reason"],"outside_measured_opening")
        self.view.depth[32,44]=.3
        self.view.own[32,44]=False
        self.assertFalse(self.assess([[0,0,0],[.04,0.,0.]])["certified"])

    def test_no_borrowed_exposure_or_executing_hand(self):
        from unittest.mock import patch
        note=dict(certified=False,reason="foreground_depth",elapsed_ms=2.)
        self.slots.frame="f"
        source=NS(frame="f",latest=dict(stale=False))
        ctx=dict(free=True,rows=[dict(),dict()],host=source)
        self.slots.active_review=ctx
        args=[self.slots,self.view,"right",1,self.cube,None,self.cube,note,None,None,monotonic()+5]
        with patch.object(kernel,"certify",return_value=dict(certified=True,elapsed_ms=8.)) as verify:
            self.assertTrue(kernel.review(*args)["certified"])
            self.assertEqual(verify.call_count,1)
            for i,val in ((3,2),(2,"left"),(6,None),(10,0.)):
                bound=args.copy()
                bound[i]=val
                self.assertIs(kernel.review(*bound),note)
            source.frame="old"
            self.assertIs(kernel.review(*args),note)
            source.frame="f"
            ctx["free"]=False
            self.assertIs(kernel.review(*args),note)
            self.assertEqual(verify.call_count,1)
