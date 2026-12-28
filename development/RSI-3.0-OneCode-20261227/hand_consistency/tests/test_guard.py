from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np

from hand_consistency.distance import interval,guarded,ROUNDING,REPORT
from hand_consistency import precheck


def cube():
    return np.array([[i,j,k] for i in (-.05,.05) for j in (-.05,.05) for k in (-.05,.05)])


class Raw:
    def __init__(self, model,data):
        self.ik=NS(m=model,scratch=data)
    def gaps(self,q):
        return {(0,1): q}


def fake(gap):
    a=cube()
    m=NS(mesh_vert=np.vstack([a,a]),geom_dataid=[0,1],geom_type=[7,7],
         mesh_vertadr=[0,8],mesh_vertnum=[8,8],geom_margin=[0.,0.],geom_gap=[0.,0.],
         geom_bodyid=[0,1],body=lambda i:NS(name="robot_1/"+str(i)))
    data=NS(geom_xpos=np.array([[0.,0.,0.],[.1+gap,0.,0.]]),
            geom_xmat=np.array([np.eye(3).ravel()]*2))
    return guarded(Raw)(m,data)


class Check(unittest.TestCase):
    def test_overlap_touch_and_policy_boundary(self):
        for d in (-.06,-.01,0.,.0001,.000499999,.000500001,.000509):
            h=fake(d)
            self.assertEqual(h.gaps(0.),{(0,1):0.})
            self.assertFalse(h.witnesses[0]["proven_outside"])

    def test_positive_lower_preserves_original_band(self):
        for d in (.00052,.001,.00499,.005,.005005):
            h=fake(d)
            r=h.gaps(0.)[0,1]
            self.assertGreater(r,.0005)
            self.assertLessEqual(r,d)
            self.assertAlmostEqual(r,d-ROUNDING)
        for d in (.00502,.012):
            self.assertFalse(fake(d).gaps(0.))
        for raw in (-.00002,.00004,.0009):
            self.assertEqual(fake(.01).gaps(raw)[0,1], raw)

    def test_unsupported_shapes_and_margin(self):
        h=fake(.004)
        h.ik.m.geom_margin[0]=.0038
        self.assertEqual(h.gaps(0.)[0,1],0.)
        h.ik.m.geom_type[0]=2
        self.assertEqual(h.gaps(0.)[0,1],0.)
        h=fake(.01)
        h.ik.scratch.geom_xmat[0,2]=1.
        self.assertEqual(h.gaps(0.)[0,1],0.)

    def test_rotated_hulls_independent_exact_box_distance(self):
        from scipy.spatial.transform import Rotation
        rng=np.random.default_rng(13)
        for i in range(150):
            rotation=Rotation.random(random_state=rng).as_matrix()
            center=rng.uniform(-5,5,size=3)
            diff=rng.uniform(-.114,.114,3)
            known=float(np.linalg.norm(np.maximum(abs(diff)-.1,0)))
            a=cube()@rotation.T+center
            b=(cube()+diff)@rotation.T+center
            res=interval(a,b)
            if res:
                self.assertLessEqual(res["bound_m"],known+1.e-12)
                self.assertGreaterEqual(res["upper_m"],known-1.e-12)
            if known>.0006:
                self.assertIsNotNone(res)
                self.assertAlmostEqual(res["bound_m"],known,places=6)

    def test_no_duplicate_consumption(self):
        with TemporaryDirectory() as out:
            p=NS(commands=[],frame="f",actions=7,out=Path(out))
            drv=NS(p=p,goal={},mount={},hulls=[])
            snap=dict(hands={},time_s=1.,q_rad=[0]*29,base_T=np.eye(4))
            req=[dict(seconds=.5,right=dict(use_measured=True))]
            check=precheck.begin(drv,req,[],True,snap)
            precheck.report(drv,check,dict(feasible=True,issues=[]),[])
            p.commands.append(1)
            pending=precheck.begin(drv,req,[],False,snap)
            precheck.report(drv,pending,dict(feasible=False,issues=["body_clearance"]),[])
            with self.assertRaisesRegex(ValueError,"stale_or_mismatched"):
                precheck.begin(drv,req,[],False,snap)
            self.assertIsNone(drv._checked_plan)
            data=[json.loads(x) for x in (p.out/"preflights.jsonl").read_text().splitlines()]
            self.assertEqual(len(data),3)
            self.assertFalse(any(x["motion_authorized"] for x in data))

    def test_changed_stamp_timing_or_binding(self):
        for change in ("actions","frame","seconds","bindings"):
            with TemporaryDirectory() as out:
                p=NS(commands=[],frame="f",actions=7,out=Path(out))
                drv=NS(p=p,goal={},mount={},hulls=[])
                snap=dict(hands={},time_s=1.,q_rad=[0]*29,base_T=np.eye(4))
                req=[dict(seconds=.5,right=dict(use_measured=True))]
                bindings=[{}]
                precheck.report(drv,precheck.begin(drv,req,bindings,True,snap),dict(feasible=True,issues=[]),[])
                p.commands.append(1)
                if change=="actions":p.actions+=1
                if change=="frame":p.frame="new"
                if change=="seconds":req[0]["seconds"]+=.03
                if change=="bindings":bindings[0]["right"]="other"
                with self.assertRaises(ValueError):
                    precheck.begin(drv,req,bindings,False,snap)
