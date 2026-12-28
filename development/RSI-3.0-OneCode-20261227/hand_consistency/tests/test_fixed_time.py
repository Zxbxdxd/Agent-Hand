from types import SimpleNamespace as NS
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from hand_consistency.gradient_proof import bracket
from hand_consistency import profile_lock as law


class CertifiedContact(unittest.TestCase):
    def setUp(self):
        self.cube=np.array([[x,y,z]for x in (-.035,.035) for y in (-.02,.02)for z in(-.025,.025)])
    def test_rotated_gradient_pairs(self):
        rng=np.random.default_rng(648)
        for k in range(96):
            R=Rotation.random(random_state=rng).as_matrix()
            a=rng.normal(size=3)
            gap=rng.uniform(.00001,.00599)
            d=np.r_[.07+gap,rng.uniform(-.01,.01),rng.uniform(-.02,.02)]
            first=self.cube@R.T+a
            second=(self.cube+d)@R.T+a
            result=bracket(first,second)
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result["upper"],gap,places=7)
            self.assertLessEqual(result["lower"],gap+1.e-11)
            self.assertAlmostEqual(np.linalg.norm(result["ends"][:3]-result["ends"][3:]),gap,places=7)
            self.assertGreater(R[:,0]@result["normal"],1.-1.e-6)
            self.assertAlmostEqual(float((first@result["normal"]).max()+gap),
                                   float((second@result["normal"]).min()),places=7)

    def test_touches_not_forgiven(self):
        for d in (.0,.01,.069,.07,.077):
            self.assertIsNone(bracket(self.cube,self.cube+[d,0.,0.]))
        self.assertIsNone(bracket(None,self.cube))
        self.assertIsNone(bracket(self.cube,self.cube*np.nan))


class Protocol(unittest.TestCase):
    def setUp(self):
        self.seed=np.r_[0.,0.,0.,1.,0.,0.,0.,np.zeros(29)]
        self.driver=NS(k=NS(rq=0),indices=np.arange(7,36))
    def sample(self,n,settle=3,goal=.02):
        params=np.r_[np.linspace(0.,1.,n+1),np.ones(settle)]
        return [(params,{"left":0.},{"left":goal},{},{},[{}]*len(params),np.zeros((len(params),3)),
               dict(_solver_trace={"zero":1},settle_s=settle*.02,duration=(n+settle)*.02,sample_count=n+settle))]
    def phase(self,before,n=14,**kw):
        cmd=dict(call=21 if before else 22,operation="preview"if before else "recheck",request_sha256="same")
        verdict=dict(feasible=True,issues=[])
        law.open_plan(self.driver,cmd,self.seed)
        law.check_plan(self.driver,cmd,verdict,self.sample(n,**kw))
        return cmd,verdict

    def test_no_drift_between_preflight_and_recheck(self):
        first,_=self.phase(True)
        current,done=self.phase(False)
        self.assertTrue(current["sampling"]["matched"])
        self.assertTrue(done["feasible"])
        self.assertEqual(current["sampling"]["identity"],first["sampling"]["identity"])
        with self.assertRaises(ValueError):self.phase(False)

    def test_more_ticks_or_different_fingers_requires_another_preview(self):
        for kwargs in (dict(n=15),dict(goal=.018),dict(settle=5)):
            self.phase(True)
            _,v=self.phase(False,**kwargs)
            self.assertFalse(v["feasible"])
            self.assertEqual(v["issues"],["sampling_profile_changed"])

    def test_required_rates_and_nominal_count_both_binding(self):
        self.phase(True)
        law.open_plan(self.driver,dict(operation="recheck",call=22,request_sha256="same"),self.seed)
        def compute(ik,knots,samples,minimum,indices):
            return (None,None,np.arange(max(11,minimum)+1))
        for requested in (9,12,17):
            a=law.parameterize(self.driver,0,compute,None,None,None,requested,None)
            self.assertEqual(len(a[2])-1,max(requested,14))
