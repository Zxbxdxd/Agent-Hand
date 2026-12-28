from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace as NS

from scipy.spatial.transform import Rotation as R
from time import monotonic
import numpy as np
from hand_consistency import lead_curve as lc


class EmptyArc(TestCase):
    def test_only_unloaded_waypoints_and_one_final_settle(self):
        rng=np.random.default_rng(7721)
        for f in [.31,.50,.68]:
            for k in range(10):
                base=np.eye(4)
                base[:3,:3]=R.random(random_state=rng).as_matrix()
                a=rng.uniform(-.09,.09,3)
                w=rng.uniform(-.28,.28,3)
                hint=dict(first_delta=rng.uniform(-.04,.04,3),fraction=f,
                    original=dict(delta=a.tolist(),rotation_world=w.tolist()))
                one,two=lc.plan(base,hint)
                self.assertEqual(one["seconds"]+two["seconds"],1.46)
                self.assertNotIn("settle_s",one)
                self.assertTrue(one["right"]["use_measured"])
                self.assertEqual(set(two["right"]),{"express","delta_m","rotvec"})
                p=one["right"]
                q=two["right"]
                np.testing.assert_allclose(np.add(p["delta_m"],q["delta_m"]),base[:3,:3]@a,atol=1e-14)
                turn=R.from_rotvec(q["rotvec"])*R.from_rotvec(p["rotvec"])
                np.testing.assert_allclose(turn.as_matrix(),R.from_rotvec(w).as_matrix(),atol=1.e-13)

    def test_shoulder_radius_is_monotone(self):
        ws=NS(groups={("right","hand"):np.array([0])})
        H=np.eye(4)
        H[:3,3]=[.17,-.142,.17]
        shoulder=np.r_[0.,-.09,.3]
        goal=dict(delta=[-.037,.018,.075],rotation_world=[-.44,.01,.06],cost=10.)
        with patch.object(lc,"risk",return_value=(0,0)):
            options=lc.choices(ws,np.eye(4),H,np.ones((1,8,3)),shoulder,[goal],deadline=monotonic()+1.)
            self.assertTrue(len(options)>3)
            for row in options:
                self.assertIs(row["motion_authorized"],False)
                cur=H[:3,3]-shoulder
                for part in lc.plan(np.eye(4),row):
                    d=np.asarray(part["right"]["delta_m"])
                    self.assertLess((cur+d)@d,0.)
                    cur=cur+d
