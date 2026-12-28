import numpy as np
from types import SimpleNamespace as NS
from unittest import TestCase
from time import monotonic

from hand_consistency.target_overlap import window,score
from test_clear_space import View


class Projection(TestCase):
    def test_count_preserved(self):
        v=View()
        mask=np.zeros_like(v.depth,dtype=bool)
        mask[2:10,3:46]=True
        mask[-2:,-2:]=True
        count=window(v,mask,3)
        self.assertEqual(int(count.sum()),int(mask.sum()))
        with self.assertRaises(ValueError):window(v,mask.astype(float),3)

    def test_not_an_observation(self):
        v=View()
        H=np.eye(4)
        H[2,3]=.5
        raw=np.array([[[i,j,k+.5]for i in (-.006,.006)for j in (-.008,.008)for k in (-.008,.008)]])
        mask=np.zeros_like(v.own)
        mask[31:33,39:41]=True
        saved=mask.copy()
        ws=NS(visibility=v,groups={("right","hand"):np.array([0])})
        choices=[dict(delta=[offset,0.,0.],rotation_world=[0.,0.,0.],cost=1.)for offset in (0.,.06)]
        value=score(ws,np.eye(4),H,raw,mask,choices,monotonic()+1.)
        self.assertEqual(value[0]["target_risk"]["worst_nearby"],0)
        self.assertEqual(value[1]["target_risk"]["center"],4)
        self.assertIs(value[0]["target_risk"]["approval"],False)
        np.testing.assert_array_equal(mask,saved)
        self.assertTrue(all("target_risk" not in x for x in choices))
