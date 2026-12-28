import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from hand_consistency.flexion import hinge


def left(u):
    t=np.linalg.norm(u)
    v=np.array([[0,-u[2],u[1]],[u[2],0,-u[0]],[-u[1],u[0],0.]])
    return np.eye(3)+(1-np.cos(t))*v/t**2+(t-np.sin(t))*(v@v)/t**3


class FlexionTests(unittest.TestCase):
    def test_derivative_at_both_edges(self):
        x=np.array([-.054,.023,.090,.32,-.24,.11])
        offset=np.array([-.025,.018,-.199])
        position=x[:3]+Rotation.from_rotvec(x[3:]).apply(offset)
        targets=position+[[.37,.18,0.],[.05,.04,0.],[.213,.014,.047]]
        def evaluate(z):
            return hinge(z[:3],Rotation.from_rotvec(z[3:]).as_matrix(),left(z[3:]),targets,.225,offset,.075,.004)
        residual,jac=evaluate(x)
        self.assertGreater(residual[0],0.)
        self.assertLess(residual[1],0.)
        self.assertEqual(residual[2],0.)
        eps=1e-7
        numeric=np.column_stack([(evaluate(x+eps*d)[0]-evaluate(x-eps*d)[0])/(2*eps) for d in np.eye(6)])
        np.testing.assert_allclose(jac[:,:6],numeric,atol=1.e-6,rtol=2.e-6)
        np.testing.assert_array_equal(jac[:,6:],0.)

    def test_degenerate_trial_not_divided_by_zero(self):
        residual,jac=hinge(np.zeros(3),np.eye(3),np.eye(3),np.zeros((1,3)),.22,np.zeros(3),.075,.004)
        self.assertTrue(np.isfinite(np.r_[residual,jac.ravel()]).all())
        self.assertLess(residual[0],0.)
