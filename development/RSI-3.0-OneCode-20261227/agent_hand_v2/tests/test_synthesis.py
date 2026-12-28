"""Numerical checks for the new wrist-range residual. No contact or physical pass inference."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..synthesis import arm_terms
from ..references import wrist_references
from .fixtures import T


class Geometry(unittest.TestCase):
    def test_full_jacobian_translation_rotation_and_finger_separation(self):
        from rsi_agent_hand.fit import left_jac
        center = np.array([.8, .25, -.1])
        fixed = Rotation.from_rotvec([.17,-.1,.27]).as_matrix()
        focus = np.array([.05, .009, .13])
        mount = np.array([-.003, .004, -.041])
        origins = np.array([[0.,.1,-.05],[0.,.1,.02],[1.,0.,0.]])
        for rotvec in ([.25,.28,-.29], [0.,0.,0.]):
            x = np.r_[.01,-.02,.015,rotvec,np.zeros(6)]
            def value(v):
                r = Rotation.from_rotvec(v[3:6]).as_matrix() @ fixed
                return arm_terms(center+v[:3],r,left_jac(v[3:6]),focus,mount,origins,.41,.002,.003)
            residual, j = value(x)
            self.assertEqual(j.shape, (3,12))
            self.assertTrue(np.all(j[:,6:]==0))
            self.assertTrue(np.any(residual>0))
            delta = np.eye(12)*1e-6
            finite_diff = np.stack([(value(x+d)[0]-value(x-d)[0])/2e-6 for d in delta],axis=1)
            np.testing.assert_allclose(j, finite_diff, rtol=1e-6, atol=1e-6)

    def test_pose_hint_uses_directions_not_translated_vectors(self):
        a = wrist_references([0.,0.,1.],T(.5,.2,.9),"right",center_object_m=[0.,0.,.02],
                               up_world=[0.,0.,1.],headings=[.3],rolls=[.55])
        b = wrist_references([1.,0.,1.],T(1.5,.2,.9),"right",center_object_m=[0.,0.,.02],
                               up_world=[0.,0.,1.],headings=[.3],rolls=[.55])
        self.assertEqual(a,b)
        x, z = a[0]["palm_normal"], a[0]["wrist_to_knuckles"]
        self.assertAlmostEqual(np.dot(x,z),0.)
        self.assertAlmostEqual(np.linalg.norm(x),1.)
        self.assertAlmostEqual(np.linalg.norm(z),1.)

    def test_motion_equivalence_requires_all_knots(self):
        from ..routes import representatives
        from ..common import clone
        c = dict(id="one", side="left", binding={"instance":"held"}, model_sha256="m",
                 profile_sha256="p", units={"length":"m"}, grasp_type="hook", object_region="bar",
                 constraints={}, contacts=[], pregrasp=[{"time_s":.5}], grasp=[{"time_s":.8}],
                 squeeze=[{"time_s":.95}],preview={"rank_score":.4})
        d = dict(clone(c),id="two")
        self.assertEqual(len(representatives([c,d])),1)
        d["pregrasp"][0]["time_s"] += .02
        self.assertEqual(len(representatives([c,d])),2)
        d = dict(clone(c),id="other",binding={"instance":"other"})
        self.assertEqual(len(representatives([c,d])),2)

    def test_companion_must_be_open_and_free(self):
        from ..routes import free_arm_options
        from ..common import Decline
        hand = {"command_rad":[.0]*6,"encoder_rad":[.0]*6}
        body = {"base_T":T(),"hands":{"left":hand}}
        kwargs = dict(measured=body,free_side="left",role="free",segment_index=0,
                      offsets_m=[.03],max_displacement_m=.03)
        origin = [{"right":{"candidate":"right-test"},"seconds":1.2}]
        proposal = free_arm_options(origin,**kwargs)[0]
        self.assertNotIn("left",origin[0])
        self.assertFalse(proposal["motion_authorized"])
        self.assertTrue(proposal["requires_new_full_preview"])
        with self.assertRaises(Decline):
            free_arm_options(origin,**dict(kwargs,role="carry"))
        hand["command_rad"][1]=.45
        with self.assertRaises(Decline):
            free_arm_options(origin,**kwargs)
