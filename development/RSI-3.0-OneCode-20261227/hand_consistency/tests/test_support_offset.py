import copy
import unittest
import numpy as np

from hand_consistency.support_offset import proposal,registered_options


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.reg=dict(source="sam3_wapr_rgbd",calibration="current",pose_source="current",frame_id="f",
            observation_id="f",instance_id="a",object_id="o",world_T_object=np.eye(4).tolist(),
            profile=dict(bounds=[[-.03,-.03,-.06],[.03,.03,.06]]))
        self.patch=dict(id="visible_surface_f",method="visible_rgbd_band",points=240,normal_object=[0.,0.,1.],
                        bounds_object_m=[[-.15,-.13,-.065],[.15,.13,-.045]],p90_m=.001,offset_m=-.056)
        self.eye=np.array([-.47,.05,.40])

    def test_fixed_registration_and_optical_direction(self):
        snapshot=copy.deepcopy(self.reg)
        info=proposal(self.reg,self.patch,self.eye)
        self.assertEqual(snapshot,self.reg)
        self.assertFalse(info["motion_authorized"])
        self.assertTrue(info["original_preview_required"])
        v=np.array(info["delta_m"])
        np.testing.assert_allclose(np.cross(v,self.eye),np.zeros(3),atol=1.e-12)
        self.assertAlmostEqual(v[2],.004)
        self.assertFalse(info["pose_changed"])

    def test_stale_missing_and_inconsistent_patches(self):
        for changes in (dict(id="visible_surface_other"),dict(offset_m=-.062),dict(offset_m=-.045),
                        dict(normal_object=[.4,0.,.8]),dict(points=10),
                        dict(p90_m=.006),dict(offset_m=-.0598),dict(method="guessed")):
            self.assertIsNone(proposal(self.reg,dict(self.patch,**changes),self.eye))
        self.assertIsNone(proposal(dict(self.reg,pose_source="retained"),self.patch,self.eye))

    def test_no_implicit_shift_without_explicit_pads(self):
        self.assertEqual(registered_options({},dict(role="lift"),[],self.reg,self.patch,None),[])
        self.assertIsNone(proposal(self.reg,self.patch,self.eye,limit=.004))

    def test_refit_does_not_rewrite_or_double_offset(self):
        from hand_consistency.coherent import fit
        zero=[0.,0.,0.]
        point=dict(position_in_object_m=zero)
        raw={"id":"unmodified","pregrasp":[point],"squeeze":[point]}
        ref=copy.deepcopy(raw)
        correction=proposal(self.reg,self.patch,self.eye)["delta_m"]
        def search(unbound,*args,**kwargs):
            self.assertNotIn("id",unbound)
            for stage in ("pregrasp","squeeze"):
                np.testing.assert_allclose(unbound[stage][0]["position_in_object_m"],correction)
            np.testing.assert_allclose(kwargs["seed"][:3,3],correction)
            return dict(xyz=(np.array(correction)+[.2,-.1,.03]).tolist())
        hint=fit(search,raw,self.reg,None,None,self.patch,None,None,None,None,None,np.eye(4),correction)
        self.assertEqual(raw,ref)
        np.testing.assert_allclose(hint["xyz"],[.2,-.1,.03])
        np.testing.assert_allclose(np.asarray(hint["xyz"])+correction,
                                  np.array(correction)+[.2,-.1,.03])
