import unittest
import numpy as np
from hand_consistency.free_sweep_rank import poses
from hand_consistency.fit_budget import until,completed


class ShapeAlternatives(unittest.TestCase):
    def test_matching_endpoints_and_both_legs(self):
        from scipy.spatial.transform import Rotation
        base=np.eye(4)
        base[:3,:3]=Rotation.from_rotvec([.03,-.04,.71]).as_matrix()
        start=np.array([.112,1.3,.84])
        vec=np.array([-.03,.072,.057,-.49,-.12,.065])
        a,b=poses(base,start,vec,bend=False)
        c,d=poses(base,start,vec,bend=True)
        self.assertEqual(len(a),37)
        np.testing.assert_allclose(a[[0,-1]],c[[0,-1]])
        np.testing.assert_allclose(b.as_rotvec()[[0,-1]],d.as_rotvec()[[0,-1]])
        np.testing.assert_allclose(c[18]-start,base[:3,:3]@(.47*vec[:3]+[-.035,-.017,0.]))
        np.testing.assert_allclose(d[18].as_rotvec(),base[:3,:3]@(.31*vec[3:]))
        self.assertIsNone(poses(base,start,np.ones(6),bend=True))

    def test_first_screen_is_fair_and_immutable_deadline(self):
        plans=[(i,dict(name=k,optimize=(k=="local_fit")))
               for k in ("registered","local_fit","elevated","tangent") for i in range(2)]
        self.assertAlmostEqual(until(10.,11.6,plans),10.2)
        self.assertAlmostEqual(until(10.4,11.6,plans[2:]),10.8)
        self.assertLessEqual(until(11.58,11.6,plans[3:]),11.6)
        with self.assertRaises(ValueError):until(11.6,11.6,plans)

    def test_late_or_changed_suggestions_have_no_effect(self):
        proposal=dict(candidate="a",path_sha256="id",motion_authorized=False,full_preview_required=True)
        screen=dict(candidate="a",direction="local_fit",path_sha256="id",status="screened_out",elapsed_s=.15,slice_s=.17)
        for changed in ({},{"candidate":"b"},{"path_sha256":"old"},{"elapsed_s":.1701},{"status":"budget_exhausted"}):
            valid=completed(dict(evaluations=[dict(screen,**changed)]),[proposal])
            self.assertEqual(bool(valid),not changed)

class AxisDiversity(unittest.TestCase):
    def test_distinct_translations_first(self):
        from hand_consistency.axis_fit import cover,STEEP
        motions=[dict(delta=[.009,y,.075],task_rotation=angle)for y in (.039,.055,.069)for angle in STEEP]
        order=cover(motions)
        self.assertEqual([r['delta'][1]for r in order[:3]],[.039,.055,.069])
        self.assertTrue(all(r["task_rotation"]==[.44,-.1,0.]for r in order[:3]))
        self.assertEqual(len(motions),len(order))
        self.assertEqual(set(map(id,motions)),set(map(id,order)))
        self.assertEqual(cover([]),[])

class ReverseAxis(unittest.TestCase):
    def test_two_signed_directions(self):
        from unittest.mock import patch
        from scipy.spatial.transform import Rotation as R
        from hand_consistency import axis_fit as fit
        with patch.object(fit,"ANGLES",fit.BOTH):
            h=np.eye(4)
            for v in ([1.222,.45,-.877],[-1.307,-.587,.208]):
                r=R.from_rotvec(v)
                x=np.eye(4);x[:3,:3]=r.as_matrix()
                options=list(fit.turns(h,h,x))
                self.assertTrue(options)
                for k,spin,progress,before in options:
                    self.assertGreaterEqual(progress,.255)
                    self.assertAlmostEqual(progress,before-(r*R.from_rotvec(spin).inv()).magnitude())
                    self.assertGreater(spin[0]*v[0],0.)
                    self.assertTrue(np.allclose(spin,fit.BOTH[k]))
            self.assertEqual(list(fit.turns(h,h,h)),[])

class AxisGrid(unittest.TestCase):
    def test_poses_are_still_bounded_by_wrist_and_image_workspace(self):
        from hand_consistency.axis_bank import enumerate_moves
        h=np.eye(4)
        h[:3,3]=[.136,-.123,.200]
        items=enumerate_moves(np.eye(4),h)
        self.assertTrue(items)
        self.assertIn([-.017,.065,.052],[x["delta"]for x in items])
        for q in items:
            t=np.asarray(q['delta'])
            self.assertTrue(.084<np.linalg.norm(t)<.113)
            x,y,z=h[:3,3]+t
            self.assertTrue(.062<=x<=.238 and -.208<y<-.056 and .095<z<.269)
            self.assertEqual(set(q),{"delta"})

class LateralApproach(unittest.TestCase):
    def test_measured_reach_bank(self):
        from hand_consistency.axis_bank import toward_center
        H=np.eye(4)
        H[:3,3]=[.153,-.107,.184]
        alternatives=toward_center(np.eye(4),H)
        self.assertIn(dict(delta=[-.017,.079,.028]),alternatives)
        for record in alternatives:
            self.assertEqual(set(record),{"delta"})
            shift=np.array(record["delta"])
            x,y,z=shift+H[:3,3]
            self.assertTrue(.084<np.linalg.norm(shift)<.105)
            self.assertTrue(.062<=x<=.238 and -.15<y<-.02 and .095<z<.269)
            self.assertGreater(shift[1],0.)
        H[1,3]=-.035
        self.assertEqual(toward_center(np.eye(4),H),[])

class CenterHeading(unittest.TestCase):
    def test_archived_direction_exact_minimum_preserved(self):
        from hand_consistency import axis_fit as fit
        from unittest.mock import patch
        from scipy.spatial.transform import Rotation as R
        identity=np.eye(4)
        goal=np.eye(4)
        goal[:3,:3]=R.from_rotvec([1.10443028,.57310262,-.94730473]).as_matrix()
        with patch.object(fit,"ANGLES",fit.BOTH):
            self.assertEqual(list(fit.turns(identity,identity,goal)),[])
        with patch.object(fit,"ANGLES",fit.CENTER):
            accepted=list(fit.turns(identity,identity,goal))
            self.assertEqual(len(accepted),8)
            self.assertGreaterEqual(min(q[2]for q in accepted),.255)
            self.assertTrue(all(.315<=np.linalg.norm(q[1])<=.55 for q in accepted))
