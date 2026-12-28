"""Unit checks of the single alignment proposal. No backend, sensor or actor."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock
import numpy as np
from scipy.spatial.transform import Rotation


class Align(TestCase):
    tag="h45"
    fraction=.45

    def setUp(self):
        code=Path(__file__).resolve().parents[1]/"variants"/self.tag/"putin_oven2.py"
        rows=[n for n in ast.parse(code.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="turn_for_grasp"]
        self.start=np.eye(4)
        self.final=np.eye(4)
        self.turn=np.array([self.fraction,.0,.0])
        self.shift=[-.027,.069,.052]
        self.final[:3,3]=self.shift
        self.final[:3,:3]=Rotation.from_rotvec(self.turn).as_matrix()
        lead=dict(frame_id="frame",intended_xyzw=Rotation.from_rotvec([1.,0.,0.]).as_quat().tolist(),candidate="cid",
             choices=[dict(delta=self.shift,rotation_world=self.turn.tolist(),scale=self.fraction,arm_margin_m=.03,image_margin=18.)])
        self.state=dict(frames=["frame"],wrist_aligned=True,moved=False,lead_choice=lead,pregrasped=True)
        def frame(q):return dict(robot=dict(hands={"right":dict(fk=q)}))
        self.host=NS(observe=Mock(side_effect=[frame(self.start),frame(self.final)]),
                     validate_call=Mock(return_value=dict(valid=True)))
        def stop(reason,*a):raise ValueError(reason)
        self.env=dict(ctx={},state=self.state,robo=self.host,np=np,math=math,stop=stop,
             empty_for_alignment=lambda:True,settled=lambda:True,matrix=lambda x:x,preview=Mock(side_effect=lambda a:a),
             execute=Mock(),phase=Mock(),settle=Mock(),steady_for_shutter=Mock(),frame=Mock())
        exec(compile(ast.Module(body=rows,type_ignores=[]),"<orientation-review>","exec"),self.env)
        self.call=self.env["turn_for_grasp"]

    def test_one_fresh_preview_and_one_unloaded_command(self):
        self.assertTrue(self.call(np.eye(4)))
        self.env["frame"].assert_called_once()
        self.assertEqual(self.env["preview"].call_args,self.env["execute"].call_args)
        row=self.env["execute"].call_args.args[0][0]["right"]
        self.assertSetEqual(set(row),{"rotvec","delta_m","express","use_measured"})
        self.assertFalse(self.call(np.eye(4)))
        self.env["execute"].assert_called_once()

    def test_unverified_or_stale_never_exposes(self):
        self.state["moved"]=True
        self.assertFalse(self.call(np.eye(4)))
        self.env["execute"].assert_not_called()
        self.env["frame"].assert_not_called()

    def test_disagreement_is_terminal(self):
        self.state["lead_choice"]["choices"][0]["rotation_world"]=[.32,.22,.0]
        with self.assertRaisesRegex(ValueError,"invalid_free_orientation"):
            self.call(np.eye(4))
        self.env["preview"].assert_not_called()
        self.env["frame"].assert_not_called()

    def test_readback_not_wish(self):
        self.final[:3,3]*=.75
        with self.assertRaisesRegex(ValueError,"approach_rotation_unconfirmed"):
            self.call(np.eye(4))
        self.env["execute"].assert_called_once()
        self.env["frame"].assert_not_called()

    def test_decline_stays_declined(self):
        self.env["preview"].side_effect=None
        self.env["preview"].return_value=None
        self.assertFalse(self.call(np.eye(4)))
        self.env["execute"].assert_not_called()
        self.env["frame"].assert_not_called()

class ShorterTurn(Align):
    tag="h49"
    fraction=.33

class BentTurn(ShorterTurn):
    tag="h52"
    def setUp(self):
        super().setUp()
        self.advice=self.state["lead_choice"]["choices"][0]
        self.advice["advice_only"]=True

    def test_bend_bound_to_complete_preview(self):
        from hand_consistency.lead_curve import plan
        first=.47*np.array(self.shift)+np.array([0.,-.025,-.007])
        self.advice["via"]=dict(fraction=.31,relative_mm=[0,-25,-7],motion_authorized=False,
                                first_delta=first.tolist())
        self.assertTrue(self.call(np.eye(4)))
        expected=plan(np.eye(4),dict(first_delta=first,original=self.advice,fraction=.31))
        self.env["preview"].assert_called_once_with(expected)
        self.env["execute"].assert_called_once_with(expected)
        self.env["frame"].assert_called_once()

    def test_no_partial_execution_if_unverified(self):
        first=.47*np.array(self.shift)+np.array([0.,-.025,-.009])
        self.advice["via"]=dict(fraction=.31,relative_mm=[0,-25,-7],motion_authorized=False,
                                first_delta=first.tolist())
        with self.assertRaisesRegex(ValueError,"invalid_free_turn_midpoint"):
            self.call(np.eye(4))
        self.env["execute"].assert_not_called()
        self.env["frame"].assert_not_called()

class FirstAxis(BentTurn):
    tag="h55"

    def pair(self):
        hand=np.eye(4)
        hand[:3,3]=[.17,.18,.14]
        last=hand.copy()
        last[:3,3]+=[-.01,.032,.012]
        def frame(p,l):
            return dict(robot={"hands":{"right":{"fk":p},"left":{"fk":l,
                    "encoder_rad":[.01]*6,"command_rad":[0.]*6}}})
        self.state.update(wrist_aligned=False,transit_checked=True)
        self.host.observe.side_effect=[frame(self.start,hand),frame(self.start,hand),frame(self.final,last)]
        return last

    def test_free_axis_uses_both_real_sides(self):
        self.pair()
        self.assertTrue(self.call(np.eye(4),entry=True))
        attempted=self.env["execute"].call_args.args[0]
        np.testing.assert_allclose(attempted[0]["left"]["delta_m"],[-.01,.032,.012])
        self.assertTrue(self.state["wrist_aligned"])
        self.assertTrue(self.state["lead_done"])
        self.assertTrue(self.env["ctx"]["free_shoulder"]["unladen"])

    def test_no_shutter_without_left_response(self):
        last=self.pair()
        last[1,3]=.18
        with self.assertRaisesRegex(ValueError,"left_shoulder_reference_unconfirmed"):
            self.call(np.eye(4),entry=True)
        self.env["frame"].assert_not_called()

class MixedAxis(FirstAxis):
    tag="h57"

    def configure(self):
        from hand_consistency.axis_fit import ANGLES
        self.env["axis_menu"]=[list(v)for v in ANGLES]
        self.pair()
        task=list(ANGLES[4])
        spin=Rotation.from_rotvec(task)
        expected=Rotation.from_rotvec([.87,.168,-.819])
        reduction=expected.magnitude()-(expected*spin.inv()).magnitude()
        self.state["lead_choice"]["intended_xyzw"]=expected.as_quat().tolist()
        self.advice.update(rotation_option=4,task_rotation=task,scale=reduction/expected.magnitude(),
                   rotation_world=task,predicted_reduction_rad=reduction)
        self.final[:3,:3]=spin.as_matrix()

    def test_uncoupled_vector_matches_signed_target(self):
        self.configure()
        self.assertTrue(self.call(np.eye(4),entry=True))
        self.assertGreater(self.env["ctx"]["approach_rotation"]["initial_rad"]-
              self.env["ctx"]["approach_rotation"]["final_rad"],.25)

    def test_mixed_axis_must_be_declared(self):
        self.configure()
        self.advice["rotation_option"]=1
        with self.assertRaisesRegex(ValueError,"unbound_mixed_axes"):
            self.call(np.eye(4),entry=True)
        self.env["preview"].assert_not_called()

    def test_prediction_independently_rechecked(self):
        self.configure()
        self.advice["predicted_reduction_rad"]+=.1
        with self.assertRaisesRegex(ValueError,"unverified_axis_improvement"):
            self.call(np.eye(4),entry=True)
        self.env["preview"].assert_not_called()

class LoadRankedTurn(BentTurn):
    tag="h77"

    def setUp(self):
        super().setUp()
        self.env["settled_right"]=Mock(return_value=self.final)

    def test_lower_demand_before_higher_demand(self):
        higher=dict(self.advice,delta=[-.016,.018,.088])
        self.state["lead_choice"]["choices"].insert(0,higher)
        self.assertTrue(self.call(np.eye(4)))
        predicted=self.env["preview"].call_args.args[0]
        self.assertEqual(len(predicted),1)
        np.testing.assert_allclose(predicted[0]["right"]["delta_m"],self.shift)
        self.assertEqual(predicted[0]["seconds"],1.90)
        self.env["settled_right"].assert_called_once()

class SecondAxis(LoadRankedTurn):
    tag="h83"

    def apply_option(self):
        from hand_consistency.axis_fit import ANGLES
        self.env["axis_menu"]=[list(v)for v in ANGLES]
        self.state["settled_wrist_rotation"]=[.004,.06,-.025]
        task=list(ANGLES[4])
        spin=Rotation.from_rotvec(task)
        expected=Rotation.from_rotvec([.87,.168,-.819])
        reduction=expected.magnitude()-(expected*spin.inv()).magnitude()
        self.state["lead_choice"]["intended_xyzw"]=expected.as_quat().tolist()
        self.advice.update(rotation_option=4,task_rotation=task,scale=reduction/expected.magnitude(),
                   rotation_world=task,predicted_reduction_rad=reduction)
        self.final[:3,:3]=spin.as_matrix()

    def test_second_axis_bound(self):
        self.apply_option()
        self.assertTrue(self.call(np.eye(4)))
        self.env["settled_right"].assert_called_once()
        self.env["frame"].assert_called_once()
        self.assertTrue(self.state["lead_done"])

    def test_second_axis_requires_initial_dwell(self):
        self.apply_option()
        self.state.pop("settled_wrist_rotation")
        with self.assertRaisesRegex(ValueError,"unbound_mixed_axes"):self.call(np.eye(4))
        self.env["execute"].assert_not_called()

    def test_no_amplification_of_planned_angle(self):
        self.apply_option()
        self.advice["predicted_reduction_rad"]+=.08
        with self.assertRaisesRegex(ValueError,"unverified_axis_improvement"):self.call(np.eye(4))
        self.env["execute"].assert_not_called()

class ActiveShoulder(LoadRankedTurn):
    tag="h89"

    def both(self,remaining):
        self.state.update(settled_wrist_rotation=[.02,.04,-.04])
        start=np.eye(4)
        start[:3,3]=[.175,.167,.15]
        last=start.copy()
        last[:3,3]+=[-.022,.032,.012]
        def frame(p,l):
            return dict(robot=dict(hands=dict(right=dict(fk=p),left=dict(
                fk=l,encoder_rad=[.01]*6,command_rad=[0.]*6))))
        self.host.observe.side_effect=[frame(self.start,start),frame(self.start,start),
                 frame(self.final,last),frame(self.final,last if remaining else start)]

    def test_late_comotion(self):
        self.both(True)
        self.assertTrue(self.call(np.eye(4)))
        req=self.env["execute"].call_args.args[0]
        np.testing.assert_allclose(req[0]["left"]["delta_m"],[-.022,.032,.012])
        self.env["frame"].assert_called_once()

    def test_fresh_photo_blocked_if_left_did_not_remain(self):
        self.both(False)
        with self.assertRaisesRegex(ValueError,"settled_left_motion_lost"):self.call(np.eye(4))
        self.env["frame"].assert_not_called()

class ReverseBend(ActiveShoulder):
    tag="h91"

    def test_reverse_moves_and_same_terminal_targets(self):
        from hand_consistency.axis_fit import BOTH
        self.env["axis_menu"]=BOTH
        target=Rotation.from_rotvec([-1.3065,-.5867,.2081])
        task=BOTH[7]
        turn=Rotation.from_rotvec(task)
        progress=target.magnitude()-(target*turn.inv()).magnitude()
        shift=np.array([-.017,.065,.052])
        self.final[:3,3]=shift
        self.final[:3,:3]=turn.as_matrix()
        self.state["lead_choice"]["intended_xyzw"]=target.as_quat().tolist()
        self.advice.update(rotation_option=7,task_rotation=task,scale=progress/target.magnitude(),
             delta=shift.tolist(),rotation_world=task,predicted_reduction_rad=progress,
             via=dict(relative_mm=[0,28,-7],first_delta=(.47*shift+[0.,.028,-.007]).tolist(),
                      fraction=.68,motion_authorized=False))
        self.both(True)
        self.assertTrue(self.call(np.eye(4)))
        self.env["execute"].assert_called_once()
        req=self.env["execute"].call_args.args[0]
        self.assertEqual(len(req),2)
        for side,expected in (("left",[-.022,.032,.012]),("right",shift)):
            np.testing.assert_allclose(np.add(*[p[side]["delta_m"]for p in req]),expected)
        self.env["frame"].assert_called_once()

class CenterApproach(ActiveShoulder):
    tag="h98"

    def test_two_wrists_on_measured_rightward_rotation(self):
        from hand_consistency.axis_fit import CENTER
        self.env["axis_menu"]=CENTER
        goal=Rotation.from_rotvec([1.10443028,.57310262,-.94730473])
        turn=Rotation.from_rotvec(CENTER[5])
        motion=[-.032,.079,.028]
        progress=goal.magnitude()-(goal*turn.inv()).magnitude()
        self.final[:3,3]=motion
        self.final[:3,:3]=turn.as_matrix()
        self.state["lead_choice"]["intended_xyzw"]=goal.as_quat().tolist()
        self.advice.update(rotation_option=5,task_rotation=CENTER[5],scale=progress/goal.magnitude(),
             delta=motion,rotation_world=CENTER[5],predicted_reduction_rad=progress)
        self.both(True)
        self.assertTrue(self.call(np.eye(4)))
        completed=self.env["execute"].call_args.args[0][0]
        np.testing.assert_allclose(completed["right"]["delta_m"],motion)
        np.testing.assert_allclose(completed["left"]["delta_m"],[-.022,.032,.012])
        self.assertFalse(any("candidate"in completed[k]for k in ("left","right")))
        self.assertTrue(self.state["lead_done"])

class PreferredDisplacement(CenterApproach):
    tag="h99"

    def test_smaller_rise_on_current_exposure(self):
        self.both(True)
        self.shift=[-.017,.079,.028]
        self.final[:3,3]=self.shift
        low=dict(self.advice,delta=self.shift,image_margin=18.)
        self.state['lead_choice']['choices'].append(low)
        self.assertTrue(self.call(np.eye(4)))
        path=self.env["execute"].call_args.args[0]
        np.testing.assert_allclose(path[0]["right"]["delta_m"],self.shift)
