import ast
import math
import unittest
import numpy as np
from unittest.mock import Mock
from types import SimpleNamespace as NS
from scipy.spatial.transform import Rotation
from pathlib import Path


class Turn(unittest.TestCase):
    tag="h62"
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/"variants"/self.tag/"putin_oven2.py"
        source=ast.parse(path.read_text())
        rows=[node for node in source.body if isinstance(node,ast.FunctionDef)and node.name in ("clear_by_height","settled_right")]
        self.delta=np.array([-.035,.058,.054])
        self.omega=np.array([.1,.045,.08])
        self.before=np.eye(4)
        self.after=np.eye(4)
        self.after[:3,3]=self.delta
        self.after[:3,:3]=Rotation.from_rotvec(self.omega).as_matrix()
        self.row=dict(delta=self.delta.tolist(),rotation_world=self.omega.tolist(),turn_body=self.omega.tolist(),
                 arm_margin_m=.008,approval=False,image_margin=14.,early_depth=dict(approval=False,sampled_inside=0),
                 contact_overlap=35,previous_contact=55,entry_overlap=80,previous_entry=86)
        data=dict(frame_id="x",candidate="c",ref=[0.,0.,0.],choices=[self.row])
        self.state=dict(height_request=data,frames=["x"],pregrasped=True,wrist_aligned=True)
        def feedback(m):return dict(robot=dict(hands=dict(right=dict(fk=m,command_rad=[.0]*6,encoder_rad=[.01]*6))))
        robot=NS(observe=Mock(side_effect=[feedback(self.before),feedback(self.after),feedback(self.after)]),
            validate_call=Mock(return_value=dict(valid=True)))
        def stop(reason,*args):raise ValueError(reason)
        self.env=dict(ctx={},state=self.state,np=np,math=math,robo=robot,matrix=np.asarray,
                      execute=Mock(),preview=Mock(side_effect=lambda path:path),frame=Mock(),phase=Mock(),
                      settled=lambda:True,empty_for_alignment=lambda:True,stop=stop,settle=Mock(),steady_for_shutter=Mock())
        exec(compile(ast.Module(body=rows,type_ignores=[]),"<free-upper-reference>","exec"),self.env)
        self.call=lambda:self.env["clear_by_height"](np.eye(4))

    def test_empty_once(self):
        self.assertTrue(self.call())
        self.assertEqual(self.env["preview"].call_args,self.env["execute"].call_args)
        self.assertEqual(set(self.env["preview"].call_args.args[0][0]["right"]),
                          {"delta_m","rotvec","use_measured","express"})
        self.env["frame"].assert_called_once()
        self.assertFalse(self.call())

    def test_no_loss_at_either_projection(self):
        self.row["entry_overlap"]=88
        with self.assertRaisesRegex(ValueError,"bad_free_height"):self.call()
        self.env["preview"].assert_not_called()

    def test_no_static_reobservation(self):
        self.after[:3,3]=self.delta*.49
        with self.assertRaisesRegex(ValueError,"unconfirmed_free_height"):self.call()
        self.env["frame"].assert_not_called()

    def test_rejection_never_becomes_a_move(self):
        self.env["preview"].side_effect=None
        self.env["preview"].return_value=None
        self.assertFalse(self.call())
        self.env["execute"].assert_not_called()
        self.env["frame"].assert_not_called()

class Feedback(Turn):
    tag="h72"

    def test_already_realized_turn_takes_lower_priority(self):
        from copy import deepcopy
        other=deepcopy(self.row)
        other.update(rotation_world=[0.,-.065,-.025],turn_body=[0.,-.065,-.025])
        self.state["height_request"]["choices"].append(other)
        self.state["settled_wrist_rotation"]=[.0,.091,-.05]
        self.after[:3,:3]=Rotation.from_rotvec(other["rotation_world"]).as_matrix()
        self.assertTrue(self.call())
        self.assertEqual(self.env["ctx"]["turn_reserve"]["order"],[1,0])
        self.assertEqual(self.env["execute"].call_args.args[0][0]["right"]["rotvec"],other["rotation_world"])

    def test_malformed_held_rotation_not_reused(self):
        self.state["settled_wrist_rotation"]=[.0,.20,-.05]
        with self.assertRaisesRegex(ValueError,"wrist_measurement_mismatch"):
            self.call()
        self.env["execute"].assert_not_called()
