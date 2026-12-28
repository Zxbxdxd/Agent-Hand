from pathlib import Path
import ast,math
from unittest import TestCase
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial.transform import Rotation as R

class SettledWrist(TestCase):
    def setUp(self):
        parent=Path(__file__).resolve().parents[1]/"variants"/"h66"/"putin_oven2.py"
        s=ast.parse(parent.read_text())
        part=[n for n in s.body if isinstance(n,ast.FunctionDef) and n.name=="settled_right"]
        self.delta=np.array([-.035,.085,.012])
        self.end=np.eye(4)
        self.end[:3,3]=self.delta
        h=dict(fk=self.end,command_rad=[0.]*6,encoder_rad=[.01]*6)
        def stop(why):raise ValueError(why)
        self.env=dict(ctx={},math=math,np=np,matrix=np.asarray,stop=stop,
             robo=NS(observe=lambda:dict(robot=dict(hands=dict(right=h)))))
        exec(compile(ast.Module(body=part,type_ignores=[]),"<dwell-check>","exec"),self.env)
        self.eval=lambda:self.env["settled_right"](np.eye(4),self.delta,np.eye(3),"dorsal",.02,np.deg2rad(8.))

    def test_recheck_slow_angular_drift(self):
        self.end[:3,:3]=R.from_euler("x",7.99,degrees=True).as_matrix()
        self.eval()
        self.end[:3,:3]=R.from_euler("x",12.04,degrees=True).as_matrix()
        with self.assertRaisesRegex(ValueError,"unconfirmed_settled_wrist"):self.eval()

    def test_stationary_or_offset_is_rejected(self):
        for v in (np.zeros(3),self.delta+[.002,.0,.025]):
            self.end[:3,3]=v
            with self.assertRaises(ValueError):self.eval()
