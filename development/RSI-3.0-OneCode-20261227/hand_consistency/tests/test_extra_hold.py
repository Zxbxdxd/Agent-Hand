"""Unloaded wrist regulation with exactly one bounded last hold."""
import ast,math
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial.transform import Rotation as R


class Hold(unittest.TestCase):
    def rig(self,moves,rate):
        f=Path(__file__).resolve().parents[1]/"variants"/getattr(self,"tag","h74")/"putin_oven2.py"
        nodes=[q for q in ast.parse(f.read_text()).body if isinstance(q,ast.FunctionDef) and q.name=="steady_for_shutter"]
        self.index=0
        def sample():
            x=np.eye(4)
            x[:3,3]=[sum(a[0]for a in moves[:self.index]),0.,.0]
            x[:3,:3]=R.from_rotvec([0.,0.,sum(a[1] for a in moves[:self.index])]).as_matrix()
            return dict(robot=dict(time_s=.42*self.index,hands={s:dict(fk=x)for s in ("left","right")}))
        def call(name,seconds):
            self.assertEqual(name,"hold")
            self.assertEqual(seconds,.42)
            self.index+=1
            return dict(observation=sample(),physics_advanced=True,seconds=seconds)
        def stop(reason,*q):raise ValueError(reason)
        self.env=dict(math=math,np=np,stop=stop,call=call,robo=NS(observe=sample),
                   state=dict(frames=["prior"]),ctx={},matrix=np.asarray,peak_joint_speed=lambda:rate[self.index])
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"<settle>","exec"),self.env)
        return self.env["steady_for_shutter"]

    def test_one_more_on_velocity_decline(self):
        sequence=[(.0014,.0036),(.0032,.0154),(.00467,.0273),(.0004,.004)]
        wait=self.rig(sequence,[.023,.059,.0696,.0304,.011])
        wait(True)
        self.assertEqual(self.index,4)
        self.assertAlmostEqual(self.env["ctx"]["shutter_stability"][-1]["time"],1.68)

    def test_original_bound_cannot_be_overwritten(self):
        wait=self.rig([(.002,.004)]*2+[(.00467,.0273)]*2,[.02,.059,.0696,.03,.018])
        with self.assertRaisesRegex(ValueError,"incomplete_postgait"):wait(True)
        self.assertEqual(self.index,4)

    def test_no_extra_hold_during_gait_or_if_not_slowing(self):
        for pre,series in [(False,[.05,.059,.0696,.03]),(True,[.02,.059,.025,.03])]:
            wait=self.rig([(.002,.006),(.003,.004),(.00467,.0273)],series)
            with self.assertRaisesRegex(ValueError,"incomplete_postgait"):wait(pre)
            self.assertEqual(self.index,3)

class Marginal(Hold):
    tag="h99"

    def test_only_still_converging_may_use_last_budget(self):
        for initial,change,last_rate,count in ((8.35,-.03,.036,4),(8.35,.03,.036,3),
                                                (8.35,-.03,.065,3),(9.01,-.03,.036,3),
                                                (7.9,-.03,.036,3)):
            seq=[(.001,.05),(.002,math.radians(initial)-.05),(.001,math.radians(change)),(.0005,-.0005)]
            wait=self.rig(seq,[.1,.15,.06,last_rate,.01])
            wait(True,np.eye(3))
            self.assertEqual(self.index,count)
            self.assertEqual("converging_right_wrist"in self.env["ctx"],count==4)

    def test_still_unsettled_after_last_budget(self):
        seq=[(.002,.05),(.002,.096),(.001,-.0005),(.009,.014)]
        wait=self.rig(seq,[.1,.15,.06,.036,.04])
        with self.assertRaisesRegex(ValueError,"incomplete_postgait_convergence"):wait(True,np.eye(3))
        self.assertEqual(self.index,4)
