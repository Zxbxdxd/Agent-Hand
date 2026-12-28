"""The identity-recovery branch can request a turn, never a guessed approach."""
import ast
import math
import copy
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from hand_consistency.metrics import tools,locate,T


class EndDecision(Exception):
    pass


def decision(observed,old,*,steps=1):
    # Only parse the specific read-only parts of the OneCode cell.
    src=T/"hand_consistency/variants/h34/putin_oven2.py"
    names={"locate","cleared_after_search","peak_joint_speed","settled","matrix","fingers","hand",
           "visible_cads","phase"}
    tree=ast.parse(src.read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    ctx=dict(outcome={},stance_feedback=[dict(meaningful=True,request_m=[0.,0.],yaw_rad=.294)])
    state=dict(moved=False,vision=old["vision"],steps=0,sample=old,
               frames=[old["vision"]["frame_id"]],stopped=False)
    def first(shift,yaw):
        if state["steps"]:raise EndDecision("extra_walk")
        state.update(steps=steps,vision=observed["vision"],sample=observed)
        state["frames"].append(observed["vision"]["frame_id"])
    def stop(reason,*args):raise EndDecision(reason)
    def query(shift,yaw,empty):
        raise EndDecision((shift.tolist(),round(math.degrees(yaw)),empty))
    env=dict(np=np,math=math,robo=SimpleNamespace(observe=lambda:observed),ctx=ctx,state=state,
             walk=first,stop=stop,change_empty_stance=query)
    exec(compile(tree,"public_decision_only","exec"),env)
    try:
        env["locate"]()
    except EndDecision as event:return event.args[0]
    return None


class SearchTests(unittest.TestCase):
    def setUp(self):
        rows=tools(locate("h32"))
        self.old=copy.deepcopy(rows[5]["output"]["observation"])
        self.ambiguous=copy.deepcopy(rows[-1]["output"]["observation"])

    def test_snapshot_has_only_a_search_turn(self):
        self.assertEqual(decision(self.ambiguous,self.old),([0.,0.],14,True))

    def test_no_second_retry_or_incomplete_evidence(self):
        self.assertEqual(decision(self.ambiguous,self.old,steps=2),"missing_view_direction")
        self.ambiguous["vision"]["targets"]["cup"]["found"]=False
        self.assertEqual(decision(self.ambiguous,self.old),"missing_view_direction")
