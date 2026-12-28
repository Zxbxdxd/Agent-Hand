"""Compare a bound physical worker's two original preflight summaries after closure."""
from copy import deepcopy
from time import monotonic
import numpy as np
from .recheck_case import Replay,snapshot
from .precheck import sha
from agent_hand_v2.common import check


def run(root,allow,oven,*,compare=False):
    trial=Replay(root,allow,oven)
    trial.keep_wrists=compare
    samples=[]
    screen=trial.screen
    p=screen.planner
    body=screen.body
    out=[]
    t=monotonic()
    for source in (trial.earlier,trial.later):
        seed=source["planning_input"]
        check(seed and seed["scope"]=="robot_kinematic_seed","missing plan input")
        reference=np.array(seed["base_xyz_wxyz"])
        angles=np.array(seed["axes_rad"])
        check(sha(np.r_[reference,angles])==seed["root_and_axes_sha256"],"seed identity")
        screen.robot=snapshot(source)
        examples=body()
        prior=examples[p.k.rq:p.k.rq+7]
        pose_error=np.linalg.norm(prior[:3]-reference[:3])
        origin_error=min(np.linalg.norm(prior[3:]-reference[3:]),np.linalg.norm(prior[3:]+reference[3:]))
        motor_difference=float(np.max(np.abs(angles-examples[screen.qpos])))
        check(pose_error<1.e-4 and origin_error<1.e-4 and motor_difference<1.e-5,"measured seed disagreement")
        def readback():
            data=body()
            data[p.k.rq:p.k.rq+7]=reference
            data[screen.qpos]=angles
            return data
        screen.body=readback
        p._current_profile=trial.earlier["sampling"] if source["operation"]=="recheck" else None
        try:
            item=trial.evaluate(source,source["requested"])
        finally:
            p._current_profile=None
            screen.body=body
        if compare:samples.append(trial.verified_wrist)
        out.append(dict(origin_translation_m=float(pose_error),rotation_distance=float(origin_error),
                  axes_error=motor_difference,comparison=item))
    if compare:
        from .wrist_difference import measure
        return measure(trial,samples,out,t)
    return dict(frame=trial.counts,checks=out,scope="closed_robot_only_check",
          elapsed_s=monotonic()-t,motion_authorized=False,physics_steps=0,robot_output=False)

def compare(root,allow,oven):return run(root,allow,oven,compare=True)
