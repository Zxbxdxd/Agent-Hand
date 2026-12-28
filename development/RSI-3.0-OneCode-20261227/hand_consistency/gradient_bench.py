"""Closed-archive ablation of missing robot IK gradients."""
from copy import deepcopy
from time import monotonic
from .gradient_proof import supplement
from .recheck_case import Replay


def run(root,allow,oven):
    trial=Replay(root,allow,oven)
    from rsi_oven2 import dual
    base=dual.RobotSeparation
    cases=[]
    start=monotonic()
    for seconds in (trial.earlier["requested"][0]["seconds"],1.68,1.36,1.92,2.08):
        if monotonic()-start>135.:break
        for mode in ("watch","fill"):
            refs=[]
            class Review(supplement(base,observe=mode=="watch")):
                def __init__(self,*a,**kw):
                    super().__init__(*a,**kw)
                    refs.append(self.audit)
            dual.RobotSeparation=Review
            try:
                for state in (trial.earlier,trial.later):
                    refs.clear()
                    q=deepcopy(state["requested"])
                    q[0]["seconds"]=seconds
                    t=monotonic()
                    data=trial.evaluate(state,q)
                    cases.append(dict(seconds=seconds,mode=mode,source=state["operation"],elapsed_s=monotonic()-t,
                     gradients=refs.copy(),issues=data.get("issues"),error=data.get("error"),
                     gap=data.get("clearance_mm"),samples=[z["segments"][0]["samples"] for z in data["branches"]]))
            finally:dual.RobotSeparation=base
    return dict(frame=trial.counts,elapsed_s=monotonic()-start,cases=cases,
       original_eligibility_unchanged=True,scope="robot_reference_reconstruction_only",
       motion_authorized=False,robot_output=False,physics_steps=0)
