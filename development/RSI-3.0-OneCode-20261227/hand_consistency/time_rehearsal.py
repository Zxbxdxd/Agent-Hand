"""Dry-run a fresh template and a fresh recheck. Only archived measured states."""
from time import monotonic
from copy import deepcopy
from .gradient_proof import supplement
from .profile_lock import open_plan,check_plan,parameterize
from .recheck_case import Replay
from .precheck import sha


def run(root,allow,oven,*,single=False):
    case=Replay(root,allow,oven)
    from rsi_oven2 import dual
    guard,solver=dual.RobotSeparation,dual.parameterize
    p=case.planner
    t=monotonic()
    output=[]
    trace=[]
    class Check(supplement(guard)):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            trace.append(self.audit)
    dual.RobotSeparation=Check
    try:
        waits=[case.earlier["requested"][0]["seconds"]]
        if not single:waits.extend([1.68,1.36,1.92,2.08])
        for sec in waits:
            if monotonic()-t>154:break
            requests=deepcopy(case.earlier["requested"])
            requests[0]["seconds"]=sec
            row=dict(seconds=sec,checks=[])
            output.append(row)
            for index,state in enumerate((case.earlier,case.later)):
                trace.clear()
                stamp=dict(operation=state["operation"],request_sha256=sha(requests),call=state["call"])
                last=[]
                def planned(rows,robot,q,desk,*,origins=None):
                    open_plan(p,stamp,q)
                    cursor=[]
                    def locked(ik,knots,samples,count,indices):
                        n=len(cursor)%len(rows)
                        cursor.append(n)
                        return parameterize(p,n,solver,ik,knots,samples,count,indices)
                    dual.parameterize=locked
                    try:
                        parts=case.raw_plan(rows,robot,q,desk,origins=origins)
                        for part in parts:part[-1]["_solver_trace"]=trace[-1]
                        last.extend(parts)
                        return parts
                    finally:dual.parameterize=solver
                log=case.evaluate(state,requests,method=planned)
                if last:check_plan(p,stamp,log,last)
                row["checks"].append(dict(operation=state["operation"],issues=log.get("issues"),error=log.get("error"),
                          feasible=log.get("feasible"),clearance=log.get("clearance_mm"),wrist_mm=log.get("wrist_mm"),
                          sampling=stamp.get("sampling"),zero=sum(a["zero"]for a in trace),
                          supplemented=sum(a["restored"]for a in trace)))
                if not log.get("feasible"):break
    finally:
        dual.RobotSeparation=guard
        dual.parameterize=solver
    return dict(frame=case.counts,checks=output,elapsed_s=monotonic()-t,
       scope="two_fresh_observed_robot_reconstructions",live_trajectory_reproduction=False,
       cleared_for_execution=False,physics_steps=0,robot_output=False)


def single(root,allow,oven):return run(root,allow,oven,single=True)
