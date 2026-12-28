"""Compare the original whole check with isolated per-phase diagnostics.

Never install the isolated or sampled results in an approval. Visibility behind
foreground and across a prior shutter remains unobserved.
"""
from copy import deepcopy
from time import monotonic
import numpy as np
from .nominal import solve,traces
from . import intervals,rays


def run(root,allow,oven):
    screen,d,note,engine,candidate,action,evaluate=solve(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    base=np.asarray(screen.robot["base_T"])
    host=screen.p
    ws=host.workspace
    own,extra=rays.shell_support(screen,d)
    mask=exposure_objects(host.image.parent,ws,host.registrations)["cup"]["mask"]
    area=[]
    traces(screen,area)
    start=monotonic()
    hypotheses=[]
    for v in ([-.025,.057,.023],[-.021,.038,.067],[-.036,.051,.045],[-.022,.057,.049]):
        if monotonic()>start+154.:break
        q=base[:3,:3]@np.asarray(v)
        part=dict(seconds=1.16,right=dict(use_measured=True,express="world",delta_m=q.tolist()))
        result=dict(delta=v,whole_allowed=False,records=[])
        hypotheses.append(result)
        try:
            area.clear()
            prefix=evaluate([deepcopy(part)])
            result["isolated"]=dict(status=prefix["feasible"],issues=prefix["issues"],policy=prefix["motion_type"])
            area.clear()
            full=evaluate([part,*deepcopy(action)])
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            result["failure"]=str(exc)
            continue
        result.update(whole_allowed=bool(full["feasible"]),joint_issues=full["issues"],hits=full["hits"],
                   gaps=[dict(segment=g["segment"],tick=g["first_tick"],reason=g["reason"]) for g in full["gaps"]])
        if set(full["issues"])-{"view_coverage_insufficient"}:continue
        for tr in area:
            if tr["side"]!="right" or tr["link"]!="hand":continue
            first=tr["segment"]==1
            report=intervals.check_segment(ws,ws.visibility,tr["boxes"],tr["margin"],
                  measured=tr["boxes"][0] if first else None,labels=(own,extra,mask),
                  budget=start+172.,approach=first)
            row=dict(segment=tr["segment"],evaluated=report["checked"],size=report["total_intervals"],
                  entirely_evaluated=report["all_intervals"],zero_shadow=report["no_hidden_intersection"],
                  only_pad=report["contact_only_needed"],max_observed_overshoot_mm=report["peak_target_overrun_mm"],
                  affected=report["parts"],count_by_reason={})
            for key in ("other","other_new","target","target_behind","new_self","missing","outside","unverified"):
                row["count_by_reason"][key]=sum(t.get(key,0)>0 for t in report["ticks"])
            result["records"].append(row)
    return dict(note,probes=hypotheses,elapsed_s=monotonic()-start,
                   scope="isolated phase diagnostics do not grant composite approval",authority=False)
