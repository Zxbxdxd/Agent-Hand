"""Post-run correlation of actual closed RPCs and paired planning evidence."""
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from lab.oven_audit import archived
from lab.lift_review import evaluate
from lab.tracking_history import tools
from lab.trial import require,read,sha
from .transport import E
from .precheck import sha as signed


def locate(tag):
    profile=read(Path(__file__).resolve().parent/"variants"/tag/"profile.json")
    return E/"experiments"/f'r3-{profile["slot"]}-{profile["seed"]}'


def preflights(path):
    blob=gzip.decompress((path/"preflights.jsonl.gz").read_bytes())
    manifest=read(path/"vault.json")
    require(hashlib.sha256(blob).hexdigest()==manifest["files"]["job/receipt/preflights.jsonl"],"proof differs")
    return [json.loads(x) for x in blob.splitlines()]


def validate_groups(commands,rows):
    # A single public approach/retract preview can expand to several private
    # trials. Only the first feasible expansion is ever offered. Execution and
    # direct previews still have a unique approval attempt.
    from itertools import groupby
    numbers=[x["call"] for x in rows]
    require(numbers==sorted(numbers) and all(1<=j<=len(commands) for j in numbers),"unordered proof")
    for n,group in groupby(rows,key=lambda x:x["call"]):
        attempts=list(group)
        cmd=commands[n-1]
        if len(attempts)>1:
            require(cmd["skill"]=="preview_bimanual" and
                    cmd["args"].get("clearance_mode") in ("approach","retract") and
                    all(r["operation"]=="preview" for r in attempts) and
                    not any(r["feasible"] for r in attempts[:-1]),"invalid multiple previews")
        if cmd["skill"]=="preview_bimanual":
            out=cmd["output"]
            if out.get("assessment") is not None:
                require(out["assessment"]["feasible"]==attempts[-1]["feasible"],"published preview differs")


def review(tag):
    path=locate(tag)
    doc=archived(path)
    b=read(path/"binding.json")
    commands=tools(path)
    rows=preflights(path)
    require(len(commands)==sum(doc["skill_counts"].values()),"incomplete interaction")
    require(not any(b[k] for k in ("model_api","robot_output","restore","automatic_dispatch","scene_truth")),
            "scope mismatch")
    require(all(sha(path/("review-"+k))==v for k,v in b["review_sources"].items()),"review sources")
    require(sha(path/"review-profile.json")==b["profile_sha256"],"reference profile")
    original=read(path/"release.json")
    policy=original["control"]
    require(policy["owner"]=="Metatron" and policy["body_dofs"]==29 and policy["pd"]=="graph_native"
            and policy["history"]=="submitted" and policy["ik"]=="preview_only"
            and not policy["arm_servo"] and not policy["auxiliary_torque"],"controller integrity")
    witness=[]
    previews={}
    pairs=[]
    counts=Counter()
    seen=set()
    validate_groups(commands,rows)
    for x in rows:
        n=x["call"]
        if x.get("body_samples") is not None:
            require(signed(x["body_samples"])==x["reference_sha256"],"trajectory digest mismatch")
        command=commands[n-1]
        result=command["output"]
        is_pre=x["operation"]=="preview"
        require(command["skill"]==("preview_bimanual" if is_pre else "move_bimanual") and
                not x["controller_written"] and not x["motion_authorized"],"unexpected sidecar")
        counts[x["operation"]]+=1
        for v in x.get("witnesses",[]):
            if v["raw_m"]!=0 or not math.isfinite(v["bound_m"]):
                raise ValueError("invalid witness")
            require(v["certified_lower_m"]<=v["bound_m"] and v["bound_m"]<=v["upper_m"]+1.e-12,
                    "bad bracket")
            reason=("outside" if v["proven_outside"] else "near_disjoint" if v["bounded_positive"]
                    else "original_retained")
            witness.append(dict(call=n,kind=reason,names=v["links"],lower_mm=v["certified_lower_m"]*1000,
                               upper_mm=v["upper_m"]*1000))
        if is_pre:
            if x["feasible"]:
                previews[n]=x
        else:
            previous=previews.get(n-1)
            matches=bool(previous and previous["request_sha256"]==x["request_sha256"] and
                         x["prior"] is not None and x["prior"]["reference"]==previous["reference_sha256"] and
                         x["frame"]==previous["frame"] and x["action"]==previous["action"] and
                         x["prior"]["binding"]==x["request_sha256"] and x["prior"]["call"]==n-1)
            require(n not in seen,"duplicate consumption")
            seen.add(n)
            if not matches:
                require(not x["feasible"] and result.get("physical_state_changed") is not True,
                        "unapproved command")
            wrist_delta={}
            if previous:
                for side in ("left","right"):
                    pose_now,pose_prev=(np.asarray(k["fk"][side]) for k in (x,previous))
                    angle=math.degrees(math.acos(float(np.clip((np.trace(pose_now[:3,:3]@pose_prev[:3,:3].T)-1)/2,-1,1))))
                    wrist_delta[side]=dict(mm=1000*float(np.linalg.norm(pose_now[:3,3]-pose_prev[:3,3])),deg=angle)
            pairs.append(dict(call=n,stamp=matches,recheck_feasible=x["feasible"],
                    measured_change=wrist_delta,frame=x["frame"],action=x["action"],request_sha256=x["request_sha256"],
                    previous_reference=previous.get("reference_sha256") if previous else None,
                    current_reference=x.get("reference_sha256"),
                    preflight_reason=x["issues"],recheck_hit=x.get("first_hit"),
                    separation=x.get("separation"),status=result.get("status"),reason=result.get("reason"),
                    execution=result.get("execution_status"),changed=result.get("physical_state_changed"),
                    dt_s=x["time_s"]-previous["time_s"] if previous else None,
                    peak_dq_rad=float(np.max(np.abs(np.subtract(x["q"],previous["q"])))) if previous else None))
    require(len(pairs)==sum(1 for r in commands if r["skill"]=="move_bimanual"),"missing recheck evidence")
    metrics=evaluate(commands,doc)
    generates=[r["output"] for r in commands if r["skill"]=="generate_grasps"]
    candidates=[c for r in generates for c in r.get("candidates",[])]
    return dict(run=b["run"],program=b["program"],stage=metrics,profile=read(path/"review-profile.json"),
          activation=read(path/"scope-closed.json")["scoped_authorizations"][0]["enabled"],
          goal=b.get("oven_goal","right_lift_hold"),independent_success=doc["task_success"],
          method_success=doc["independent_metrics"].get("method_success"),
          calls=len(commands),counts=counts,dispatches=pairs,public_previews=sum(x["skill"]=="preview_bimanual" for x in commands),
          accepted_rechecks=sum(p["stamp"] and p["recheck_feasible"] for p in pairs),
          unmatched_rechecks=sum(not p["stamp"] or not p["recheck_feasible"] for p in pairs),
          actual_s=doc["elapsed_s"],simulated_s=doc["simulation_s"],candidates=len(candidates),
          viable=sum(c.get("feasible") is True for c in candidates),
          witness_counts=Counter(r["kind"] for r in witness),examples=witness[:10],
          controller=policy,model=original["models"]["putin_oven2"],
          frames=doc["skill_counts"].get("observe"),gpu_idle_on_close=doc["gpu_idle_on_close"],
          archive=read(path/"vault.json")["archive"])
