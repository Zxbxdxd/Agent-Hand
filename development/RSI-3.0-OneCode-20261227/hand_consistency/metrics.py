"""Read-only cross-correlation of signed decisions, motion receipts, and independent results."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from agent_hand_v2.review.solver import arms
from .audit import E,archived,locate,preflights,review,tools,read,require
from .transport import T


def metrics(tag):
    path=locate(tag)
    receipt=review(tag)
    archive=archived(path)
    progress=[json.loads(row) for row in (path/"progress.jsonl").read_bytes().splitlines()]
    t=tools(path)
    require(len(t)==len(progress),"incomplete metrics output")
    stamps=preflights(path)
    profile=read(path/"review-profile.json")
    per_tool=defaultdict(lambda:dict(calls=0,sim_s=0.,rpc_wall_s=0.,accounted_min_s=0.))
    final=[]
    arrivals=[]
    solves=[]
    risk=Counter()
    for j,(cmd,trace) in enumerate(zip(t,progress),1):
        name=cmd["skill"]
        require(name==trace['tool'] and trace['sequence']==j,"changed sequence")
        wall=float(trace["wall_s"])
        sim=float(cmd["end_s"])-float(cmd["start_s"])
        require(math.isfinite(wall+sim) and wall>=0 and sim>=0,"nonmonotonic clock")
        row=per_tool[name]
        row["calls"]+=1
        row["sim_s"]+=sim
        row["rpc_wall_s"]+=wall
        row["accounted_min_s"]+=max(sim,wall)
        out=cmd['output']
        if name=="change_stance" or name=="move_bimanual":
            tracking=out.get("tracking") or {}
            cause=tracking.get("obstruction") or {}
            proof=out.get("transit_input") or {}
            stage=dict(sequence=j,tool=name,status=out.get("status"),execution=out.get("execution_status"),
                reason=out.get("reason") or cause.get("reason"),changed=out.get("physical_state_changed"),
                completed_segments=out.get("completed_segments"),side=cause.get("side"),
                remaining_mm=cause.get("remaining_mm"),remaining_deg=cause.get("remaining_deg"),
                waypoint=proof.get("waypoint"),route_index=proof.get("route_index"),
                alternatives_examined=proof.get("examined"))
            final.append(stage)
        if name=="observe":
            obs=out["observation"]
            item=(obs.get("vision",{}).get("registered") or {}).get("cup") or {}
            if not (item and item.get("frame_id")==out.get("observation_id") and
                    item["source"]=="sam3_wapr_rgbd" and item["calibration"]=="current"
                    and not obs["vision"]["stale"]):
                continue
            base=np.array(obs["robot"]["base_T"])
            position=np.array(item["world_T_object"])[:3,3]
            sites=arms(obs,read(T/"analysis/resumed-20261227/robot-only.json"),read(T/"examples/oven-static-axes.json"))
            prev=t[j-2]["output"]["observation"]["robot"] if j>1 else None
            travel={}
            if prev and abs(prev["time_s"]-item["frame_time_s"])<1.e-6:
                for side in ("left","right"):
                    now,old=(np.array(k["hands"][side]["fk"]) for k in (obs["robot"],prev))
                    rot=Rotation.from_matrix(now[:3,:3]@old[:3,:3].T).magnitude()
                    travel[side]=dict(mm=1000*float(np.linalg.norm(now[:3,3]-old[:3,3])),
                              deg=float(np.degrees(rot)))
            arrivals.append(dict(sequence=j,frame=item["frame_id"],post_shutter_fk=travel,local_m=(base[:3,:3].T@(position-base[:3,3])).tolist(),
                        right_shoulder_to_cup_m=float(np.linalg.norm(position-sites["right"]))))
        if name=="preview_bimanual":
            a=out.get("assessment") or {}
            for q in a.get("issues",[]):risk[q]+=1
        if name=="generate_grasps":
            prior=t[j-2]["output"]["observation"]["robot"]["hands"][cmd["args"]["side"]]["fk"]
            rotations=[]
            for c in out.get("candidates",[]):
                if c.get("feasible") is True:
                    goal=Rotation.from_quat(c["pose"]["xyzw"])
                    change=goal*Rotation.from_matrix(np.array(prior)[:3,:3]).inv()
                    rotations.append(float(np.degrees(change.magnitude())))
            solves.append(dict(sequence=j,frame=out.get("frame_id"),side=cmd["args"]["side"],ms=out.get("solve_ms"),
                    candidates=len(out.get("candidates",[])),viable=len(rotations),
                    min_wrist_turn_deg=min(rotations,default=None)))
    names=("body_references_equal","submitted_history_equal","complete_trace","motor_steps","packets_committed",
           "first_substeps_checked","fault")
    a=archive["independent_metrics"]
    signature=read(path/"release.json")
    return dict(run=receipt["run"],slot=tag,scope=profile["scope"],program=receipt["program"],
         accepted=archive["accepted"],task_success=archive["task_success"],method_success=a.get("method_success"),
         independent_lift=receipt["stage"]["independent_lift"],stage_accepted=receipt["stage"]["stage_accepted"],
         timed_accepted=archive["timed_accepted"],simulation_s=archive['simulation_s'],
         full_s=archive["elapsed_s"],demo_s=signature["demo"]["putin_oven2"]["time"],
         demo_scope="whole_oven_only",per_tool=dict(per_tool),calls=len(t),frames=receipt["frames"],
         first_difference=next((i for i in final if i["reason"]),None),actions=final,views=arrivals,solves=solves,
         issues=risk,protect={k:archive["native"][k] for k in names},tilt_ok=archive["tilt"]["within_limit"],
         paired_passed=receipt["accepted_rechecks"],paired_failed=receipt["unmatched_rechecks"],
         solver=profile["provider"],outcome=archive["outcome"],archive=receipt["archive"]["sha256"],
         empty_on_close=receipt["gpu_idle_on_close"])

def overview():
    """Rebuild a public summary from finished trials only. Fail on inconsistent evidence."""
    rows=[]
    rechecks=[]
    for state in sorted((E/"archive").glob("h[0-9][0-9].json")):
        tag=state.stem
        manifest=read(state)
        info=metrics(tag)
        require(manifest["sha256"]==info["archive"] and manifest["scope_closed"] and manifest["reverified"],
                "no durable evidence")
        info["cleaned_bytes"]=sum(manifest["removed_bytes"].values())
        info["verified_files"]=manifest["files"]
        info["stage_gates"]=review(tag)["stage"]["gates"]
        rows.append(info)
        rechecks.extend(dict(tag=tag,**p) for p in review(tag)["dispatches"])
    full=[r for r in rows if r["scope"]=="complete-oven"]
    complete=[r for r in full if r["accepted"] is True and r["method_success"] is True and r["task_success"] is True]
    passed=[p for p in rechecks if p["stamp"] and p["recheck_feasible"]]
    from . import DEADLINE
    current=[r for r in rows if read(locate(r["slot"])/"binding.json")["simulation_request"]["expires_utc"]==DEADLINE]
    tags={r["slot"] for r in current}
    scope=dict(until_utc=DEADLINE,total=len(current),
               whole=sum(r["scope"]=="complete-oven" for r in current),
               right_lift=sum(r["scope"]=="right-lift" for r in current),
               prior=[r["slot"] for r in rows if r["slot"] not in tags],
               cleanup_bytes=sum(r["cleaned_bytes"]for r in current),
               members=sum(r["verified_files"]for r in current))
    return dict(kind="independently-archived-development-simulations",promotion=False,authorization_window=scope,
            simulations=len(rows),whole_oven_attempts=len(full),whole_oven_accepted=len(complete),
            timed_oven=sum(r["timed_accepted"] is True for r in complete),
            lift_stage_approved=[r["slot"] for r in rows if r["stage_accepted"]],
            grasp_completed=[r["slot"] for r in rows if r["stage_gates"]["complete_grasp"]],
            rechecked=len(rechecks),rechecked_and_allowed=len(passed),
            execution_complete=sum(p["execution"]=="completed" for p in passed),
            execution_obstructed=sum(p["execution"]=="obstructed" for p in passed),
            paired=rechecks,development_log=rows,
            removed_bytes=sum(x["cleaned_bytes"] for x in rows),verified_members=sum(x["verified_files"] for x in rows))


if __name__=="__main__":
    print(json.dumps(overview(),ensure_ascii=False,allow_nan=False,indent=2))
