"""Bound time at first right-hand plan using closed public RPC receipts.

Use the submitted timing and original physics clock. This never sets a
budget or a score. Only the original environment grades timed_accepted.
"""
import json
from statistics import median
from collections import defaultdict
from .metrics import E,read,require,tools,locate,metrics


def timeline(tag):
    p=locate(tag)
    status=read(E/"archive"/(tag+".json"))
    record=metrics(tag)
    require(status["scope_closed"] and status["reverified"] and status["sha256"]==record["archive"],"closed index")
    signed=tools(p)
    progress=[json.loads(s) for s in (p/"progress.jsonl").read_bytes().splitlines()]
    first={}
    breakdown=defaultdict(float)
    current=0.
    for i,(call,rpc) in enumerate(zip(signed,progress,strict=True),1):
        name=call["skill"]
        require(i==rpc["sequence"] and name==rpc["tool"],"invalid order")
        delay=call["end_s"]-call["start_s"]
        # The host rounds displayed wall time to milliseconds. Subtract
        # 0.51 milliseconds from each sample rather than rounding the total.
        hi=max(delay,rpc["wall_s"]-.00051)
        require(hi>=0. and delay>=0.,"invalid duration")
        current+=hi
        breakdown[name]+=hi
        has_grip=any(s.get("right",{}).get("candidate") for s in call["args"].get("segments",[]))
        event=None
        if name=="observe" and i==1:event="first_exposure"
        if name=="generate_grasps" and call["args"]["side"]=="right":event="first_solve"
        if name=="preview_bimanual" and has_grip:event="first_grasp_preview"
        if name=="move_bimanual" and has_grip:event="first_grasp_command"
        if event and event not in first:
            first[event]=dict(sequence=i,services_lower_s=current,breakdown_lower_s=breakdown.copy(),
                             elapsed_sim_s=call["end_s"]-signed[0]["start_s"])
    require(current<=record["full_s"]+.005,"inconsistent host elapsed")
    return dict(tag=tag,scope=record["scope"],program=record["program"],archive=record["archive"],
        full_s=record["full_s"],timed_accepted=record["timed_accepted"],demo_s=record["demo_s"],
        service_floor_s=current,events=first)


def build():
    records=[timeline(p.stem) for p in sorted((E/"archive").glob("h[0-9][0-9].json"))]
    full=[t for t in records if t["scope"]=="complete-oven"]
    selected=[t for t in full if "first_grasp_preview" in t["events"]]
    limit=[float(x["demo_s"]) for x in selected]
    require(len(set(limit))==1 and min(limit)>0.,"unexpected video")
    rows=[(x["events"]["first_grasp_preview"]["services_lower_s"],x["tag"])for x in selected]
    summary=dict(full_attempts=len(full),reached=len(rows),min_s=min(rows)[0],fastest_tag=min(rows)[1],
        median_floor_s=median(x for x,_ in rows),demo_s=limit[0],already_over=sum(t>limit[0] for t,_ in rows))
    data=dict(summary=summary,definition="cumulative sum of max(sim delta, wall_s rounded to ms minus 0.00051); excludes host gaps and startup",
           timing_authority=False,runs=records)
    path=E/"checks/timing-floor.json"
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    return summary


if __name__=="__main__":print(build())
