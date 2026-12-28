"""Cross-check actuator feedback against the specific submitted reference, after closure.

No averaging of object observations. No cached trajectory is a suggestion
for a subsequent physical request. Report a failed path only up to its
last submitted control tick.
"""
from __future__ import annotations
from collections import Counter
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .metrics import E,tools,read,locate,archived,require


def review(rows,side,base):
    series=[s for s in rows if s["side"]==side]
    if not series:return dict(referenced=False)
    ticks=[s["control_tick"]for s in series]
    require(all(y==x+1 for x,y in zip(ticks,ticks[1:])),"nonconsecutive feedback")
    times=np.array([s["pre_fk_s"]for s in series])
    require(np.isfinite(times).all() and np.all(np.diff(times)>0.),"timing")
    goal=np.array([s["world_T_goal"]for s in series])
    actual=np.array([s["world_T_fk"]for s in series])
    require(goal.shape==actual.shape==(len(series),4,4) and np.isfinite(actual-goal).all(),"invalid geometry")
    err=1000.*(goal[:,:3,3]-actual[:,:3,3])@base[:3,:3]
    ori=goal[:,:3,:3]@actual[:,:3,:3].swapaxes(-1,-2)
    turns=Rotation.from_matrix(ori).as_rotvec(degrees=True)@base[:3,:3]
    distance=np.linalg.norm(err,axis=1)
    angle=np.linalg.norm(turns,axis=1)
    def describe(index):
        row=series[index]
        return dict(tick=int(ticks[index]),s=float(times[index]-times[0]),segment=row["segment"],
                   mm=distance[index],deg=angle[index],position_error_base_mm=err[index].tolist(),
                   rotation_vector_base_deg=turns[index].tolist(),
                   position_bound=row["position_limit"],rotation_bound=row["rotation_limit"])
    def bounds(field):
        selected=[i for i,item in enumerate(series) if item[field] is True]
        runs=[];prior=None
        for i in selected:
            if prior is None or prior+1!=i:runs.append([ticks[i],ticks[i]])
            else:runs[-1][-1]=ticks[i]
            prior=i
        return dict(first=describe(selected[0]) if selected else None,intervals=runs,ticks=len(selected))
    return dict(referenced=True,ticks=len(series),terminal=describe(-1),
            peak_position=describe(int(np.argmax(distance))),peak_orientation=describe(int(np.argmax(angle))),
            position=bounds("position_limit"),rotation=bounds("rotation_limit"),
            effort_limited=dict(Counter(i for s in series for i in s["effort_limit_axes"])),
            joint_limited=dict(Counter(i for s in series for i in s["joint_limit_axes"])))


def make(tag):
    path=locate(tag)
    vault=read(E/"archive"/(tag+".json"))
    require(vault["reverified"] and vault["scope_closed"] and vault["sha256"]==read(path/"vault.json")["archive"]["sha256"],"archive")
    audit=archived(path)
    commands=tools(path)
    result=[]
    for k,call in enumerate(commands):
        if call["skill"]!="move_bimanual" or k==0:continue
        o=call["output"]
        tracking=o.get("tracking") or {}
        evidence=tracking.get("reference_samples") or []
        if not evidence:continue
        prior=commands[k-1]
        require(prior["skill"]=="preview_bimanual" and prior["output"]["assessment"]["feasible"],"unpaired")
        base=np.asarray(prior["output"]["observation"]["robot"]["base_T"])
        item=dict(sequence=k+1,execution=o.get("execution_status"),stop_reason=(tracking.get("obstruction") or {}).get("reason"),
                 prefix=tracking.get("prefix_evidence"),stopped_side=(tracking.get("obstruction") or {}).get("side"),
                 sides={s:review(evidence,s,base)for s in ("left","right")})
        result.append(item)
    return dict(tag=tag,source="command_vs_encoder_fk",scope="submitted_samples_only",
                method="reference residual in the measured base immediately before execution",
                signed_archive=vault["sha256"],actions=result,motion_authorized=False)


if __name__=="__main__":
    for index in sorted((E/"archive").glob("h[0-9][0-9].json")):
        tag=index.stem
        p=E/"checks"/(tag+"-tracking.json")
        report=make(tag)
        data=json.dumps(report,indent=2,allow_nan=False,ensure_ascii=False)+"\n"
        if p.exists():require(p.read_text()==data,"public evidence drift")
        else:
            with p.open("x") as out:out.write(data)
        if len(report["actions"])<2:continue
        q=report["actions"][-1]
        x=q["sides"]["right"]
        if x["referenced"]:
            print(tag,q["execution"],x["ticks"],round(x["terminal"]["mm"],1),round(x["terminal"]["deg"],1),
                 x["rotation"]["ticks"],x["position"]["ticks"])
