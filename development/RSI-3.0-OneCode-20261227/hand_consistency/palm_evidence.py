"""Measured end and drift of the first empty bimanual adjustment after arrival.

Kinematics only: public submitted target, exact preflight base and emitted
observations. The final hold is not used as a new object measurement.
"""
import json
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation as R
from .metrics import E,tools,locate,preflights,read,require


def attachment(tag):
    folder=locate(tag)
    summary=read(E/"archive"/(tag+".json"))
    require(summary["reverified"] and summary["scope_closed"],"unsigned receipt")
    history=tools(folder)
    requests=[x for x in preflights(folder)if x.get("operation")=="recheck" and x["call"]>6]
    if not requests:return None
    pre=requests[0]
    index=pre["call"]-1
    event=history[index]
    active=event["args"]["segments"]
    output=event["output"]
    if (len(active)!=1 or not output.get("physical_state_changed") or "right" not in active[0]
        or not active[0]["right"].get("use_measured") or "candidate" in active[0]["right"]):return None
    command=active[0]["right"]
    stamp=pre["frame"]
    B=np.array(pre["base"])[:3,:3]
    H=np.asarray(pre["fk"]["right"])
    R0=R.from_matrix(H[:3,:3])
    target=np.array(command.get("delta_m",[0.]*3))
    angle=np.array(command.get("rotvec",[0.]*3))
    if np.linalg.norm(target)<1.e-8:return None
    final=R.from_rotvec(angle)*R0
    result=[]
    for k in range(index,len(history)):
        if k>index and history[k]["skill"]!="hold":break
        o=history[k]["output"]["observation"]
        now=np.asarray(o["robot"]["hands"]["right"]["fk"])
        movement=now[:3,3]-H[:3,3]
        ori=R.from_matrix(now[:3,:3])
        result.append(dict(call=k+1,time_s=o["robot"]["time_s"],
                 achieved_base_rotvec=(B.T@(ori*R0.inv()).as_rotvec()).tolist(),
                 achieved_base_m=(B.T@movement).tolist(),
                 attitude_error_deg=float(np.degrees((ori*final.inv()).magnitude())),
                 remaining_mm=1000.*float(np.linalg.norm(movement-target)),
                 projection_mm=1000.*float(movement@target/np.linalg.norm(target)),
                 vertical=float(-B[:,2]@now[:3,0])))
    after=result[-1]["call"]
    next_exposure=bool(after<len(history) and history[after]["skill"]=="observe" and
        history[after]["output"].get("observation_id") not in (None,stamp))
    stop=read(folder/"offline-audit.json").get("outcome",{}).get("reason")
    transition=dict(holds=len(result)-1,following_exposure=next_exposure,
        stopped_at_dwell=(not next_exposure and stop in ("unconfirmed_settled_wrist","settled_left_motion_lost",
                     "postgait_wrist_unsettled","incomplete_postgait_convergence","settled_palm_axis_lost")),
        terminal_reason=stop,scope="next tool after real holds, not grasp confirmation")
    return dict(tag=tag,frame=stamp,archive=summary["sha256"],status=output.get("execution_status"),
                dwell=transition,
                targets=list(active[0].keys()),base_rotvec=(B.T@angle).tolist(),base_m=(B.T@target).tolist(),
                samples=result)


def build():
    data=[]
    for path in sorted((E/"archive").glob("h??.json")):
        item=attachment(path.stem)
        if item:data.append(item)
    p=E/"checks/empty-wrist-feedback.json"
    temp=p.with_suffix(".part")
    temp.write_text(json.dumps(dict(source="closed_after_move_and_hold_only",scope="measured_fk",motions=data,
                      pressure_channels=False,authorization=False),indent=2,allow_nan=False)+"\n")
    temp.replace(p)
    return data


if __name__=="__main__":
    for d in build()[-12:]:
        print(d['tag'],d['status'],[round(v["attitude_error_deg"],2) for v in d["samples"]])
