"""Build the offline program-development dashboard from reverified simulation indexes."""
from datetime import datetime,timedelta,timezone
from html import escape
import json
from .metrics import overview,tools,locate,E
from .status import TAGS,TERMS,replace
from . import DEADLINE


def dashboard_data():
    result=overview()
    from .segment_report import build as terminal_report
    terminal_summary=terminal_report()
    terminal=json.loads((E/"checks/terminal-coverage.json").read_bytes())["requests"]
    entries=[]
    mapping={"observe":"感知","register_support_surface":"感知","generate_grasps":"手指规划",
             "preview_bimanual":"全身预演","change_stance":"换站","move_bimanual":"双臂执行","hold":"保持"}
    for row in result["development_log"]:
        tag=row["slot"]
        tool_rows=tools(locate(tag))
        shots=[]
        grasp_calls=[]
        occlusion=[]
        from .wrist_report import make as audit_wrist
        trends=audit_wrist(tag)
        stopped=[]
        for act in trends["actions"]:
            if act["execution"]!="obstructed":continue
            side=act["stopped_side"]
            if side not in ("left","right") or not act["sides"][side].get("referenced"):continue
            last=act["sides"][side]["terminal"]
            stopped.append(dict(call=act["sequence"],side=side,tick=last["tick"],mm=round(last["mm"],2),
                deg=round(last["deg"],2),position=last["position_bound"],rotation=last["rotation_bound"]))
        for seq,t in enumerate(tool_rows,1):
            if t["skill"]!="preview_bimanual":continue
            a=t["output"].get("assessment") or {}
            args=t["args"]
            seg=args.get("segments",[])
            contact=any(r.get("right",{}).get("candidate")for r in seg)
            stmt=dict(call=seq,right_candidate=contact,issues=a.get("issues",[]),
                       feasible=a.get("feasible"),wrist=a.get("wrist_mm"),body=a.get("robot_gap_under_5mm"),
                       margin=a.get("table_link_z_mm"),tilt=a.get("max_tilt_deg"))
            if contact:
                grasp_calls.append(stmt)
                origin=(((a.get("environment")or{}).get("empty_reference")or{}).get("origin_conflict") or {})
                if origin.get("negative_only") is True and origin.get("grasp_permission") is False:
                    occlusion.append(dict(call=seq,link=origin["link"].replace("right_","").replace("_link",""),
                     pixel=origin["pixel"],distance=round(1000*origin["optical_z_m"],2),
                     point=round(1000*origin["point_z_m"],3),interior=round(1000*origin["interior_m"],2),
                     behind=round(1000*(origin["point_z_m"]-origin["optical_z_m"]),3),ms=round(origin["elapsed_ms"],2)))
        for view in row["views"]:
            shots.append(dict(sequence=view["sequence"],frame=view["frame"][:10],
                         range=round(view["right_shoulder_to_cup_m"]*1000,1),
                         drift=round(view.get("post_shutter_fk",{}).get("right",{}).get("mm",0),3)
                          if view.get("post_shutter_fk") else None))
        groups={}
        for k,base in row["per_tool"].items():
            name=mapping.get(k,"其他调用")
            groups[name]=groups.get(name,0)+base["rpc_wall_s"]
        term=row["outcome"].get("reason")
        pairs=[dict(call=x["call"],bound=x["stamp"],feasible=x["recheck_feasible"],execution=x["execution"],
                   drift=round(x.get("measured_change",{}).get("right",{}).get("mm",0.),4))
                 for x in result["paired"] if x["tag"]==tag]
        summary_rows=[]
        for q in terminal:
            if q["run"]!=tag or not q["direct"]:continue
            stage=q["segments"][-1]
            prev=q["segments"][:-1]
            summary_rows.append(dict(call=q["call"],approach=bool(prev) and all(s["covered"]for s in prev),
                     closing=stage["covered"],proof=stage["interval_link_pairs"],hits=len(stage["hits"]),
                     approved=q["whole_approved"],sent=q["submitted"],only=q["only_prior_visibility"]))
        entries.append(dict(slot=tag,run=row["run"],program=row["program"],summary=TAGS.get(tag,"手部候选"),
                     terminal=summary_rows,
                     role=row["solver"],scope=row["scope"],calls=row["calls"],elapsed=round(row["full_s"],3),
                     images=row["frames"],obstructions=stopped,origin=occlusion,payments={k:round(v,3)for k,v in groups.items()},
                     found=bool(row["solves"]),proposed=sum(x["viable"]for x in row["solves"]),
                     preflights=grasp_calls,accepted=row["accepted"],timed=row["timed_accepted"],views=shots,
                     closed=row["stage_gates"]["complete_grasp"],raised=row["independent_lift"] is True,
                     stage=row["stage_accepted"],status=TERMS.get(term,term or "无终态"),pairs=pairs))
    zone=timezone(timedelta(hours=8))
    return dict(timestamp=datetime.now(zone).strftime("%Y-%m-%d %H:%M:%S"),runs=entries[::-1],
         until=datetime.fromtimestamp(DEADLINE,zone).strftime("%Y-%m-%d %H:%M:%S"),
         terminal=terminal_summary,summary={k:v for k,v in result.items()if k not in ("paired","development_log")})


def build():
    from pathlib import Path
    payload=json.dumps(dashboard_data(),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    text=Path(__file__).with_name("panel.html").read_text().replace("DASHBOARD_STATE",payload.replace("<","\\u003c"))
    replace(E/"index.html",text)
    return len(text)


if __name__=="__main__":print(build())
