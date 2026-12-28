"""Separate a negative optical preflight from a measured grasp and terminal score."""
from .metrics import E,read,require,tools,locate
from collections import Counter
import json


def summarize(sequence):
    first=Counter()
    sums=Counter()
    for row in sequence:
        if row["required"]:sums["required"]+=1
        if row["submitted"]:sums["grasp_requests"]+=1
        if row["blocked"]:sums["view_blocked"]+=1
        if row["only"]:sums["only_view"]+=1
        if row["witness"]:sums["interior_evidence"]+=1
        first[row["first_gap"]]+=1
    return dict(previews=len(sequence),classifications=dict(first),**sums)


def build():
    rows=[]
    for pin in sorted((E/"archive").glob("h??.json")):
        meta=read(pin)
        tag=pin.stem
        folder=locate(tag)
        require(meta["scope_closed"] and meta["reverified"] and
            meta["sha256"]==read(folder/"vault.json")["archive"]["sha256"],"archive index")
        log=tools(folder)
        profile=read(folder/"review-profile.json")
        for k,r in enumerate(log):
            if r["skill"]!="preview_bimanual":continue
            ids={part.get("right",{}).get("candidate") for part in r["args"]["segments"]}- {None}
            if not ids:continue
            a=r["output"].get("assessment") or {}
            e=a.get("environment") or {}
            v=e.get("visibility") or {}
            gaps=[x for x in v.get("gaps",[]) if x.get("side")=="right"]
            initial=next((g["reason"]for g in gaps if g["segment"]==1 and g["first_tick"]==1),None)
            if initial is None:initial="later_gap" if gaps else "none_or_unknown"
            witness=(e.get("empty_reference")or{}).get("origin_conflict")
            sent=bool(k+1<len(log) and log[k+1]["skill"]=="move_bimanual"
                 and any(q.get("right",{}).get("candidate")in ids for q in log[k+1]["args"]["segments"]))
            issues=a.get("issues",[])
            rows.append(dict(tag=tag,call=k+1,frame=e.get("frame_id"),scope=profile["scope"],
                      candidate_ids=sorted(ids),first_gap=initial,submitted=sent,
                      required=v.get("required") is True,raw=[dict(side=g["side"],segment=g["segment"],
                          first=g["first_tick"],issue=g["reason"],lens=g.get("lens")) for g in gaps],
                      issues=issues,only=issues==["view_coverage_insufficient"],
                      blocked="view_coverage_insufficient" in issues,witness=witness))
    summary=dict(all=summarize(rows),complete_oven=summarize([r for r in rows if r["scope"]=="complete-oven"]))
    out=E/"checks/approach-review.json"
    tmp=out.with_suffix(".part")
    tmp.write_text(json.dumps(dict(summary=summary,criterion="public preflight status, not physics result",
                        preflights=rows),indent=2,allow_nan=False)+"\n")
    tmp.replace(out)
    return summary


if __name__=="__main__":print(build())
