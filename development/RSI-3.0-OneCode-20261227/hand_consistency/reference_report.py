"""Attach verified offline wrist differences to their original paired requests."""
import json
from .metrics import E,locate,preflights,read,require


def build():
    rows=[]
    for path in sorted((E/"checks").glob("h??-*-wristpair.json")):
        if path.stat().st_size==0:continue
        tag=path.name[:3]
        root=locate(tag)
        pin=read(E/"archive"/(tag+".json"))
        require(pin["scope_closed"] and pin["reverified"] and
                pin["sha256"]==read(root/"vault.json")["archive"]["sha256"],"open audit")
        report=read(path)
        value=report["result"]
        require(value["physics_steps"]==0 and value["motion_authorized"] is False and
                value["robot_output"] is False and report["scratch_removed"],"invalid study scope")
        found={x["call"]:x for x in preflights(root)}
        a,b=found[value["preview"]],found[value["recheck"]]
        require(a['frame']==b['frame']==value['frame']['frame_id'] and a["call"]+1==b["call"]
                and a["request_sha256"]==b["request_sha256"] and (a["operation"],b["operation"])==("preview","recheck"),
                "unpaired references")
        row=dict(tag=tag,source=path.name,archive=pin["sha256"],sequence=[a["call"],b["call"]],
                 verified=False)
        rows.append(row)
        if not value.get('reconstructed'):continue
        require(value["matched"]==[True,True] and value["same_timing"]is True and
                a["sampling"]["identity"]==b["sampling"]["expected"]==b["sampling"]["identity"],"mismatched timing")
        maximum=angle=0.
        points=0
        for r,x,y in zip(value["segments"],a["body_samples"],b["body_samples"],strict=True):
            require(r["preview_sha"]==x["trajectory"] and r["recheck_sha"]==y["trajectory"],"wrist hash mismatch")
            for hand in ("left","right"):
                v=r[hand]
                require(v["samples"]==x["knot_count"]==y["knot_count"] and v["max_mm"]>=0 and v["max_deg"]>=0,"bad ranges")
                maximum=max(maximum,v["max_mm"]);angle=max(angle,v["max_deg"])
            points+=x["knot_count"]
        row.update(verified=True,max_mm=maximum,max_deg=angle,paired_knots=points)
    good=[r for r in rows if r["verified"]]
    summary=dict(reconstructed=len(good),attempted=len(rows),
               max_mm=max((r["max_mm"]for r in good),default=None),max_deg=max((r["max_deg"]for r in good),default=None))
    out=E/"checks/reference-comparison.json"
    tmp=out.with_suffix(".part")
    tmp.write_text(json.dumps(dict(summary=summary,scope="wrist reference only, not physical tracking",rows=rows),
                    indent=2,allow_nan=False)+"\n")
    tmp.replace(out)
    return summary


if __name__=="__main__":print(build())
