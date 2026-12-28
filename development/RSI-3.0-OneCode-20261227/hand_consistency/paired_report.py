"""Read-only plan pairing and timing audit across all reverified simulation trials."""
from collections import Counter
import json
from .metrics import E,read,locate,review,require,preflights
from .precheck import sha


def audit_sampling(tag):
    folder=locate(tag)
    status=read(E/"archive"/(tag+".json"))
    details=review(tag)
    require(status["reverified"] and status["scope_closed"] and status["sha256"]==details["archive"]["sha256"],
            "unverified archive")
    strict=bool(read(folder/"review-profile.json").get("matched_sampling"))
    records=preflights(folder)
    pairs=[]
    for k,cur in enumerate(records):
        if cur["operation"]!="recheck":continue
        prev=records[k-1]
        a=prev.get("body_samples") or []
        b=cur.get("body_samples") or []
        stage=next(v for v in details["dispatches"]if v["call"]==cur["call"])
        row=dict(tag=tag,source=status["sha256"],preview=prev["call"],call=cur["call"],
                 requested_sha256=cur["request_sha256"],binding=stage["stamp"],
                 stamp=stage["frame"],strict=strict,recheck=stage["recheck_feasible"],
                 execution=stage["execution"],changed=stage["changed"],reasons=cur.get("issues"),
                 measured_delta=stage.get("measured_change"),
                 preview_counts=[p["knot_count"] for p in a],
                 recheck_counts=[p["knot_count"] for p in b],
                 preview_gap=[p["robot_gap_mm"]for p in a],
                 recheck_gap=[p["robot_gap_mm"]for p in b],
                 first_difference=(cur.get("separation")or{}).get("first_pair"))
        row["same_count"]=bool(a and row["preview_counts"]==row["recheck_counts"])
        row["same_wrist_reference"]=bool(a and len(a)==len(b) and all(
            s.get("trajectory") and s["trajectory"]==t.get("trajectory")
            for s,t in zip(a,b)))
        row["same_robot_seed"]=None
        if prev.get("planning_input") and cur.get("planning_input"):
            row["same_robot_seed"]=bool(prev["planning_input"]["root_and_axes_sha256"]==
                                      cur["planning_input"]["root_and_axes_sha256"])
        if strict:
            earlier=prev.get("sampling")
            later=cur.get("sampling")
            matched=bool(earlier and later and earlier["identity"]==later["expected"]==later["identity"]
                         and earlier["segments"]==later["segments"] and later["matched"] is True
                         and sha(later["segments"])==later["identity"] and row["same_count"])
            row["timing_matches"]=matched
            row["restored_rows"]=[sum(t["restored"] for t in v.get("solver_review",[])[-1:]) for v in (prev,cur)]
            row["profile_sha256"]=later["identity"] if later else None
            if stage["changed"] or stage["recheck_feasible"]:
                require(matched and stage["stamp"],"changed timing was not blocked")
        pairs.append(row)
    return pairs


def build():
    pairs=[]
    for path in sorted((E/"archive").glob("h[0-9][0-9].json")):
        pairs.extend(audit_sampling(path.stem))
    summary={}
    for key,group in (("prior",False),("bound",True)):
        rows=[x for x in pairs if x["strict"]==group]
        summary[key]=dict(n=len(rows),accepted=sum(bool(r["binding"] and r["recheck"])for r in rows),
              same_sample_counts=sum(r["same_count"]for r in rows),
              wrist_reference_identical=sum(r["same_wrist_reference"]for r in rows),
              recorded_seed_pairs=sum(r["same_robot_seed"]is not None for r in rows),
              robot_seed_identical=sum(r["same_robot_seed"]is True for r in rows),
              matched_time_law=sum(bool(r.get("timing_matches")) for r in rows)if group else None,
              execution_completed=sum(r["execution"]=="completed"for r in rows),
              mismatches=[(r["tag"],r["call"])for r in rows if not r["recheck"] or not r["same_count"]])
    out=E/"checks/paired-kinematics.json"
    tmp=out.with_suffix(".part")
    tmp.write_text(json.dumps(dict(summary=summary,pairs=pairs),indent=2,allow_nan=False)+"\n")
    tmp.replace(out)
    return summary
if __name__=="__main__":print(build())
