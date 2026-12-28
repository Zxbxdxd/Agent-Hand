"""Use the original continuous stance check for an unsubmitted empty-arm option.

The original public check before any physical step still runs. A declined
motion never enters this function. No new exposure, IK, or execution.
"""
from time import monotonic


def examine(p,q,reference,row):
    from rsi_oven2.transit import signature
    ws=p.workspace
    if (reference.held or reference.mode!="walk" or ws.frame!=p.frame or
        p.latest.get("calibration")!="current" or p.latest.get("stale") is not False
        or row.get("approval") is not False):
        raise ValueError("nonempty or unbound walk")
    fingerprint=signature(reference.markers,reference.rotations,reference.yaw)
    if "continuous" in row:
        if row["continuous"]["sha256"]!=fingerprint or row["continuous"]["frame_id"]!=p.frame:
            raise ValueError("unbound earlier clearance")
        return row["continuous"]["clear"]
    start=monotonic()
    issue=None
    try:
        answer=ws.check_stance(p,q,reference)
        if answer.get("held_clearance")!="not_applicable":
            raise ValueError("unexpected loaded wrist")
    except ValueError as exc:
        issue=str(exc)
        if not (issue.startswith("stance sweep ") and issue.endswith(", preview retract first")):
            raise
    if fingerprint!=signature(reference.markers,reference.rotations,reference.yaw):
        raise ValueError("changed empty-hand preview")
    row.update(continuous=dict(clear=issue is None,declined=issue,frame_id=p.frame,sha256=fingerprint,
           elapsed_ms=1000.*(monotonic()-start),motion_authorized=False,submitted=False))
    return issue is None


def choose(p,q,ranking,report,deadline):
    from rsi_oven2.transit import signature
    # Isolated inside a single invocation with identical observation, measured
    # FK, and empty reference generator. Only negative evidence is reused.
    failed={}
    for (_,idx),reference,proof in sorted(ranking,key=lambda option:option[0]):
        if monotonic()>=deadline:break
        row=report[idx]
        if row["index"]!=idx:raise ValueError("invalid option index")
        if row.get("registered"):continue
        keys=[(p.frame,s,signature(reference.markers[:,i],reference.rotations[:,i]))
              for i,s in ((3,"left"),(4,"right"))]
        prior=next((k for k in keys if k in failed),None)
        if prior and "continuous" not in row:
            row["deferred"]=dict(blocked_side=prior[1],same_side_hash=prior[2],first=failed[prior],
                     frame_id=p.frame,approved=False)
            continue
        if not examine(p,q,reference,row):
            note=row["continuous"].get("declined","")
            for k in keys:
                if note.startswith("stance sweep "+k[1]+" "):failed.setdefault(k,idx)
            continue
        if monotonic()>=deadline:break
        return idx,reference,proof
    raise ValueError("no clear unsubmitted stance")
