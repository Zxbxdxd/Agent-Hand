"""Same contract on both sides of the simulation approval boundary.

Inspect only the public measured robot and the planned robot geometry. No
object truth, scores, command execution, exposure or approval issuance.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,
                      separators=(",",":"), default=lambda v:v.tolist()).encode()


def sha(value):
    return hashlib.sha256(encode(value)).hexdigest()


def begin(driver, rows, bindings, preview, snap):
    p=driver.p
    fingerprint=sha(dict(frame=p.frame,actions=p.actions,rows=rows,bindings=bindings))
    ticket=getattr(driver,"_checked_plan",None)
    # Invalidate before any preparation. A rejected attempt cannot be retransmitted.
    driver._checked_plan=None
    for hull in driver.hulls:
        hull.witnesses=[]
        hull.reads=0
    record=dict(version="paired-preflight/2.1",operation="preview" if preview else "recheck",
                call=len(p.commands)+1, frame=p.frame,action=p.actions,
                request_sha256=fingerprint,prior=None if preview else ticket,
                time_s=snap["time_s"],q=snap["q_rad"],base=snap["base_T"],
                fk={s:w["fk"] for s,w in snap["hands"].items()},
                wrist_fk={s:w["wrist_fk"] for s,w in snap["hands"].items()},
                finger_read={s:w["encoder_rad"] for s,w in snap["hands"].items()},
                held_goals=driver.goal,mounts=driver.mount,requested=rows,
                motion_authorized=False,controller_written=False)
    if not preview and (not ticket or ticket["binding"]!=fingerprint or ticket["call"]+1!=record["call"]):
        record.update(feasible=False,issues=["stale_or_mismatched_preview"])
        write(p,record)
        raise ValueError("stale_or_mismatched_preview")
    return record


def write(p,record):
    # This is an append-only sidecar; the unmodified host seals it with its other receipts.
    with (Path(p.out)/"preflights.jsonl").open("ab") as stream:
        stream.write(encode(record)+b"\n")


def report(driver,record,assessment,plans):
    info=assessment.get("environment") or {}
    vis=info.get("visibility") or {}
    trace=[dict(segment=i, label=part[7].get("label"), duration_s=part[7].get("duration"),
                fingers=part[2], selected=part[4], knot_count=len(part[5]),
                trajectory=sha(part[5]),samples=part[7].get("sample_count"),
                robot_gap_mm=part[7].get("robot_gap_under_5mm"),
                edge_height_mm=part[7].get("table_link_z_mm")) for i,part in enumerate(plans)]
    record.update(feasible=bool(assessment["feasible"]),issues=assessment["issues"],
                  separation=assessment.get("wrist_separation"),tilt_margin_deg=assessment.get("tilt_margin_deg"),
                  visibility=vis.get("status"),first_gap=(vis.get("gaps") or [None])[0],
                  first_hit=(info.get("hits") or [None])[0],arm_issues=assessment.get("arm_issues",[])[:8],
                  body_samples=trace, reference_sha256=sha(trace),witnesses=[
                      item for hull in driver.hulls for item in hull.witnesses])
    if record["operation"]=="preview" and record["feasible"] and not assessment["issues"]:
        driver._checked_plan=dict(binding=record["request_sha256"],call=record["call"],
                                  reference=record["reference_sha256"])
    write(driver.p,record)


def failure(driver,record,error):
    if "feasible" not in record:
        record.update(feasible=False,issues=["unsolved"],reason=str(error)[:220])
        write(driver.p,record)
    driver._checked_plan=None
