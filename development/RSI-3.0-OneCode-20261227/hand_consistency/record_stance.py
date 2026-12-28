"""Pin the actual walk proposal and measured arm envelopes before the official gate.

This is an evidence-only record for robot markers and archived registrations.
It does not use an inferred pose, issue steps, or claim arrival.
"""
from pathlib import Path
import hashlib
import json
import numpy as np


def record(host,q,ref,*,candidate=False):
    ws=host.workspace
    if ref.held or not host.frame or host.frame!=ws.frame:return
    ws.ik.poses(q)
    boxes=ws.sample(ws.ik.scratch)
    number=len(host.commands)+1
    prefix="unsent-stance" if candidate else "nominal-stance"
    raw={"markers":ref.markers,"rotations":ref.rotations,"yaw":ref.yaw,"initial_boxes":boxes}
    if (raw["markers"].shape!=(ref.n+1,5,3) or raw["rotations"].shape!=(ref.n+1,5,3,3) or
        any(not np.isfinite(v).all() for v in raw.values())):
        raise ValueError("malformed nominal stance")
    identity={k:hashlib.sha256(np.ascontiguousarray(a,dtype="<f8").tobytes()).hexdigest()for k,a in raw.items()}
    amount=sum(v.nbytes for v in raw.values())
    item=dict(frame_id=host.frame,call=number,mode=ref.mode,transfers=int(ref.transfers),
              role="initial_proposal" if candidate else "official_preview",
              ticks=ref.n,sha256=identity,bytes=amount,motion_authorized=False,
              sources="measured_bodies_and_native_references",historical_fk=False)
    if amount<2*1024**2:
        file=Path(host.out)/(prefix+"-%04d.npz"%number)
        with file.open("xb") as out:np.savez(out,**raw)
        item["file"]=file.name
    else:item["deferred"]="volume"
    with (Path(host.out)/(prefix+".jsonl")).open("a",encoding="utf8") as out:
        out.write(json.dumps(item,sort_keys=True,allow_nan=False)+"\n")
