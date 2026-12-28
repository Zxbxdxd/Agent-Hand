"""Compare drift between submitted inputs, measured holds and the next preflight.

A high residual is evidence for choosing a more trackable wrist trajectory,
not a reason to change tracking gains or any hardware stop.
"""
from collections import Counter
import math
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .metrics import E,read,require,tools,locate,archived


def index(tag):
    p=locate(tag)
    report=read(E/"archive"/(tag+".json"))
    require(report["scope_closed"] and report["reverified"] and
            report["sha256"]==read(p/"vault.json")["archive"]["sha256"],"open or unbound")
    archive=archived(p)
    t=tools(p)
    events=[]
    for j,r in enumerate(t):
        if r["skill"]!="move_bimanual":continue
        o=r["output"]
        tr=o.get("tracking") or {}
        points=tr.get("reference_samples") or []
        if not points:continue
        a=dict(request=j+1,frame=t[j-1]["output"]["observation"]["vision"].get("frame_id"),
            status=o.get("execution_status"),obstructed=(tr.get("obstruction") or {}).get("side"),hands={})
        for side in ("left","right"):
            cols=[x for x in points if x["side"]==side]
            if not cols:continue
            def bias(k):
                v=cols[k]
                b=np.array(v["bias"])
                return dict(tick=v["control_tick"],translation_mm=float(np.linalg.norm(b[:3])*1000),
                            rotation_rad=float(np.linalg.norm(b[3:])),rotation_bound=v["rotation_limit"],
                            position_bound=v["position_limit"])
            trend=[]
            for i in range(j,len(t)):
                entry=t[i]
                if i>j and entry["skill"]!="hold":break
                group=(entry["output"].get("tracking") or {}).get(side)
                if group:
                    trend.append(dict(call=i+1,skill=entry["skill"],wall_clock_sim_s=entry["end_s"],
                           wrist_mm=group["mm"],wrist_deg=group["deg"]))
            a["hands"][side]=dict(start=bias(0),end=bias(-1),readouts=trend,
                         joint_hits=sum(bool(c["joint_limit_axes"])for c in cols),
                         effort_hits=sum(bool(c["effort_limit_axes"])for c in cols))
        events.append(a)
    return dict(tag=tag,archive=report["sha256"],outcome=archive["outcome"],events=events)


def build():
    values=[index(p.stem) for p in sorted((E/"archive").glob("h[0-9][0-9].json"))]
    path=E/"checks/tracking-trend.json"
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(scope="submitted_references_and_readouts",policy=False,
             runs=values),indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    return len(values)
if __name__=="__main__":print(build())
