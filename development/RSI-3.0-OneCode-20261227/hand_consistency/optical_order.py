"""One-shutter optical planning preference. The full preview and recheck remain mandatory."""
import json
from time import monotonic

import numpy as np
from .geometry_projection import limits
from .yaw_family import fit,variations


def cost(row):
    if row["flags"] or row["minimum_m"]<0 or row["wrist_turn_deg"]>=100:
        return (2,len(row["flags"]),-row["minimum_m"],row["wrist_turn_deg"])
    lens=row.get("lens")
    if lens is None:
        return (1,0,0,row["wrist_turn_deg"])
    # These are nominal ray intersections across links, not a probability.
    unresolved=lens["self_shadow"]+lens["other"]+lens["behind"]
    crowd=lens["target_shadow"]+4*unresolved+2000*lens["outside"]
    return (int(lens["outside"]>0),crowd+.45*row["wrist_turn_deg"],
            -min(.018,row["minimum_m"]),row["wrist_turn_deg"])


def rank(engine,host,candidates,scene,path,mount,base,palm,upper,fore,deadline):
    from rsi_oven2.entry_geometry import HandCloud
    from rsi_oven2.visibility import exposure_objects
    from rsi_agent_hand.common import frame
    ws=host.workspace
    obs=scene.binding
    side=obs["side"]
    key=obs["identity"]["object_id"]
    view=ws.visibility
    if (not host.frame or host.frame!=obs["observation_id"] or host.frame!=obs["frame_id"]
            or host.frame!=ws.frame or host.latest.get("stale") is not False
            or host.latest.get("calibration")!="current" or view is None or view.error or
            key not in host.registrations or host.registrations[key]["instance_id"]!=obs["identity"]["instance_id"]):
        raise ValueError("unverified optical ranking context")
    # Sampling only the registered mask. Never infer a label for an unknown pixel.
    if ws.bound_masks is None:
        ws.bound_masks=exposure_objects(host.image.parent,ws,host.registrations)
    target=ws.bound_masks.get(key)
    if not target or target["frame_id"]!=host.frame:
        raise ValueError("candidate mask unavailable")
    original=engine.hands[side]
    cloud=HandCloud(original,ws)
    records=[]
    for c in candidates:
        info=fit(frame(c["squeeze"][-1]),scene.world,path,scene.shoulder_world_m,
                 upper,fore,mount,base,palm)
        info.update(id=c["id"],parent=c["evidence"].get("parent_id"),
                    angle=(c["evidence"].get("orientation") or {}).get("rotation_deg",0.))
        if (not info["flags"] and info["wrist_turn_deg"]<100 and monotonic()<deadline):
            last=c["squeeze"][-1]
            end=scene.world@frame(last)
            cloud_points=cloud.points(original.profile.vector(last["joints_rad"]))
            xyz=cloud_points@end[:3,:3].T+end[:3,3]
            optical=limits(ws,view,xyz,side,target["mask"])
            optical.pop("parts")
            info.update(lens=optical)
        info["cost"]=cost(info)
        records.append(info)
    return records


def extend(engine,host,scene,q,arguments,base,palm,result,budget,angles):
    """One query, same deadline, fixed starts and output capacity."""
    initial=result["candidates"]
    for c in initial:
        engine.verify(c,scene.binding,request=q)
    began=monotonic()
    # A soft sub-budget can defer work. Hard expiry discards the whole request.
    cutoff=began+min(1.35,max(.0,(budget.remaining()-85.)*.001))
    mount=arguments["wrist_T_palm"]
    upper,fore=arguments["upper_m"],arguments["fore_m"]
    path=[np.array(p) for p in arguments["world_object_path"]]
    additional,reason=variations(engine,q,scene,result,angles,path=path,wrist_T_palm=mount,
          upper=upper,fore=fore,base=base,palm=palm,deadline=min(cutoff,began+.72),limit=6)
    full=initial+additional
    metrics=rank(engine,host,full,scene,path,mount,base,palm,upper,fore,cutoff)
    order=sorted(range(len(full)),key=lambda i:metrics[i]["cost"])
    count=min(2,q["budget"]["max_candidates"])
    selected=[full[i] for i in order[:count]]
    ids=[c["id"] for c in selected]
    with (host.out/"orientation.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(dict(frame=host.frame,object=q["object_id"],rank=metrics,offered=ids,
             computed_ms=(monotonic()-began)*1000,reasons=reason,permission=False,capacity=count,deferred=len(order)-len(ids),
             check="nominal_endpoint_only",original_preview=True),allow_nan=False,sort_keys=True)+"\n")
    result.update(candidates=selected,candidate_count=len(ids),orientation_diagnostics=reason,
                  additional_examined=len(additional),**budget.receipt())
    return result
