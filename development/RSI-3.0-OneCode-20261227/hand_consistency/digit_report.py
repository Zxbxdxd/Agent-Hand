"""Reconcile digit-aware predictions with original offline paired previews."""
import json
from .metrics import E,locate,tools,read,require


def build():
    rows=[]
    callbacks=[]
    for tag in ("h91","h94","h98","h99","h96","h97"):
        p=locate(tag)
        archive=read(E/"archive"/(tag+".json"))
        original=read(E/f"checks/{tag}-fingergrid.json")
        z=original["result"]
        frames=[s["output"]["observation_id"] for s in tools(p)if s["skill"]=="observe"]
        require(archive["scope_closed"] and archive["reverified"] and
                archive["sha256"]==read(p/"vault.json")["archive"]["sha256"] and
                original["scratch_removed"] and z["frame"]["frame_id"]==frames[3] and
                z["frame"]["fresh_exposures"]==0 and z["physics_steps"]==0 and
                z["motion_authorized"] is False,"not a closed, same-frame comparison")
        path=E/f"checks/{tag}-digitprobe.json"
        if path.exists() and path.stat().st_size:
            result=read(path)["result"]
            require(result["candidate_verified"] is True and result["frame"]["frame_id"]==frames[3]
                 and result["motion_authorized"] is False and not result["physics_steps"]
                 and not result["exposure_calls"] and len(result["callbacks"])==1 and
                 result["callbacks"][0]["command_mismatch_rad"]==0.,"callback mismatch")
            callbacks.append(tag)
        for item in z["ranked"]:
            q=item["new_estimate"]
            raw=item["old_estimate"]
            require(q['samples']==raw['samples']==37 and q["permission"] is False and q["measured_origins"]==1,
                      "unpaired forecast")
            require(isinstance(item['feasible'],bool) and not item.get("error"),"missing paired preview")
            rows.append(dict(tag=tag,index=item["index"],feature=z["options"][item["index"]],
                frame=frames[3],old=raw["clear"],new=q["clear"],actual_preview=item["feasible"],
                old_ms=item["old_ms"],new_ms=item["new_ms"],archive=archive["sha256"]))
    def scores(key):
        return dict(matches=sum(x[key]==x["actual_preview"] for x in rows),
            optimistic=sum(x[key] and not x["actual_preview"] for x in rows),
            omitted=sum(not x[key] and x["actual_preview"]for x in rows),
            mean_estimate_ms=sum(x[key+"_ms"]for x in rows)/len(rows))
    stats=dict(comparisons=len(rows),feasible=sum(x["actual_preview"]for x in rows),
            callback_frames=callbacks,previous=scores("old"),commanded=scores("new"))
    path=E/"checks/digit-comparison.json"
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(meaning="agreement with recomputed full preflight for selected unloaded moves",
                  physical_success=None,automatic_approval=False,original_masks_changed=False,
                  summary=stats,rows=rows),indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    return stats


if __name__=="__main__":print(build())
