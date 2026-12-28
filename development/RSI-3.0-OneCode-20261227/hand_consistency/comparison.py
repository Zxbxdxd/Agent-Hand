"""Compare identical requests on measured-state pairs separately from actual executions."""
from collections import Counter
from .transport import E,read


def verify():
    data=read(E/"checks/tight.json")["result"]
    old=read(E/"checks/witness.json")["result"]
    expected=next(r for r in old["probes"] if r["mount"]=="measured" and not r["native"])
    assert expected["results"][0]["first"] and not expected["results"][1]["first"]
    example=expected["results"][0]["witness"][0]
    assert example["raw_mm"]==0 and example["certificate"]["bound_m"]>.005
    rows=data["comparisons"]
    assert len(rows)==36 and all(r["trajectory_agrees"] for r in rows)
    assert all((set(x["original"]["issues"])-{"body_clearance"})==
               (set(x["certified"]["issues"])-{"body_clearance"}) for x in rows)
    sets={}
    for native in (True,False):
        a=[x for x in rows if x["native"] is native]
        scenarios=[x for x in a if x["case"].startswith("8203")]
        status={}
        for which in ("original","certified"):
            ids={k["case"]:k[which]["issues"] for k in scenarios}
            status[which]=dict(rejected=sum("body_clearance" in x[which]["issues"] for x in a),
                 matched=sum(ids["8203-0-"+k]==ids["8203-1-"+k] for k in ("measured","cad","frame","initial")))
        sets["installed_CAD" if native else "reconstructed_CAD"]=status
    return dict(input="published kinematic states", trajectory_checks=len(rows),
                tests_not_live_executions=True,measured_start_controls=sets,
                near_or_overlap_exclusions=sum(len(x) for x in data["negative_controls"]),
                diagnosis=dict(original_source_preflight="m8203", historical_pair_identified=False,
                    reproducible_numeric_instability=True,first_evidence=example),
                historical_rejection_kept=True,geometry_threshold_m=.0005,
                body_control_unchanged=True, motion_authorized=False)

def flexion():
    from statistics import median
    results=[read(E/("checks/h16-"+s+".json"))["result"] for s in ("flexbase","flexion")]
    a,b=results
    assert a["frame"]==b["frame"] and len(a["offers"])==len(b["offers"])==100
    assert [x["rule"]for x in a["offers"]]==[x["rule"]for x in b["offers"]]
    def valid(r):
        return [x for x in r["candidates"] if not x["pose"]["flags"] and x["pose"]["wrist_turn_deg"]<=105]
    def summarize(z):
        rows=z["offers"]
        return dict(any_solution=sum(bool(r["candidates"]) for r in rows),
              offers_with_nominal_solution=sum(bool(valid(r)) for r in rows),
              candidates=sum(len(r["candidates"]) for r in rows),
              nominal=sum(len(valid(r)) for r in rows),
              median_query_ms=median(r["ms"]for r in rows),study_s=z["elapsed_s"],
              timeouts=sum(r["status"]=="budget_exhausted"for r in rows))
    pairs=[(x["rule"],bool(valid(x)),bool(valid(y))) for x,y in zip(a["offers"],b["offers"])]
    classify=lambda old,new:[r for r,s,v in pairs if (s,v)==(old,new)]
    return dict(source="h16",exposure=a["frame"]["frame_id"],query_pairs=100,
          independent_physical_trials=0,scope="single observed pose; supporting arc and wrist heuristic",
          rule_order=["half_span_deg","height_ratio","pad_offset_ratio","orientation_sign","azimuth_offset_deg"],
          under_test="soft elbow geometry; same hard endpoint limits",
          baseline=summarize(a),proposed=summarize(b),
          both=len(classify(True,True)),neither=len(classify(False,False)),
          lost=classify(True,False),added=classify(False,True),arm_preview=False,
          visibility_passed=None,motion_authorized=False)
