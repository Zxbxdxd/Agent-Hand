"""Separate verified nominal coverage, preflight admission and measured outcomes."""
from collections import Counter
import json
from .metrics import E,read,require,tools,locate


def classify(answer,number,stage):
    env=answer.get("environment",{})
    v=env.get("visibility",{})
    gaps=[x for x in v.get("gaps",[])if x.get("side")=="right" and x.get("segment")==number]
    proof=[x for x in env.get("inspection",[])if x.get("stage")=="optical_bound" and
            x.get("segment")==number and x.get("side")=="right"]
    data=proof[0].get("certificate")or{} if len(proof)==1 else {}
    complete=bool(data.get("certified")is True and 0<data.get("checked",0)==data.get("total")
        and data.get("motion_authorized")is False and proof[0].get("frame_id")==env.get("frame_id")
        and data.get("unknown_is_obstacle")is True and data.get("candidate_exemption")is False)
    ok=bool(v.get("required")is True and "right"in v.get("hands",[]) and
            v.get("status") in ("covered","unverified") and env.get("stale")is False and env.get("checked")is True
            and env.get("frame_id") and not gaps and (not proof or complete))
    return dict(index=number,stage=stage,covered=ok,proof=complete,interval_link_pairs=data.get("total") if complete else 0,
        original_gap_reason=(proof[0]["broad"].get("reason")if proof else None),
        first_unresolved=gaps[0]if gaps else None,refinement_reason=data.get("reason"),
        hits=[x for x in env.get("hits",[])if x.get("segment")==number])


def build():
    cases=[]
    for mark in sorted((E/"archive").glob("h??.json")):
        tag=mark.stem
        root=locate(tag)
        meta=read(mark)
        require(meta['reverified'] and meta['scope_closed'] and
            meta['sha256']==read(root/"vault.json")["archive"]["sha256"],"unverified archive")
        if read(root/"review-profile.json")["scope"]!="complete-oven":continue
        history=tools(root)
        for i,item in enumerate(history):
            if item["skill"]!="preview_bimanual":continue
            plan=item["args"]["segments"]
            hand=plan[-1].get("right",{})
            key=hand.get("candidate")
            if not key or hand.get("stage")!="squeeze":continue
            output=item["output"]
            a=output.get("assessment")or{}
            env=a.get("environment")or{}
            stages=[classify(a,j,row.get("right",{}).get("stage","other")) for j,row in enumerate(plan,1)]
            direct=item["args"].get("clearance_mode","direct")=="direct"
            closure=stages[-1]
            whole=bool(direct and a.get("feasible")is True and not a.get("issues")
                       and not env.get("hits") and all(x["covered"] for x in stages))
            next_request=history[i+1]if i+1<len(history)else{}
            submitted=bool(next_request.get("skill")=="move_bimanual"
                and any(s.get("right",{}).get("candidate")==key for s in next_request["args"]["segments"]))
            cases.append(dict(run=tag,call=i+1,frame=env.get("frame_id"),archive=meta["sha256"],
              candidate=key,direct=direct,all_issues=a.get("issues"),segments=stages,submitted=submitted,
              whole_approved=whole,closure_covered=direct and closure["covered"],
              closure_refined=direct and closure["proof"] and closure["covered"],
              closure_covered_without_hits=direct and closure["covered"] and not closure["hits"],
              only_prior_visibility=direct and closure["covered"] and
                    a.get("issues")==["view_coverage_insufficient"] and not env.get("hits")
                    and any(s["first_unresolved"] for s in stages[:-1])))
    sums={k:sum(bool(r[k])for r in cases)for k in ("direct","closure_covered","closure_refined",
                        "closure_covered_without_hits","only_prior_visibility","whole_approved","submitted")}
    sums["last_stage_squeeze"]=len(cases)
    sums["only_prior_tags"]=sorted(set(r["run"]for r in cases if r["only_prior_visibility"]))
    path=E/"checks/terminal-coverage.json"
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(summary=sums,requests=cases,
       scope="complete-oven nominal direct preflight only; no physical contact or success implied"),
       indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    return sums


if __name__=="__main__":print(build())
