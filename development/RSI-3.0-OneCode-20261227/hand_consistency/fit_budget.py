"""Budget the original registered-pose search and validate finished suggestions."""


def until(now,deadline,remaining):
    if not remaining or not now<deadline:raise ValueError("empty search budget")
    weights=[4 if v.get("name")=="local_fit" and v.get("optimize") is True else 1
             for _,v in remaining]
    # Keep the original first look for all registered candidates. Once
    # optimization begins, debit each subsequent search from the residual.
    fraction=weights[0]/sum(weights) if weights[0]>1 else 1./len(weights)
    return min(deadline,now+(deadline-now)*fraction)


def completed(rank,advice):
    valid={(x["candidate"],x["path_sha256"]) for x in rank["evaluations"]
           if x.get("direction")=="local_fit" and x.get("status")=="screened_out"
           and x.get("path_sha256") and x.get("elapsed_s",float("inf"))<=x.get("slice_s",-1.)}
    return [x for x in advice if x.get("motion_authorized") is False and
             x.get("full_preview_required") is True and
             (x["candidate"],x["path_sha256"]) in valid]
