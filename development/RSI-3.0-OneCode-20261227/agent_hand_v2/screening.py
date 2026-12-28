"""Order an explicit review queue. Never run a preview, hide a failure or select an action."""
from .common import check, digest


def queue(rows, *, slots, profile, intent, spread=True):
    """Hard gates before cost. A diversity round precedes same-family/same-direction repeats.

    Public inputs must have been projected by the host for this binding. A shortened
    queue means deferred work, never a claim that excluded poses are infeasible.
    """
    check(type(slots) is int and 0 <= slots <= 576 and profile and intent, "preview_capacity")
    seen, eligible, failed, missing, shifted, previous, reviewed = {}, [], [], [], [], [], []
    for row in rows:
        cid = row["id"]
        key = digest(row)
        check(seen.setdefault(cid, key) == key and row["intent"] == intent and row["profile"] == profile,
              "incomparable_candidates", "stale_binding")
        if cid in reviewed:
            continue
        reviewed.append(cid)
        if row["hard"] == "fail":
            failed.append(cid)
        elif row["hard"] != "pass":
            missing.append(cid)
        elif row.get("previewed"):
            previous.append(cid)
        elif row.get("requires_shoulder_review"):
            shifted.append(cid)
        else:
            eligible.append(row)
    eligible.sort(key=lambda r: (-r["score"], r["id"]))
    if spread:
        directions = {}
        for row in eligible:
            k = (row["family"], row["entry_axis"])
            directions.setdefault(k, []).append(row)
        ranked = [group[i]["id"] for i in range(max(map(len, directions.values()),default=0))
                  for group in directions.values() if i < len(group)]
    else:
        ranked = [r["id"] for r in eligible]
    return dict(propose_preview=ranked[:slots], deferred=ranked[slots:], local_rejected=failed,
                missing_local_evidence=missing, requires_shoulder_review=shifted, previously_evaluated=previous,
                capacity=slots, attempted_previews=0, full_preview_required=True, motion_authorized=False)
