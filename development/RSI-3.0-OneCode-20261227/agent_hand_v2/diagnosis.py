"""Explain only attributable decisions. Missing execution is not failed contact."""
from .common import bound, check, finite

SUGGEST = {
    "not_visible": ["review_viewpoint"], "no_solution": ["review_contact_region", "review_grasp_type"],
    "budget_exhausted": ["prioritize_untried_candidates"], "wrist_limit": ["review_entry_direction"],
    "held_object_conflict": ["check_other_hand_path"], "pair_collision": ["review_pair_spacing"],
    "retreat_blocked": ["review_withdrawal"], "encoder_missing": ["reconcile_measurements"],
    "unknown_dispatch": ["reconcile_delivery"], "protection": ["native_handoff"],
    "obstructed": ["review_tracking", "review_actual_prefix"],
}


def diagnostic(request, raw, ref, budget):
    stage, reason = raw["stage"], raw["reason"]
    idx = raw.get("segment_index")
    check(idx is None or (type(idx) is int and idx >= 0), "invalid_segment")
    value, limit, unit = (raw.get(k) for k in ("measured", "limit", "unit"))
    margin = None
    if finite(value) and finite(limit) and unit:
        if raw.get("direction") == "maximum":
            margin = limit-value
        elif raw.get("direction") == "minimum":
            margin = value-limit
    missing = list(raw.get("missing", []))
    if margin is None:
        missing.append("quantitative_margin_unavailable")
    return dict(stage=stage, reason=reason, source=raw.get("source", "host_receipt"),
                side=raw.get("side", request.get("side")), object_ref=request.get("object_ref"),
                candidate_id=raw.get("candidate_id", request.get("candidate_id")),
                segment_index=idx, original_segment=raw.get("segment_label"),
                tool_sequence=raw.get("tool_sequence"), measured=value, limit=limit, unit=unit,
                margin=margin, evidence_refs=[ref, *raw.get("evidence_refs", [])],
                missing=missing, alternatives=SUGGEST.get(reason, []),
                adjustable=raw.get("adjustable", []), budget_remaining=budget.remaining(),
                raw_code=raw.get("raw_code", reason), obstacle=raw.get("obstacle"))


def explain_grasp_failure(view, req, budget):
    root = view.get("request", req["request_ref"], history=True)
    check(set(req["candidate_refs"]) <= set(root["candidate_refs"]), "unrelated_candidate")
    causes = []
    for signal in root.get("failures", []):
        causes.append(diagnostic(root, signal, req["request_ref"], budget))
    if req["preview_ref"]:
        pr = view.get("preview", req["preview_ref"], history=True)
        bound(pr["candidate_id"] in req["candidate_refs"] and
              pr["evaluated_state"] == root["evaluated_state"] and
              pr["intent_sha256"] == root["intent_sha256"], "preview_binding")
        for row in pr["checks"]:
            if row["status"] != "pass" and row["status"] != "not_applicable":
                causes.append(diagnostic(root, dict(row, stage="preview", candidate_id=pr["candidate_id"]),
                                         req["preview_ref"], budget))
    delivery = "not_observed"
    terminal = None
    prefix = None
    raw_code = None
    locked = False
    if req["execution_ref"]:
        x = view.get("execution", req["execution_ref"], history=True)
        bound(x["request_ref"] == req["request_ref"] and x["preview_ref"] == req["preview_ref"],
              "request_execution_mismatch")
        delivery, prefix = x["dispatch"], x.get("completed_prefix")
        terminal = x.get("terminal_known")
        raw_code = x.get("raw_code")
        locked = (delivery == "unknown" or terminal is not True or x.get("protected") or
                  x.get("control") is not True)
        if locked or x.get("status") != "completed":
            reason = ("protection" if x.get("protected") else "unknown_dispatch" if delivery == "unknown"
                      else "control_lost" if x.get("control") is not True else "state_unknown"
                      if terminal is not True else x.get("reason", "obstructed"))
            causes.append(diagnostic(root, dict(stage="execution", reason=reason, source="adapter",
                          raw_code=raw_code, segment_index=x.get("blocked_index"),
                          tool_sequence=x.get("tool_sequence"), missing=x.get("missing", [])),
                          req["execution_ref"], budget))
    order = ("entry", "observation", "search", "geometry", "preview", "execution", "verification")
    causes.sort(key=lambda c: (order.index(c["stage"]) if c["stage"] in order else len(order),
                               c["segment_index"] if c["segment_index"] is not None else 10**8))
    return dict(first_failure=causes[0] if causes else None, failures=causes,
                solver_called=root.get("solver_called"), dispatch=delivery, completed_prefix=prefix,
                terminal_known=terminal, raw_code=raw_code, locked=bool(locked), automatic_retry=False,
                alternatives=[] if locked else [k for k in root.get("alternatives", [])
                                                if k in root["candidate_refs"] and k not in req["candidate_refs"]],
                unchecked=root.get("unsearched", []),
                missing=["execution_receipt"] if not req["execution_ref"] else [])
