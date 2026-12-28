"""Toolkit-side comparison and one-use binding. No command, token issuance or execution endpoint."""
from __future__ import annotations

from threading import Lock

from rsi3_harness import (classify_outcome, explain_preview, inspect_contact, inspect_visibility,
                          rank_entries, summarize_tracking)
from rsi3_harness.arm_clearance_hint import arm_clearance_hint
from rsi3_harness.diagnostics import effective_plan

from . import SIDES
from .candidates import preview_input
from .common import bound, check, clone, digest, evidence, finite

BASE = ("approach", "hand_path", "contact", "arms", "body", "self_collision", "environment",
        "support_geometry", "visibility")
DOMAINS = set((*BASE, "other_hand", "held_object", "release", "withdraw", "joint_pair",
               "support", "opening", "transfer", "wrist", "orientation", "object_sweep"))


def intent_digest(req):
    return digest({k: v for k, v in req.items() if k not in ("request_id", "schema")})


def bundle(view, request):
    constraints = request["constraints"]
    path = preview_input(view, request["candidate_id"],
                         forbidden_contacts=constraints.get("forbidden_contacts"),
                         preserved_contacts=constraints.get("preserved_contacts"))
    return dict(path, intent_sha256=intent_digest(request),
                continuation=clone(request["continuation"]), constraints=clone(constraints))


def preview_key(view, request):
    return "preview-" + digest([view.binding.key(), intent_digest(request)])


def check_row(domain, status, *, side, source, segment, reason=None, measured=None, limit=None,
              unit=None, direction=None, evidence_refs=(), **context):
    check(domain in DOMAINS and status in ("pass", "fail", "unknown", "not_applicable")
          and side in (*SIDES, "both") and source and type(segment) is int and segment >= 0,
          "invalid_preview_check")
    if status != "pass":
        check(reason, "reason_required")
    margin = None
    if measured is not None or limit is not None:
        check(finite(measured) and finite(limit) and direction in ("minimum", "maximum") and unit,
              "missing_measurement_unit_or_bound")
        margin = (measured-limit if direction == "minimum" else limit-measured)
        check(not (status == "pass" and margin < 0), "contradictory_pass")
    check(set(context) <= {"obstacle", "at_rotation_rad", "interval", "adjustable", "tick", "link",
                           "raw_code", "segment_label", "axis", "at_time_s"}, "unknown_check_metadata")
    return dict(domain=domain, status=status, side=side, source=source, segment_index=segment,
                reason=reason, measured=measured, limit=limit, unit=unit, margin=margin,
                direction=direction, evidence_refs=list(evidence_refs), **context)


def _validated(row, n):
    data = clone(row)
    margin = data.pop("margin", None)
    item = check_row(segment=data.pop("segment_index"), **data)
    check(item["segment_index"] < n, "segment_index")
    if margin is not None:
        check(item["margin"] == margin, "inconsistent_margin")
    return item


def record_preview(store, request, report):
    """Ingest a signed-in-context, host-owned assessment, never a task parameter."""
    view = store.view()
    plan = bundle(view, request)
    bound(report["evaluated_state"] == view.binding.key() and
          report["candidate_id"] == plan["candidate_id"] and
          report["intent_sha256"] == plan["intent_sha256"] and
          report["trajectory_digest"] == plan["trajectory_digest"], "preview_binding")
    evidence(report["evidence_refs"], "missing_preview_provenance")
    rows = [_validated(r, len(request["continuation"])) for r in report["checks"]]
    evidence(rows, "body_unchecked")
    key = preview_key(view, request)
    store.publish("preview", key, dict(checks=rows, evidence_refs=report["evidence_refs"],
                  trajectory_digest=plan["trajectory_digest"], evaluated_state=view.binding.key(),
                  candidate_id=plan["candidate_id"], intent_sha256=plan["intent_sha256"]),
                  expected=view.binding)
    return key


class ConsumptionGuard:
    """Host-side, in-memory guard over an already approved original plan.

    No plan is created. A true comparison reserves one attempt, not a physical success.
    Session loss discards the guard. A re-issued host approval must have a fresh identity.
    """

    def __init__(self):
        self._lock = Lock()
        self._current = None
        self._retired = set()
        self._seen_plans = set()

    def replace(self, binding, candidate_ids, args, reply, approval_ref):
        with self._lock:
            self._current = None
            check(approval_ref and approval_ref not in self._retired, "approval_reused", "stale_binding")
            self._retired.add(approval_ref)
            check(reply.get("completed") is True and reply.get("status") == "completed"
                  and (reply.get("assessment") or {}).get("feasible") is True
                  and not any(reply.get(k) for k in ("stop_run", "error", "physical_state_unknown",
                                                       "protection_triggered", "physical_lock")),
                  "preview_not_approved")
            if "segments" in args:
                check(set(args) <= {"segments", "clearance_mode"} and
                      args.get("clearance_mode", "direct") in ("direct", "approach", "retract")
                      and args["segments"], "segment_protocol")
            else:
                check(args == {"observation_id": binding.observation}, "chair_protocol")
            actual = effective_plan(args, reply)
            evidence(actual, "missing_expanded_path_or_plan")
            if "plan_id" in actual:
                check(actual["plan_id"] not in self._seen_plans, "plan_id_reused", "stale_binding")
                self._seen_plans.add(actual["plan_id"])
            else:
                chosen = {hand["candidate"] for segment in actual["segments"] for side in SIDES
                          if (hand := segment.get(side)) and "candidate" in hand}
                bound(chosen <= set(candidate_ids), "expanded_candidate_changed")
            self._current = digest([binding.key(), candidate_ids, actual, approval_ref])

    def invalidate(self):
        with self._lock:
            self._current = None

    def compare_once(self, binding, candidate_ids, move_args, approval_ref, *, permission, control):
        with self._lock:
            current, self._current = self._current, None
            return (current is not None and permission is True and control is True and
                    current == digest([binding.key(), candidate_ids, move_args, approval_ref]))


def projection(args, reply, observation, *, execution=None, tracking=None):
    """Preserve the Harness verdict and the original distinction between preview and execution."""
    diagnostic = explain_preview(args, reply, observation)
    result = dict(diagnostic=diagnostic, motion_authorized=False,
                  compared_args_sha256=digest(args), original_reply_sha256=digest(reply))
    if execution is not None:
        result["disposition"] = classify_outcome(execution, observation)
    if tracking is not None:
        result["tracking"] = summarize_tracking(*tracking)
    return result


def screen_geometry(*, visibility=None, contact=None, entries=None, arms=None):
    """Pass only verified in-process host arguments, never data handles from a program."""
    out = {"motion_authorized": False}
    for key, inputs, method in (("visibility", visibility, inspect_visibility),
                                ("contact", contact, inspect_contact), ("entries", entries, rank_entries),
                                ("arms", arms, arm_clearance_hint)):
        if inputs is not None:
            out[key] = method(**inputs)
    return out
