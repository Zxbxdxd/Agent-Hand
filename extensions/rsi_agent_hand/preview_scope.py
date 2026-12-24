"""Reduce whole-body previews only on explicit request.

The full provider search and its deterministic ordering are unchanged.
Prefer the first executable row that is not marked continuation-infeasible,
exactly the existing stable sort. A requested continuation with no positive
assessment must still be diagnosed. A deferred row is not a rejection.
"""

from .common import require

KEY = "preview_scope"
FAST = "first_ready"
DEFAULT = "all"


def extend(api):
    item = api["prepare_grasp"]
    item["parameters"]["properties"][KEY] = {
        "type": "string",
        "enum": [DEFAULT, FAST],
        "default": DEFAULT,
        "description": "all checks the full ranked set. first_ready checks the ranked prefix until the existing top executable choice is settled. No generation limits or safety checks change. Deferred IDs are unassessed in this call. Request plan_grasp_approach to evaluate another ID. Only for single-grasp preparation.",
    }


def requested(arguments):
    mode = arguments.get(KEY, DEFAULT)
    require(type(mode) is str and mode in (DEFAULT, FAST), "unknown_preview_scope")
    if mode == FAST:
        require(
            not arguments.get("preserve_existing_grasp")
            and arguments.get("intent", "grasp") == "grasp",
            "preview_scope_requires_single_grasp",
        )
    return mode


def resolved(mode, query, row):
    """True iff the unexamined suffix cannot improve the normal recommendation."""
    if (
        mode != FAST
        or row.get("executable") is not True
        or not row.get("grasp_arguments")
    ):
        return False
    state = (row.get("continuation") or {}).get("possible")
    if query.get("continuation") is not None:
        return state is True
    return state is not False


def receipt(mode, candidates, rows):
    require(
        0 <= len(rows) <= len(candidates)
        and all(
            c["id"] == r["candidate_id"]
            for c, r in zip(candidates[: len(rows)], rows, strict=True)
        ),
        "preview_rank_drift",
        "source_mismatch",
    )
    pending = [c["id"] for c in candidates[len(rows) :]]
    return {
        "mode": mode,
        "generated": len(candidates),
        "assessed": len(rows),
        "deferred_candidate_ids": pending,
        "complete_set": not pending,
        "recommendation_rule": "ranked_executable_then_continuation",
        "deferred_status": "not_assessed_by_this_call",
        "deferred_next_skill": "plan_grasp_approach" if pending else None,
    }
