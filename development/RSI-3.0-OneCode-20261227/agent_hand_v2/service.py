"""Synchronous pure compute on the Toolkit side, never on a native control thread."""
from __future__ import annotations

from time import perf_counter_ns

from . import VERSION
from .common import Budget, Decline, canonical, check, clone, finite
from .contract import OPERATIONS, tools, validate, validator
from .diagnosis import explain_grasp_failure
from .feedback import inspect_grip, inspect_slip
from .pairs import generate_bimanual_grasps
from .planning import evaluate_grasp
from .proposals import evaluate_release, plan_regrasp, refine_grasp

METHODS = {fn.__name__: fn for fn in (
    evaluate_grasp, inspect_grip, inspect_slip, refine_grasp, plan_regrasp,
    generate_bimanual_grasps, evaluate_release, explain_grasp_failure)}


class Service:
    """A host-owned session. Pass remaining budget from the existing execution ledger."""

    def __init__(self, store, *, enabled=None, deadline_ns=None, clock=perf_counter_ns):
        self.store = store
        self.enabled = frozenset(METHODS if enabled is None else enabled)
        check(self.enabled <= METHODS.keys() == OPERATIONS.keys(), "capability_set")
        self.deadline, self.clock = deadline_ns, clock
        for name in self.enabled:
            validator(name)

    def api(self):
        return {k: spec for k, spec in tools().items() if k in self.enabled}

    def call(self, operation, arguments, *, request_id, remaining_ms):
        # Arguments supplied by a task can neither override the envelope nor add confirmation bits.
        if not isinstance(arguments, dict) or set(arguments) & {"operation", "request_id", "schema"}:
            arguments = {"unexpected_envelope": True}
        return self.compute(dict(arguments, operation=operation, request_id=request_id, schema=VERSION),
                            remaining_ms=remaining_ms)

    def compute(self, request, *, remaining_ms):
        valid_budget = finite(remaining_ms) and 0 <= remaining_ms <= 3_600_000
        budget = Budget(remaining_ms if valid_budget else 0, deadline_ns=self.deadline, clock=self.clock)
        req = request if type(request) is dict else {}
        name = req.get("operation")
        ref = req.get("request_id")
        result = dict(schema=VERSION, request_id=ref if type(ref) is str and len(ref) <= 192 else None,
                      operation=name if type(name) is str and name in METHODS else None,
                      physics_advanced=False, motion_authorized=False, missing=[], unchecked=[])
        try:
            check(valid_budget, "invalid_budget")
            budget.require()
            check(type(name) is str and name in self.enabled, "unsupported_capability", "unsupported_capability")
            validate(req)
            view = self.store.view()
            if self.store.disposition and name != "explain_grasp_failure":
                raise Decline("session_invalidated", "stale_binding")
            budget.require()
            payload = METHODS[name](view, clone(req), budget)
            if budget.remaining() <= 0:
                # Preserve partial screening only. No proposal, ID or positive pass survives an overrun.
                summary = {k: v for k, v in payload.items() if k in (
                    "searched", "unsearched", "full_previews", "failures", "unchecked", "missing")}
                summary.update(search_complete=False)
                result.update(summary, status="budget_exhausted", reason="budget_exhausted")
            else:
                canonical(payload)
                self.store.commit(view)
                result.update(payload, status="completed")
        except Decline as exc:
            result.update(status=exc.status, reason=exc.reason, missing=exc.missing, details=exc.details)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError, RecursionError, ArithmeticError):
            result.update(status="invalid_request", reason="invalid_record_or_value")
        cost = budget.receipt()
        if cost["deadline_exceeded"] and result.get("status") == "completed":
            # A completion may cross the ledger boundary while validating the receipt.
            result = {k: result[k] for k in ("schema","operation","request_id","missing","unchecked")}
            result.update(status="budget_exhausted", reason="budget_exhausted", search_complete=False)
        result.update(cost)
        result["motion_authorized"] = False
        result["physics_advanced"] = False
        return result
