"""Opt-in compute route for a *new* Toolkit catalog. It does not delegate unknown tools."""
from itertools import count
from time import perf_counter_ns

from . import VERSION
from .common import bound, check, clone, digest
from .contract import negotiate, tools
from .service import Service


def catalog(base, required, optional=(), *, installed=None):
    """Host admission. Unchanged input returns unchanged tools for legacy applications."""
    available = tools()
    enabled = set(available) if installed is None else set(installed)
    negotiation = negotiate(required, optional, enabled)
    if negotiation["missing"]:
        return clone(base), negotiation
    public = clone(base)
    for name in sorted((set(required) | set(optional)) & enabled & set(available)):
        check(name not in public, "skill_collision")
        public[name] = available[name]
    return public, dict(negotiation, tool_contract=digest(public))


class ComputePort:
    """The host supplies an existing deadline, fresh state accessor and accounting callback.

    A Toolkit owning physical skills routes only the negotiated names into this port.
    No default transport, observation callback, hidden access or generic RPC forwarding.
    """
    agent_control = True

    def __init__(self, registry, *, base_tools, required, optional=(), installed=None,
                 deadline_ns, remaining_ms, record, current_clock=None):
        public, report = catalog(base_tools, required, optional, installed=installed)
        check(not report["missing"], "unsupported_capability", "unsupported_capability",
              missing=[row["name"] for row in report["missing"]])
        bound(digest(public) == registry.binding.tools, "tool_contract_changed")
        check(callable(remaining_ms) and callable(record) and type(deadline_ns) is int, "budget_owner")
        self._allowed = set(public) - set(base_tools)
        self._public = public
        self._service = Service(registry, enabled=self._allowed, deadline_ns=deadline_ns)
        self._remaining = remaining_ms
        self._record = record
        self._clock = current_clock
        self._sequence = count(1)
        self._contract = report["tool_contract"]

    def api(self):
        return clone(self._public)

    def call(self, name, **kwargs):
        start = perf_counter_ns()
        store = self._service.store
        bound(store.binding.tools == self._contract, "tool_contract_changed")
        if self._clock:
            store.tick(*self._clock())
        stamp = store.binding.key()
        ref = "ah-"+str(next(self._sequence))
        budget = self._remaining()
        result = self._service.call(name, kwargs, request_id=ref, remaining_ms=budget)
        self._record(dict(version=VERSION, request_id=ref, state=stamp, operation=name,
                          arguments_sha256=digest(kwargs), response_sha256=digest(result),
                          status=result["status"], elapsed_ms=(perf_counter_ns()-start)/1e6,
                          remaining_before_ms=budget, motion_authorized=False, dispatch="none"))
        return result
