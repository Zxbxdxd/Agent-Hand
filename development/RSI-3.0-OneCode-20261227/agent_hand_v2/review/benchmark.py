"""Descriptive, isolated timing of validated compute calls. Not a task or controller clock."""
from collections import Counter
import platform
from time import perf_counter_ns

from ..common import check, digest
from ..service import Service
from .history import percentile


def cases(hands):
    from ..tests import fixtures as f
    from ..tests.test_proposals import weak, release_case, failure_case
    from ..tests.test_planning import chair_case, door_case
    f.HANDS = hands
    f.profile.cache_clear()
    s, obj, before, held = f.holding()
    grip = f.request("inspect_grip", object_ref=obj, side="right", feedback_ref="right-window-1",
                     baseline_ref="right-rules")
    slip = f.request("inspect_slip", object_ref=obj, side="right", grasp_epoch="right-grip",
                     evidence_refs=[before["evidence_ref"],held["evidence_ref"]])
    from ..tests.test_proposals import support
    support(s)
    regrasp = f.request("plan_regrasp", object_ref=obj, grip_ref=held["evidence_ref"], support_ref="surface",
                        preserved_contacts=["thumb", "index"], goal=dict(kind="shift_contacts"))
    return [(s, grip), (s, slip), (s, regrasp), weak(), door_case(crossing=True, limit=True),
            chair_case(), release_case(), failure_case()]


def run(hands, n=96):
    begin = perf_counter_ns()
    samples = cases(hands)
    setup = (perf_counter_ns()-begin)/1e6
    results = {}
    for store, req in samples:
        started = perf_counter_ns()
        service = Service(store)
        init = (perf_counter_ns()-started)/1e6
        wall, reported, verdicts = [], [], Counter()
        for i in range(n+1):
            call = dict(req, request_id="bench-"+str(i))
            start = perf_counter_ns()
            r = service.compute(call, remaining_ms=1000)
            elapsed = (perf_counter_ns()-start)/1e6
            check(not r["motion_authorized"] and not r["physics_advanced"], "unexpected_side_effect")
            if i == 0:
                cold = elapsed
            else:
                wall.append(elapsed)
                reported.append(r["elapsed_ms"])
            verdicts[r["status"]] += 1
        results[req["operation"]] = dict(input_sha256=digest(req), first_in_session_ms=cold,
                      service_constructor_ms=init, warm_wall_ms=percentile(wall), measured_ms=percentile(reported),
                      maximum_ms=max(wall), statuses=dict(verdicts))
    return dict(scope="synthetic_interface_microbenchmark_only", fixture_setup_ms=setup,
                cases=results, warm_calls_per_input=n, python=platform.python_version(),
                wall="perf_counter_ns", includes="full request validation, reference checks and evidence logic",
                excludes=["scene perception", "network", "B74 solve", "full body preview", "execution", "hold"],
                independent_labels=0, accuracy=None, physical_acceptance=None, timed_accepted=None,
                native_controller=False, model_called=False, physics_steps=0, robot_output=False)
