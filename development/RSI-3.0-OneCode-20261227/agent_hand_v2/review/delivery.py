"""Generate only the standalone contract files and synthetic examples, never a selector."""
import json
from jsonschema import Draft7Validator

from rsi_code.contracts import digest
from rsi_code.experiment_access import audit_document
from rsi_code.helpers import bind_program
from ..common import check, fingerprint
from ..contract import tools, capabilities
from ..service import Service
from . import schemas
from .baseline import V
from .benchmark import cases
from ..tests.fixtures import HANDS, profile, feedback, register, session
from ..tests.test_planning import door_case, chair_case
from ..tests.test_proposals import release_case
from ..tests.test_port import CELL


def documents():
    return {"request.schema.json": schemas.requests(), "response.schema.json": schemas.outputs(),
            "host-objects.schema.json": schemas.objects(), "calibration.schema.json": schemas.calibration(),
            "capabilities.json": capabilities(), "tools.json": tools()}


def fragment():
    entry = {"eq": [{"path": "ctx.evidence_registered"}, True]}
    post = {"eq": [{"path": "ctx.inspection.status"}, "reported"]}
    cell = dict(id="read_existing_window", pre=entry, post=post, code=CELL.read_text())
    stage = dict(id="agent_hand_inspection", pre=entry, post=post,
                 code="stage.run_cell('read_existing_window')", cells=[cell])
    result = dict(schema_version=2, stages=[stage])
    bind_program(result, frozen=False)
    bind_program(result, frozen=True)
    audit_document(result)
    return result


def reviewed(req, store):
    result = Service(store).compute(req, remaining_ms=1000)
    Draft7Validator(schemas.outputs()).validate(result)
    return dict(input=req, output=result)


def examples():
    for store, req in cases(HANDS):
        name = req["operation"]
        valid = reviewed(req, store)
        check(valid["output"]["status"] == "completed", "example_failure")
        invalid = reviewed(dict(req, motion_authorized=True), store)
        check(invalid["output"]["status"] == "invalid_request", "example_accepted_unknown")
        yield name+".json", dict(scope="synthetic_contract_example", valid=valid,
                                 invalid=invalid, counts_as_physical_validation=False)
    for name, case in [("wrist_limit", door_case(limit=True)), ("arm_and_cup", door_case(crossing=True)),
                       ("paired_clear", chair_case()), ("paired_collision", chair_case(conflict=True)),
                       ("handover_refused", release_case(mode="handover")),
                       ("retreat_refused", release_case(gap=-.001))]:
        yield name+".json", dict(scope="synthetic_counterexample", **reviewed(case[1], case[0]))
    for side in ("left", "right"):
        p = profile(side)
        envelope = dict(sha256=digest(p), profile=p)
        Draft7Validator(schemas.calibration()).validate(envelope)
        yield "synthetic-"+side+".json", envelope
    s = session()
    w = feedback(s, register(s))
    Draft7Validator(schemas.objects()["definitions"]["FeedbackWindow"]).validate(w)
    yield "synthetic-feedback.json", w
    yield "inspect-stage-v2.json", fragment()


def publish_standalone():
    data = list(documents().items())
    for k, doc in data:
        if ".schema." in k:
            Draft7Validator.check_schema(doc)
    for base, rows in ((V/"contracts", data), (V/"examples", list(examples()))):
        for name, doc in rows:
            dst = base/name
            text = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n"
            dst.write_text(text, encoding="utf-8")
    return verify()


def verify():
    saved = {}
    for name, doc in documents().items():
        path = V/"contracts"/name
        check(json.loads(path.read_bytes()) == doc, "contract_changed", path=name)
        saved[name] = fingerprint(path)
    valid, check_response = Draft7Validator(schemas.requests()), Draft7Validator(schemas.outputs())
    for name in tools():
        row = json.loads((V/"examples"/(name+".json")).read_bytes())
        valid.validate(row["valid"]["input"])
        check(not valid.is_valid(row["invalid"]["input"]), "unexpected_positive")
        for kind in ("valid", "invalid"):
            check_response.validate(row[kind]["output"])
            check(row[kind]["output"]["motion_authorized"] is False, "motion")
    check(json.loads((V/"examples/inspect-stage-v2.json").read_bytes()) == fragment(), "helper_drift")
    return dict(contracts=saved, helpers=fragment()["cell_helpers"], verified_examples=len(tools()))


if __name__ == "__main__":
    print(json.dumps(publish_standalone(), indent=2))
