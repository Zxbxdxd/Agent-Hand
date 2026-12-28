"""Build an independent lift-stage candidate, not a hot edit of the active source."""
from pathlib import Path
import ast
import hashlib
import json

from rsi_code.contracts import Program, clone, digest
from rsi_code.experiment_access import audit_document
from rsi_code.helpers import bind_program
from lift_oven import assemble as parent

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[1]
BASE = "7f5eab3810ca2b04e2da9cf0fbba7532cc893c0490ad7831039f5764354e7d43"
SOURCE = "4ef9451dd15dcf164980d815f2d1356a54eafae5d4e85c1e0a7c7a800a56ff22"
OWNER = "5d3475f2ab6802b7370aa2ca3a4dc5ca865a2e5db2fa54207527bd7ccad9b3e5"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_cell():
    if sha(parent.SOURCE) != SOURCE:
        raise ValueError("lift program changed")
    original = parent.SOURCE.read_text()
    start = original.index("    for dx,dy,dz,slope in ", original.index("def clear_raised_palm("))
    stop = original.index("        if not plan:", start)
    new = (HERE/"free_hand.py.in").read_text()
    result = original[:start]+new+original[stop:]
    def rest(text):
        return [ast.dump(n) for n in ast.parse(text).body if getattr(n,"name","")!="clear_raised_palm"]
    if rest(original) != rest(result) or result.count("def clear_raised_palm(")!=1:
        raise ValueError("unrelated code changed")
    return result


def artifacts(task):
    old, files = parent.artifacts(task)
    if old.version != BASE or any(json.loads(p.read_bytes()) != doc for p,doc in files.items()):
        raise ValueError("unrecognized parent")
    doc = clone(old.document)
    doc["stages"][1]["cells"][0]["code"] = build_cell()
    doc["agent_hand_v2"] = dict(schema="agent-hand/2", variant="empty_hand_alignment/1",
            program_parent=BASE, source_sha256=sha(HERE/"free_hand.py.in"),
            reference_sha256=sha(HERE.parent/"routes.py"), retained_local_solver="B74",
            changes_contact_policy=False, requires_original_preview=True, early_goal="right_lift_hold",
            role="free", deploy_to_field=False)
    bind_program(doc, frozen=False)
    audit_document(doc)
    return Program(doc), {HERE/"onecode.json": doc, HERE/"tools.json": files[parent.OUT/"tools.json"]}


def owner_source():
    # The isolated owner differs only by candidate file selection, plus the
    # removal of general launch commands and old authorization text.
    base = HOME/"lab/oven_trial.py"
    if sha(base)!=OWNER:
        raise ValueError("OneCode host changed")
    text=base.read_text()
    start = text.index("OVEN_REQUEST = ")
    stop = text.index("def plan(args):",start)
    text=text[:start]+'OVEN_REQUEST = None\n\n\n'+text[stop:]
    text=text[:text.index("\ndef main():")]
    edits = [
        ("    import onecode\n", "    require(OVEN_REQUEST is not None and args.slot == 'm8203', 'explicit candidate required')\n    import onecode\n"),
        ("        from lift_oven import assemble", "        from agent_hand_v2.candidate import assemble"),
        ("HOME/'candidates'/('lift_oven' if milestone else task)/'onecode.json'",
         "HOME/'agent_hand_v2/candidate/onecode.json'"),
        ("HOME/'lift_oven/assemble.py'", "HOME/'agent_hand_v2/candidate/assemble.py'"),
        ("HOME/('lift_oven' if binding.get('development_stage') else 'programs')/'putin_oven2.py'",
         "HOME/'agent_hand_v2/candidate/putin_oven2.py'"),
    ]
    for before,after in edits:
        if text.count(before)!=1:
            raise ValueError("owner selection change "+before)
        text=text.replace(before,after)
    return text.rstrip()+"\n"


def verify():
    program, files = artifacts("putin_oven2")
    bind_program(program.document, frozen=True)
    if (HERE/"owner.py").read_text()!=owner_source() or (HERE/"putin_oven2.py").read_text()!=build_cell():
        raise ValueError("candidate source drift")
    for p,doc in files.items():
        if json.loads(p.read_bytes())!=doc:
            raise ValueError("candidate package changed")
    return program.version


if __name__ == "__main__":
    program, files = artifacts("putin_oven2")
    for p,doc in files.items():
        with p.open("x") as f:
            f.write(json.dumps(doc,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    for name,src in (("owner.py",owner_source()),("putin_oven2.py",build_cell())):
        with (HERE/name).open("x") as f:
            f.write(src)
    print(verify())
