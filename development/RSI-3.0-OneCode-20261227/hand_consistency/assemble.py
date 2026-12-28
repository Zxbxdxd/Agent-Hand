"""Bind OneCode v2 to this trial's planning modules. Original task and goals remain unchanged."""
import ast
import json
from pathlib import Path
from rsi_code.contracts import Program,clone
from rsi_code.experiment_access import audit_document
from rsi_code.helpers import bind_program
from rsi3_harness import feedback
from rsi3_harness.assemble import transit_parameters
from agent_hand_v2.candidate import assemble as original
from . import VERSION,wiring
from .wiring import PROFILE,VARIANT,HERE,OBSERVATIONS,require,sha,read

BASE="8ff2bdbaaa376fe496e0cee2d2a155cdcc69fa19603c8f84d8e6eacfc4d7a585"


def pins():
    files=("__init__.py","owner.py","assemble.py","wiring.py","cli.py","runner.py",
           "precheck.py","distance.py","reach_bridge.py")
    if PROFILE.get("digit_path_rank") is True:
        files+=("candidate_rank.py","digit_screen.py","free_sweep_rank.py")
    return {name:sha(HERE/name) for name in files}


def artifacts(task):
    src=VARIANT/"putin_oven2.py"
    old,files=original.artifacts(task)
    require(old.version==BASE and all(read(k)==v for k,v in files.items()),"unrecognized RC1")
    source=src.read_text()
    if PROFILE["scope"]=="preflight-parity":
        require(source==old.document["stages"][1]["cells"][0]["code"] and PROFILE["provider"]=="B74",
                "uncontrolled change to comparison")
    else:
        require(PROFILE["scope"] in ("right-lift","complete-oven") and PROFILE["provider"]=="agent_hand_v2","mode")
    assignments=[n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Assign)
         and any(isinstance(k,ast.Name) and k.id=="development_goal" for k in n.targets)]
    require(len(assignments)==1 and ast.literal_eval(assignments[0].value)==wiring.GOAL,"unexpected task goal")
    if wiring.GOAL=="complete_oven":
        from rsi3_harness.assemble import build as full_task
        full,tools=full_task(task)
        require(tools==files[original.HERE/"tools.json"] and
                full.dependencies==old.dependencies and "development_stage" not in full.document,
                "oven contract changed")
        doc=clone(full.document)
    else:
        doc=clone(old.document)
    feedback.source_guard(source)
    doc["stages"][1]["cells"][0]["code"]=source
    doc["transit_palms"]=transit_parameters(source)
    if wiring.ROUTES:
        menus=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                and any(isinstance(k,ast.Name) and k.id=="empty_hand_routes" for k in n.targets)]
        require(len(menus)==1 and ast.literal_eval(menus[0].value)==wiring.ROUTES,
                "OneCode must select each permitted palm route")
    if wiring.AXIS:
        bank=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                and any(isinstance(k,ast.Name) and k.id=="axis_menu" for k in n.targets)]
        require(len(bank)==1 and ast.literal_eval(bank[0].value)==wiring.AXIS,"wrist axis menu")
    if wiring.INGRESS:
        entries=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                and any(isinstance(k,ast.Name) and k.id=="right_entries" for k in n.targets)]
        require(len(entries)==1 and ast.literal_eval(entries[0].value)==wiring.INGRESS,"right entries")
    if wiring.EARLY:
        entries=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                and any(isinstance(k,ast.Name) and k.id=="left_entries" for k in n.targets)]
        require(len(entries)==1 and ast.literal_eval(entries[0].value)==wiring.EARLY,"left entries")
    if wiring.WIDTH is not None:
        for key,prescribed in (("free_width_m",wiring.WIDTH),("width_start_s",wiring.WAIT)):
            rows=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                  and any(isinstance(k,ast.Name) and k.id==key for k in n.targets)]
            require(len(rows)==1 and ast.literal_eval(rows[0].value)==prescribed,"different left hand route")
    if wiring.MENU:
        proposed=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                and any(isinstance(k,ast.Name) and k.id=="view_menu" for k in n.targets)]
        require(len(proposed)==1 and ast.literal_eval(proposed[0].value)==wiring.MENU,"undeclared free references")
    if wiring.INCLINE is not None:
        orientations=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                       and any(isinstance(k,ast.Name) and k.id=="entry_roll_rad" for k in n.targets)]
        require(len(orientations)==1 and ast.literal_eval(orientations[0].value)==wiring.INCLINE,"wrist goal")
    if wiring.AZIMUTH:
        yaw=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
             and any(isinstance(k,ast.Name) and k.id=="entry_azimuth_rad" for k in n.targets)]
        require(len(yaw)==1 and ast.literal_eval(yaw[0].value)==wiring.AZIMUTH,"finger axis")
    doc["observation_harness"]["modules"]=OBSERVATIONS
    doc["agent_hand_v2"]=dict(schema=VERSION,base=BASE,profile=PROFILE,solver=PROFILE["provider"],
                        program_only=True,host=pins(),motion_authorized=False,automatic_dispatch=False,
                        approval="current measurement plus original geometry and independent execution recheck",
                        robot_output=False,controller="Metatron S0",contact_force_input=False)
    bind_program(doc,frozen=False)
    audit_document(doc)
    bind_program(doc,frozen=True)
    return Program(doc),{VARIANT/"onecode.json":doc,VARIANT/"tools.json":files[original.HERE/"tools.json"]}


def build():
    program, files=artifacts("putin_oven2")
    for path,doc in files.items():
        data=(json.dumps(doc,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
        if not path.exists():
            with path.open("xb") as out:out.write(data)
        require(path.read_bytes()==data,"candidate changed, use a new version")
    return program.version
