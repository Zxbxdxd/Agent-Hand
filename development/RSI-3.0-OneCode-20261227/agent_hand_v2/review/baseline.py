"""Audit pins without importing or executing any archived task or device entry."""
import json
from pathlib import Path

from rsi_code.contracts import Program, digest

from ..calibration import geometry_profile
from ..common import check, fingerprint

V = Path(__file__).resolve().parents[1]
T = V.parent
ROOT = T.parents[1]
DATA = ROOT/"data/validation"
ALLOW = DATA/"onecode-a4-chair-20261224/deploy/allowlist"
GRIP = DATA/"compact-grip-20261224/deploy/allowlist"
PUSH = DATA/"compact-push-20261224/records/r08"
OVEN = DATA/"onecode-a4-putin-oven2"
GRAPH = "8022fb53f9d73d35ec6f15d92d7d9f8046c30ff7e98a0df35ff38eb42e5b9344"
SOLVER = "99f52d1ddd7d89afd6c4837e1e98a392b60aeba6cb1c8c4e45da2aed22fc4be8"
INVENTORY = "452fa70a5ee0ad50d9d0bbf38ac226c50bb0cb827becfc09e78183d114ff4518"
CONTRACTS = {
    "grip": (4, "7e7d3d0c66edd391473cb109371870913288ca4ac8ee9e889ebd266442cee44c"),
    "push": (8, "d34d1986a9eacf6f7a5a0767e5cf3e65e744e46cbdab6f8d22804a1d4178f6c5"),
    "oven": (9, "8bb4368da419bfaeac0a65ef147bea8a0b7b478e51de9b3c050fded995bdcc6e"),
    "kinematic": (4, "01dc3a0277f0ffe1c835ca615f6e42b7f7715438321c9b8011f07fc6cdcc61a9"),
}
PATHS = {
    "g0001": ("examples/chair_approach_grip-g0001", "grip"),
    "c0006": ("examples/chair_push-c0006", "push"),
    "putin_oven2": ("candidates/putin_oven2", "oven"),
    "lift_oven": ("candidates/lift_oven", "oven"),
    "kinematic_grip": ("candidates/kinematic_grip", "kinematic"),
}
PINS = {
    "g0001": "2ac81dc2c60e52a75cb4a937a8d2f7bc60a9fea65bd99773152e7bf9f6932325",
    "c0006": "3faeb4f2102b5526e245ec37fbd15fff66f450c8f046717df2ac52841662cc5a",
    "putin_oven2": "bb4fdb4eb8d67c83415ba1162fb760aac741f3c18ae65a338f589db858a5a713",
}


def read(p):
    return json.loads(p.read_bytes())


def relative(p):
    return p.relative_to(ROOT).as_posix()


def package(tag, path, kind):
    d = T/path
    doc, tools = read(d/"onecode.json"), read(d/"tools.json")
    deps = doc["dependencies"]
    check(CONTRACTS[kind] == (len(tools), digest(tools)) and deps["tool_contract"] == digest(tools)
          and deps["agent_hand"] == "B74", "tool_contract_drift")
    program = Program(doc).version
    check(tag not in PINS or program == PINS[tag], "program_drift")
    if kind == "oven":
        gr = tools["generate_grasps"]["parameters"]
        check("continuation" not in gr["properties"] and set(gr["required"]) ==
              {"observation_id", "object_id", "side", "grasp_type"}, "legacy_grasp_changed")
    return dict(folder=relative(d), program=program, program_file=fingerprint(d/"onecode.json"),
                controller=deps["controller"], model=deps["model_sha256"], task=doc["task_id"],
                tool_contract=deps["tool_contract"], tool_file=fingerprint(d/"tools.json"),
                public_tools=list(tools), protocol="segments" if kind == "oven" else "plan_id",
                agent_hand_main=deps["agent_hand_main"])


def deployed(base, expected):
    path = base/"inventory.json"
    check(fingerprint(path) == expected, "inventory_drift")
    inventory = read(path)
    selected = {k: v for k, v in inventory.items() if k.startswith(("runtime/rsi_agent_hand/",
                "runtime/rsi_revo2/", "hands/"))}
    check(selected["runtime/rsi_agent_hand/provider.py"] == SOLVER, "provider_drift")
    for k, v in selected.items():
        check(fingerprint(base/k) == v, "source_or_hand_asset_changed", path=k)
    return dict(path=relative(base), inventory=expected, b74=selected, profiles={
        side: geometry_profile(read(base/"hands"/side/"profile.json"))["profile_sha256"]
        for side in ("left", "right")})


def audit():
    packages = {n: package(n, *v) for n, v in PATHS.items()}
    controls = {}
    for name, base, sha in (("push", PUSH, packages["c0006"]["controller"]),
                            ("oven", OVEN/"records/sim25w", packages["putin_oven2"]["controller"])):
        p = base/"release.json"
        release = read(p)
        check(fingerprint(p) == sha and release["runtime"] == INVENTORY and release["graph"] == GRAPH
              and release["control"]["simulation_only"] is True and not release["scene_truth"] and not release["robot_output"],
              "release_identity")
        c = release["control"]
        check(dict(owner="Metatron", graph=GRAPH, pd="graph_native", body_dofs=29, fingers="Revo2",
                   ik="preview_only", history="submitted", arm_servo=False, auxiliary_torque=False,
                   feedback="five_point_only").items() <= c.items(), "control_semantics")
        for k, v in release["files"].items():
            check(fingerprint(base/k) == v, "control_source", path=k)
        controls[name] = dict(path=relative(p), sha256=sha, control=c, inventory=release["inventory"],
                              sources=digest(release["files"]), feedback_source="original_package")
    for tag, slot in (("g0001", "r3-g0001-13316"), ("c0006", "r3-c0006-13316")):
        b = read(T/"runs"/slot/"binding.json")
        r = read(T/"runs"/slot/"release.json")
        check(r["runtime"] == INVENTORY and r["graph"] == GRAPH and b["program"] == packages[tag]["program"]
              and fingerprint(T/"runs"/slot/"release.json") == b["release_sha"], "slot_binding")
        packages[tag].update(recorded_release=b["release_sha"], recorded_runtime=r["runtime"])
    return dict(scope="read_only_baseline", packages=packages, control=controls,
                runtime=deployed(ALLOW, INVENTORY), compact_grip=deployed(GRIP,
                "e4920a9f975a90afb98a5fd1d7a947cc60abfb3da4b6bee72ba87f61464103e1"),
                workspace_provider=fingerprint(ROOT/"extensions/rsi_agent_hand/provider.py"),
                selected_provider=SOLVER, calibration_qualified=False, dispatches=0, robot_output=False)
