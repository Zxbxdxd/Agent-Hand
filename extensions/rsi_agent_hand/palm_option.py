"""Explicit preview token for a small palm offset during a side release.

Never modifies the requested object pose, hand inputs or the nominal final
retreat. An independent check of the *extra* swept volume is required at
preview and again before the very first motion. Intended for simulation only.
"""

from copy import deepcopy
from math import isfinite

import numpy as np

from .common import digest, require, rigid
from .palm_clearance import PalmExit

REQUEST = "opening_motion"
MODE = "palm_clearance"
AUTH = "palm_exit_sha256"
FIELD = "palm_exit"
RATE = 50


def extend(api):
    p = api["preview_held_placement"]
    p["parameters"]["properties"][REQUEST] = {
        "type": "string",
        "enum": [MODE],
        "description": "Optional upright side wrap only. Requires acceptance=supported and support_review. Check the additional palm path before opening. Never moves during preview.",
    }
    p["description"] += (
        " If explicitly requested, opening_motion=palm_clearance previews a 6 mm horizontal palm retreat 40 ms into opening. Supports a single held upright round object. Requires a new clear support review and registered sweep. When arm tracking rejects the original timing, unload_selection reports a checked change of one knot between opening and withdrawal. This preserves the hand selection, joint samples, release position and 40 finger frames. May affect accuracy. Choose the exact returned place_arguments or re-preview without the option."
    )
    api["grasp_object"]["parameters"]["properties"][AUTH] = {
        "type": "string",
        "pattern": "^[a-f0-9]{64}$",
        "description": "Only for action=place. Copy verbatim with placement_preview_id from preview_held_placement.",
    }


def intent(session, args, review):
    if REQUEST not in args:
        return None
    require(
        args.get(REQUEST) == MODE
        and review is not None
        and args.get("acceptance") == "supported"
        and session.runtime.get("simulation_space") == "vision",
        "palm_exit_requires_support_review",
    )
    require(not getattr(session, "_other_grasp", None), "palm_exit_single_grip_only")
    return {
        "mode": MODE,
        "side": args["side"],
        "support_id": review["support_id"],
        "support_observation_id": review["support_observation_id"],
    }


def protect(name, params):
    if AUTH in params:
        key = params.get(AUTH)
        require(
            name == "grasp_object"
            and params.get("action") == "place"
            and "placement_preview_id" in params
            and type(key) is str
            and len(key) == 64
            and all(x in "abcdef0123456789" for x in key),
            "palm_exit_preview_required",
            "source_mismatch",
        )
    require(
        REQUEST not in params or name == "preview_held_placement",
        "unexpected_opening_motion",
    )


def allow(session, side, placement, assistance):
    return (
        session.runtime.get("simulation_space") == "vision"
        and not assistance
        and not getattr(session, "_other_grasp", None)
        and type(placement) is dict
        and set(placement) == {"world_T_object", "acceptance"}
        and placement.get("acceptance") == "supported"
        and (getattr(session.robot, "held_object_reference", None) or {}).get("side")
        == side
    )


def curve(end, world):
    return PalmExit.from_plan(
        rigid(end)[:2, 3], rigid(world)[:2, 3], travel_m=0.006, wait=2, rise=10
    )


def plan_sections(path):
    return {
        k: int(path[k]) for k in ("lower_index", "palm_unload_index", "withdraw_index")
    }


def review(session, planner, path, c, surface, end, world, base):
    from .palm_sweep import inspect

    fail = {
        "clear": False,
        "option": MODE,
        "measured": False,
        "authorizes_motion": False,
    }
    if (
        c["grasp_type"] != "power_wrap"
        or surface.kind != "lathe"
        or abs(float(surface.span[0] - surface.span[1])) > 0.002
        or np.linalg.norm(surface.center[:2]) > 0.002
        or world[2, 2] < 0.996
        or "palm_unload_index" not in path
        or not base["clear"]
    ):
        return {**fail, "reason": "palm_exit_requires_upright_round_wrap"}
    adj = base["adjacent_cad"]
    if (
        adj.get("clear") is not True
        or adj.get("missing")
        or base["visible_worktop"].get("clear") is not True
    ):
        return {**fail, "reason": "palm_exit_incomplete_registered_path"}
    try:
        route = curve(end, world)
    except ValueError:
        return {**fail, "reason": "palm_exit_unverified_side_offset"}
    extra = inspect(session, planner, path, route, end, world, surface)
    if not extra["clear"]:
        return {**fail, "reason": extra["reason"], "check": extra}
    spec = {
        "schema": "palm-exit/1",
        "path_sha256": digest(
            {
                "joint_samples": np.asarray(path["q"]).tolist(),
                "phases": list(path["phase"]),
                "active": plan_sections(path),
            }
        ),
        "check_sha256": digest(extra),
        "option": MODE,
        "side": c["side"],
        "candidate": c["id"],
        "goal_xy": world[:2, 3].tolist(),
        "origin": np.asarray(end)[:2, 3].tolist(),
        "schedule": vars(route).copy(),
        "sampling_hz": RATE,
        "mask": "horizontal translation only",
        "assumptions": [
            "nominal 50 Hz without pauses",
            "stationary registrations",
            "coupled finger target interpolation",
            "unmodelled slip and deformation",
        ],
    }
    if "unload_selection" in base:
        spec["unload_selection"] = deepcopy(base["unload_selection"])
    return {
        **spec,
        "clear": True,
        "measured": False,
        "authorizes_motion": False,
        "check": extra,
        AUTH: digest(spec),
    }


def offer(option, result):
    if not option:
        return
    extra = (result.get("withdraw") or {}).get(FIELD) or {}
    cmd = result.get("place_arguments")
    neighbors = (
        (result.get("withdraw") or {}).get("adjacent_cad", {}).get("registered", [])
    )
    if not (
        extra.get("clear") is True
        and cmd
        and any(
            n.get("object_id") == option["support_id"]
            and n.get("observation_id") == option["support_observation_id"]
            for n in neighbors
        )
    ):
        result.pop("place_arguments", None)
        if cmd:
            result.update(kinematic=False, reason="palm_exit_unbound_support")
        return
    cmd[AUTH] = extra[AUTH]


def matches(info, nonce, side, candidate):
    p = info.get(FIELD) or {}
    spec = {
        k: v
        for k, v in p.items()
        if k not in ("clear", "measured", "authorizes_motion", "check", AUTH)
    }
    return bool(
        p.get("clear") is True
        and p.get("side") == side
        and p.get("candidate") == candidate
        and (p.get("check") or {}).get("clear") is True
        and p.get("check_sha256") == digest(p["check"])
        and p.get(AUTH) == nonce == digest(spec)
    )


def begin(state, info, hand_pose):
    """Start only at the original opening gate. Do not silently change branch."""
    plan = info[FIELD]
    goal = plan["goal_xy"]
    observed = rigid(hand_pose)[:2, 3]
    try:
        actual = PalmExit.from_plan(observed, goal, travel_m=0.006, wait=2, rise=10)
        nominal = PalmExit(**plan["schedule"])
    except (TypeError, ValueError):
        return False
    # A change in the direction of the measured grasp invalidates the preview.
    if (
        np.linalg.norm(np.subtract(actual.delta(12), nominal.delta(12))) > 0.0015
        or np.linalg.norm(observed - plan["origin"]) > 0.019999
    ):
        return False
    state[FIELD] = {
        "schedule": deepcopy(plan["schedule"]),
        "tick": 0,
        "maximum_m": 0.0,
        "choice": plan[AUTH],
        "initial_hand_xy": observed.tolist(),
    }
    return True


def reached(state, frame):
    mark = state.get(FIELD)
    if mark is None:
        return
    if (
        state.get("path_stage") != "open"
        or not state.get("opening_started")
        or frame != mark["tick"] + 1
        or not 1 <= frame <= 40
    ):
        raise RuntimeError("palm_exit_clock_discontinuity")
    mark["tick"] = frame


def offset(state, phase, now):
    """Sample a pure pose reference, leaving paused and restored branches intact."""
    r = state.get(FIELD)
    if r is None or state.get("path_frozen") or phase not in ("open", "withdraw"):
        return None
    if not isfinite(now) or state.get("action") != "place":
        raise RuntimeError("palm_exit_wrong_stage")
    k = r["tick"]
    if phase == "withdraw":
        if k != 40 or not state.get("opened"):
            raise RuntimeError("palm_exit_early_withdraw")
        epoch = r.setdefault("retreat_epoch_s", now)
        ticks = (now - epoch) * RATE
        if ticks < -1e-5:
            raise RuntimeError("palm_exit_clock_reversed")
        k += 1 + int(np.floor(ticks + 1.0e-6))
    delta = PalmExit(**r["schedule"]).delta(k)
    r["maximum_m"] = max(r["maximum_m"], float(np.hypot(*delta)))
    r["last_m"] = list(delta)
    return delta
