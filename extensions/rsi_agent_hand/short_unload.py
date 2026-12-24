"""One bounded alternative for an explicitly requested side-release preview.

Keep the entire carried path and all joint samples. Only move the boundary
between opening and withdrawal one knot earlier. The 40 finger commands, the
6 mm palm curve and the terminal hand pose stay unchanged. Recompute both
the sampled clearances and the 50 Hz arm check before issuing a new token.
"""

import math

import numpy as np

ARM_REJECTIONS = frozenset(("palm_exit_arm_reach", "palm_exit_joint_step"))
SHORT_FRACTION = (2 / 12) ** 2 * (3 - 2 * (2 / 12))


def alternative(path, base, reason):
    """A non-owning view of unchanged q, with private phase and diagnostics."""
    if reason not in ARM_REJECTIONS or base.get("clear") is not True:
        return None
    lower, opening, end = (
        path[k] for k in ("lower_index", "palm_unload_index", "withdraw_index")
    )
    phases = path["phase"]
    if not (
        0 <= lower
        and opening == lower + 8
        and end == lower + 25
        and end + 1 == len(phases) == len(path["q"])
        and list(phases[lower + 1 :]) == ["open"] * 8 + ["withdraw"] * 17
        and base.get("samples") == 25
        and base.get("payload_path_unchanged") is True
        and base.get("measured_detachment") is None
        and base["open_sweep"]["wrap"] is True
    ):
        return None
    new = dict(path)
    new["phase"] = list(phases)
    new["phase"][opening] = "withdraw"
    new["palm_unload_index"] = opening - 1
    new["diagnostics"] = dict(path["diagnostics"])
    return new


def fixed_direction(primary, probe):
    """Keep the already checked withdrawal vector, even if scores reorder."""
    if probe.get("wrap") is not True:
        return None
    index = primary["selected"]
    if not 0 <= index < len(probe["alternatives"]):
        return None
    old = primary["alternatives"][index]
    new = probe["alternatives"][index]
    if not (
        old["direction_object"] == new["direction_object"]
        and 0.008 <= old["distance_m"] == new["distance_m"] <= 0.04700001
        and new["predicted_recontacts"] == 0
        and math.isfinite(new["lowest_open_gap_m"])
        and new["lowest_open_gap_m"] >= -0.0007
        and math.isfinite(new["nominal_support_gap_m"])
        and math.isfinite(new["palm_open_gap_m"])
    ):
        return None
    return {
        **probe,
        "preferred": probe["selected"],
        "selected": index,
        "no_extra_contact_predicted": bool(new["lowest_open_gap_m"] > 0.0001),
        "unload_fraction": SHORT_FRACTION,
    }


def compare(session, planner, path, c, surface, end, world, clearance, base, rejection):
    """Return a newly checked offer or a refusal. The original remains intact on failure."""
    from .clearance import trace_envelope
    from .departure import open_sweep
    from .palm_option import review
    from .registered_sweep import show_clearance

    reason = rejection.get("reason")
    trial = alternative(path, base, reason)
    if trial is None or rejection.get("clear") is not False:
        return None, "not_applicable"
    probe = open_sweep(
        session.planning_hand(c["side"]),
        surface,
        c,
        np.linalg.inv(world) @ end,
        world,
        clearance,
        unload_knots=2,
    )
    new = fixed_direction(base["open_sweep"], probe)
    if new is None:
        return None, "short_unload_interference"
    before = path["palm_unload_index"]
    report = {
        **base,
        "open_sweep": new,
        "unload_m": float(np.linalg.norm(base["shift_m"]) * SHORT_FRACTION),
        "unload_selection": {
            "reason": reason,
            "initial_rejection_tick": (rejection.get("check") or {}).get("tick"),
            "original_index": before,
            "selected_index": before - 1,
            "original_unload_m": base["unload_m"],
            "same_joint_samples": True,
            "same_payload_path": True,
            "measured": False,
        },
    }
    trial["diagnostics"]["planned_departure"] = report
    report["visible_worktop"] = trace_envelope(planner, trial)
    if report["visible_worktop"].get("clear") is not True:
        return None, "short_unload_worktop"
    report["adjacent_cad"] = show_clearance(session, planner, trial)
    adj = report["adjacent_cad"]
    if (
        adj.get("clear") is not True
        or adj.get("missing")
        or not adj.get("registered")
        or adj["registered"] != base["adjacent_cad"].get("registered")
    ):
        return None, "short_unload_unverified_neighbors"
    report["palm_exit"] = decision = review(
        session, planner, trial, c, surface, end, world, report
    )
    if decision.get("clear") is not True:
        return None, decision["reason"]
    # The preview and execution use this identical code. The returned digest
    # binds all joint samples, exact labels, timing indices and checked curve.
    path["phase"] = trial["phase"]
    path["palm_unload_index"] = trial["palm_unload_index"]
    path["diagnostics"]["planned_departure"] = report
    return report, None
