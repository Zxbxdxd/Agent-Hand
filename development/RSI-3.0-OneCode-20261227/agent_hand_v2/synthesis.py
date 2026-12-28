"""Optional V2 geometry generator for a new host binding.

The local B74 contact kernel and independent whole-hand path checks are reused unchanged.
The extra objective and the resulting candidate archive have their own identities. Nothing
is inserted into an old provider's active ID set. No command, body IK or image access.
"""
from __future__ import annotations

from collections import Counter
from copy import copy, deepcopy
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import numpy as np

from .common import bound, check, clone, digest, fingerprint, inv, number, pose, vec

SYNTHESIS = "reach-aware-revo2/2"
FIT_PIN = "5d4bf7593acfef90d32ff8a64a79a8ac81ff0761cc7edb5e0e6e39cef10d1cf3"


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_plain(x) for x in value]
    if isinstance(value,(np.ndarray,np.integer,np.floating,np.bool_)):
        return value.tolist()
    return value


def equation_key(scope, q, proposal):
    # In the pinned Fit, grip_reference has already been resolved into the
    # proposal basis and anchors. Its hint affects ranking, never the equations.
    # Re-evaluate contact checks and ranking even on a numerical cache hit.
    obj = asdict(proposal)
    obj.pop("hint")
    return digest([scope, {k:v for k,v in q.items() if k != "grip_reference"}, _plain(obj)])


def arm_terms(center, rotation, left_jacobian, focus, wrist_in_palm, shoulders_in_object,
              length, scale, reserve):
    """Excess extension residual and spatial Jacobian for all requested rigid-object poses.

    With wrist point w=c+R*(palm_t_wrist-focus), the orientation derivative is
    -skew(w-c) J_left. Finger columns are zero, so finger changes still require
    the original contact, geometry and coupling checks.
    """
    x, y, z = v = rotation @ (wrist_in_palm-focus)
    rot = np.array([[0., z, -y], [-z, 0., x], [y, -x, 0.]]) @ left_jacobian
    delta = (center+v)-shoulders_in_object
    distance = np.linalg.norm(delta, axis=1)
    scale = scale * np.sqrt(len(distance))
    active = distance > length-reserve
    residual = np.maximum(distance-(length-reserve), 0.)/scale
    grad = np.zeros((len(distance), 12))
    grad[active, :3] = delta[active]/(distance[active, None]*scale)
    grad[:, 3:6] = grad[:, :3] @ rot
    return residual, grad


def context(scene, wrist_T_palm, upper_m, fore_m, world_object_path, *, scale_m, reserve_m):
    """Kinematic hypotheses from a registered initial pose, never a measured future state."""
    check(len(world_object_path) <= 32, "continuation_length")
    upper = number(upper_m, .02, 1.5)
    fore = number(fore_m, .02, 1.5)
    scale = number(scale_m, .00025, .02)
    reserve = number(reserve_m, 0., (upper+fore)*.25)
    w = vec(scene.shoulder_world_m)
    origin = pose(scene.binding["world_T_object"])
    bound(np.allclose(scene.world, origin, atol=1.e-9, rtol=0.), "registration_changed")
    transforms = [origin, *[pose(t) for t in world_object_path]]
    targets = np.stack([t[:3,:3].T@(w-t[:3,3]) for t in transforms])
    binding = dict(source=SYNTHESIS, implementation=fingerprint(Path(__file__)),
                   wrist_T_palm=wrist_T_palm, upper_m=upper, fore_m=fore, forecast_world_T_object=world_object_path,
                   shoulder_world_m=w.tolist(), reserve_m=reserve, scale_m=scale, weight_normalization="1/sqrt(poses)",
                   calibration="measured_wrist_mount", assumptions="fixed_shoulder_rigid_grip")
    return dict(offset=inv(pose(wrist_T_palm))[:3,3], shoulder=targets, length=upper+fore,
                scale=scale, reserve=reserve), binding


def fit_type():
    """Resolve only the currently loaded and host-verified version of the local kernel."""
    from rsi_agent_hand.fit import Fit, left_jac, pose_at

    class ReachFit(Fit):
        def __init__(self, *args, reach):
            super().__init__(*args)
            self.reach = reach

        def evaluate(self, x):
            super().evaluate(x)
            state, residual, jac = self.last
            a = self.reach
            extra, extra_j = arm_terms(self.p.center+x[:3], pose_at(self.p,x)[:3,:3],
                      left_jac(x[3:6]), self.p.focus, a["offset"], a["shoulder"], a["length"],
                      a["scale"], a["reserve"])
            self.last = state, np.concatenate([residual, extra]), np.vstack([jac, extra_j])
            return self.last[1]
    return ReachFit


class ReachProvider:
    """Host-selected local geometry. Use in a separate, single-writer scratch worker."""
    version = SYNTHESIS

    def __init__(self, kernel, output, *, solver_sha256):
        from rsi_agent_hand.catalog import Archive
        from rsi_agent_hand import provider
        path = Path(provider.__file__)
        bound(fingerprint(path) == solver_sha256 and type(kernel) is provider.AgentHand, "unbound_kernel")
        self.kernel = kernel
        self.hands = kernel.hands
        self.pin = solver_sha256
        self.fit_pin = fingerprint(path.with_name("fit.py"))
        self.identity = digest(dict(synthesis=SYNTHESIS, implementation=fingerprint(Path(__file__)),
                                    provider=solver_sha256, fit=self.fit_pin))
        self.fit = fit_type()
        self.archive = Archive(Path(output)/"reach-candidates", "agent_hand", SYNTHESIS,
                               {s:h.profile for s,h in kernel.hands.items()})

    def verify(self, candidate, binding, *, request=None):
        bound(candidate["version"] == SYNTHESIS and candidate["evidence"]["solver_sha256"] == self.pin,
              "wrong_generator")
        return self.archive.verify(candidate, binding, request=request)

    def edit(self, original, scene, edits):
        """Reuse the unmodified B74 path/contact editor in the V2-only archive.

        The sole supported change is a timed finger revision on the final squeeze.
        Any change to the palm or the task path requires a fresh solve.
        """
        self.verify(original, scene.binding)
        check(len(edits)==1 and edits[0].get("stage")=="squeeze" and
              edits[0].get("index")==len(original["squeeze"])-1 and
              set(edits[0])=={"stage","index","joints_rad","time_s"}, "revision_scope")
        edit = edits[0]
        previous = original["squeeze"][-1]
        check(set(edit["joints_rad"]) == set(previous["joints_rad"]) and
              sum(previous["joints_rad"][k] != v for k,v in edit["joints_rad"].items())==1
              and edit["time_s"] >= previous["time_s"], "one_drive_only")
        context = original["evidence"]["reach_context"]
        bound(context["implementation"] == fingerprint(Path(__file__)), "generator_changed")
        editor = copy(self.kernel)
        editor.archive = self.archive
        def checked(*args, **kwargs):
            result = self.kernel._candidate(*args, **kwargs)
            bound(result["grasp"] == original["grasp"] and result["pregrasp"] == original["pregrasp"])
            result["evidence"].update(solver_sha256=self.pin, reach_context=deepcopy(context))
            result["preview"]["wrist_range"] = deepcopy(original["preview"]["wrist_range"])
            return result
        editor._candidate = checked
        return editor.edit(original, scene, edits)

    def generate_batch(self, requests, scene, budget, *, view, reuse=False, **geometry):
        """One explicit bounded batch, one state, one frame, one side and one geometry profile.

        The scratch dictionary dies on return. No warm start, errors, plans,
        authorization or sensor windows are cached across calls.
        """
        bound(view.binding.solver == self.identity and view.binding.frame == scene.binding["identity"]["frame_id"]
              and view.binding.observation == scene.binding["observation_id"], "batch_binding")
        check(1 <= len(requests) <= 24, "batch_size")
        hand = self.hands[scene.binding["side"]]
        bound(hand.spec["model_sha256"] == getattr(view.binding, hand.side+"_model"), "hand_model")
        check(not reuse or self.fit_pin == FIT_PIN, "unknown_equations", "unsupported_capability")
        shared = {} if reuse else None
        scope = digest([view.binding.key(), self.identity, scene.binding, scene.evidence(),
                        hand.spec["profile_sha256"], geometry])
        outcomes = []
        for req in requests:
            if not budget.remaining():
                break
            bound(view.registry.binding == view.binding and not view.registry.disposition, "batch_revoked")
            bound(req["side"] == hand.side and req["object_id"] == scene.binding["identity"]["object_id"]
                  and req["observation_id"] == view.binding.observation, "different_target")
            start = monotonic()
            result = self._generate(req, scene, budget, shared=shared, scope=scope, **geometry)
            result["call_wall_ms"] = (monotonic()-start)*1000.
            outcomes.append(result)
        view.registry.commit(view)
        return dict(results=outcomes, attempted=len(outcomes), unsearched=len(requests)-len(outcomes),
                    reused=sum(x.get("reused",0) for x in outcomes),
                    search_complete=len(outcomes)==len(requests) and all(
                        x.get("search_complete",False) for x in outcomes) and bool(budget.remaining()),
                    motion_authorized=False, physics_advanced=False, **budget.receipt())

    def generate(self, request, scene, budget, **geometry):
        return self._generate(request, scene, budget, shared=None, scope=None, **geometry)

    def _generate(self, request, scene, budget, *, wrist_T_palm, upper_m, fore_m,
                  world_object_path, shared, scope, scale_m=.002, reserve_m=.003):
        from rsi_agent_hand.intent import normalized
        from rsi_agent_hand.provider import duplicates, enclosing_box, enough
        from rsi_agent_hand.proposals import proposals
        from rsi_agent_hand.common import Rejection

        budget.require()
        q = normalized(request, scene.binding, scene.surface.regions)
        control, metadata = context(scene, wrist_T_palm, upper_m, fore_m, world_object_path,
                                    scale_m=scale_m, reserve_m=reserve_m)
        hand = self.kernel.hands[q["side"]]
        config = q["budget"]
        deadline = monotonic()+min(config["timeout_ms"], budget.remaining())*.001
        starts = reused = 0
        reasons = Counter()
        plans = []
        stopped = "exhausted_starts"
        obstacle = enclosing_box(scene)
        if obstacle is not None:
            return dict(status="no_solution", reason="target_enclosed_by_solid", candidates=[],
                        motion_authorized=False, physics_advanced=False, **budget.receipt())

        def measure(plan):
            point = plan["grasp"][-1]
            from rsi_agent_hand.common import frame
            t = frame(point)
            wrist = t[:3,3]+t[:3,:3]@control["offset"]
            room = control["length"]-np.linalg.norm(wrist-control["shoulder"],axis=1)
            plan["evidence"].update(solver_sha256=self.pin, reach_context=metadata)
            plan["preview"]["wrist_range"] = dict(margins_m=room.tolist(), minimum_m=float(room.min()),
                    pose_count=len(room), check="necessary_only", body_checked=False)
            return plan

        try:
            for prop in proposals(hand, scene, q):
                if monotonic() >= deadline:
                    stopped = "budget_exhausted"
                    break
                starts += 1
                try:
                    key = equation_key(scope, q, prop) if shared is not None else None
                    if shared is not None and key in shared:
                        t, active, report = deepcopy(shared[key])
                        reused += 1
                    else:
                        fit = self.fit(hand, scene, q, prop, deadline, reach=control)
                        t, active, report = fit.solve()
                        if shared is not None and len(shared) < 128 and monotonic() < deadline:
                            shared[key] = deepcopy((t, active, report))
                    c = self.kernel._candidate(hand, scene, q, prop, t, active, report)
                    if monotonic() >= deadline:
                        stopped = "budget_exhausted"
                        break
                    plans.append(measure(c))
                except Rejection as e:
                    if e.status == "budget_exhausted":
                        stopped = "budget_exhausted"
                        break
                    if e.status != "no_solution":
                        raise
                    reasons[e.reason] += 1
                if enough(plans, config, duplicates):
                    stopped = "early_capacity"
                    break
        except Rejection as e:
            return dict(e.receipt(starts=starts), motion_authorized=False, **budget.receipt())
        def order(plan):
            margin = plan["preview"]["wrist_range"]["minimum_m"]
            # Only give local preference among equally viable range classes.
            return (margin < 0, -min(margin, reserve_m), -plan["preview"]["rank_score"])
        chosen = []
        for c in sorted(plans, key=order):
            if monotonic() >= deadline:
                stopped = "budget_exhausted"
                break
            if any(duplicates(c, old) for old in chosen):
                continue
            chosen.append(self.archive.store(q, scene.binding, c))
            if len(chosen) >= config["max_candidates"]:
                break
        if monotonic() >= deadline:
            stopped = "budget_exhausted"
        return dict(status="budget_exhausted" if stopped == "budget_exhausted" else
                    "completed" if chosen else "no_solution", starts=starts, stop_reason=stopped,
                    failures=dict(reasons), reused=reused, candidate_count=len(chosen), candidates=chosen,
                    context_sha256=digest(metadata), search_complete=stopped=="exhausted_starts",
                    physics_advanced=False, motion_authorized=False, **budget.receipt())
