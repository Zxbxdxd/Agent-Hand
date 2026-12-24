"""Capability boundary for the candidate worker; never exports evaluator state."""

from __future__ import annotations

import base64
import copy
import json

from cola_cap.task import SIDES
from rsi_sim2real.registration_evidence import palm_tracking

from .motion import Coordinator, pose_entry, summary


def serve(p, send, requests):
    from contextlib import ExitStack

    with ExitStack() as resources:
        return _serve(p, send, requests, resources)


def _serve(p, send, requests, resources):
    pair = None
    driver = Coordinator(p)

    def observation():
        sensed = p.sense()
        for s in SIDES:
            sensed["hands"][s]["goal"] = pose_entry(driver.goal[s])
        obj = (
            dict(status="unobserved")
            if not p.view
            else dict(last, status="captured", stale=p.stamp != p.command_count)
        )
        # Only the task completion bit may leave the private judge. Method
        # progress is derived solely from executed public B74 requests.
        method = {s for s, _ in p.executed} == set(SIDES) and {k for _, k in p.executed} == {
            "bottle",
            "cap",
        }
        return dict(
            time_s=sensed["time_s"],
            robot=sensed,
            vision=obj,
            task=dict(
                id="cola_cap",
                success=bool(p.host.report()["physical_success"]),
                method_success=dict(observed_agent_hand_b74=method),
            ),
        )

    last = {}
    hand_info = {
        s: {k: p.info["joints"][s][k] for k in ("active", "lower_rad", "upper_rad", "speed_rad_s")}
        for s in SIDES
    }
    send(dict(kind="ready", observation=observation(), profiles=hand_info, episode=p.host.episode))
    for line in requests:
        packet = json.loads(line)
        command = packet["command"]
        if command == "close":
            return
        if p.host.failure:
            raise RuntimeError("terminal guard")
        args = packet["args"]
        start = p.host.d.time
        phase = p.command_count
        payload = {}
        output = None
        try:
            if command == "observe" and args.get("mode") == "capture":
                last = p.frame("visual_%d" % p.host.captures)
                output = (p.frames[last["frame_id"]] / "rgb.png").read_bytes()
            elif command == "hand_pair_candidates":
                from rsi_agent_hand.pair_solver import PairSolver

                from .cola_pair import check_axis, generate

                for side in SIDES:
                    check_axis(args[side])
                if pair is None:
                    if p.stamp is None or p.stamp != p.command_count:
                        raise ValueError("current pair observation required")

                    def open_pair():
                        return resources.enter_context(
                            PairSolver(p.solver, p.host.root / "hands", parallel=True)
                        )

                    pair = p.during("generate", open_pair)
                payload = generate(p, pair, args)
            elif command == "hand_candidates":
                payload = summary(p, p.generate(args))
            elif command == "plan_bimanual":
                from rsi_sim2real.paired_planner import compare

                payload = compare(driver, args)
            elif command in ("preview_bimanual", "move_bimanual"):
                payload = driver.apply(args["waypoints"], command == "preview_bimanual")
            elif command == "hold_pose":
                t = float(args["seconds"])
                if not 0.02 <= t <= 10.0:
                    raise ValueError("duration outside .02..10 seconds")
                for _ in range(round(t / 0.02)):
                    p.tick("hold_pose", p.q, p.f, active=False)
            elif command == "change_stance":
                from .walk import shift

                payload = shift(p, driver, args)
            else:
                raise ValueError("unsupported skill")
            payload.update(status="completed", completed=True)
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
            if p.host.failure:
                raise
            if p.clock.failed:
                raise
            payload = dict(completed=True, status="declined", declined=True, reason=str(error)[:250])
        p.calls += 1
        payload.update(
            observation=observation(),
            physical_state_changed=p.command_count > phase,
            physics_advanced=p.host.d.time > start,
            simulation_s=p.host.d.time - start,
        )
        if command in ("move_bimanual", "hold_pose") and not payload.get("declined"):
            payload["tracking"] = palm_tracking(driver.goal, payload["observation"]["robot"]["hands"])
        p.events.append(
            dict(type="tool", seq=p.calls, method=command, args=copy.deepcopy(args), response=payload)
        )
        send(
            dict(
                kind="reply",
                seq=p.calls,
                result=payload,
                rgb=base64.b64encode(output).decode("ascii") if output is not None else None,
            )
        )
