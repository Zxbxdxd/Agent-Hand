"""Two CPU lanes for one immutable pair of registered hand-planning snapshots.

Trusted, synchronous host only. Never pass a physics session or a policy to
the auxiliary process. The two geometric solutions grant no wrist permits.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from rsi_agent_hand.catalog import check_binding
from rsi_agent_hand.common import require
from rsi_agent_hand.intent import normalized
from rsi_agent_hand.provider import AgentHand

_LANE = None


def _init_lane(hands, destination):
    global _LANE
    _LANE = AgentHand(hands, destination)


def _profile():
    return _LANE.describe()


def _compute(provider, q, scene):
    # Candidate files are immutable. Visibility in the parent is committed
    # only after both independent results have passed full archive checks.
    staged = copy(provider)
    staged.archive = copy(provider.archive)
    staged.archive.allowed = set()
    staged.archive.approvals = {}
    return staged.generate(q, scene)


def _right(q, scene):
    return _compute(_LANE, q, scene)


def _inputs(items, stamp):
    require(set(items) == {"left", "right"}, "pair_requires_both_hands")
    frame, capture_time = stamp
    require(isinstance(frame, str) and frame, "missing_pair_frame")
    pair = {}
    for side in ("left", "right"):
        scene, args = items[side]
        binding = scene.binding
        check_binding(binding)
        require(binding["side"] == args.get("side") == side, "wrong_pair_side")
        require(scene.frame_time_s == capture_time and binding["identity"]["frame_id"] == frame,
                "different_pair_frame", "stale_observation")
        require(binding["identity"]["mesh_sha256"] == scene.surface.sha, "pair_mesh_mismatch", "source_mismatch")
        require(binding["source"] in ("sam3_wapr_rgbd", "p2_optical_rgbd"), "unregistered_pair_source")
        pair[side] = (normalized(args, binding, scene.surface.regions), scene)
    left, right = (items[k][0].binding for k in ("left", "right"))
    require(left["source"] == right["source"], "mixed_pair_sources")
    require(left["identity"]["object_id"] != right["identity"]["object_id"],
            "use_paired_grasp_for_shared_payload")
    return pair


class PairSolver:
    """One host-owned provider, at most one additional spawned CPU process."""

    def __init__(self, provider, directory, *, parallel=False):
        self.provider = provider
        self.directory = Path(directory).resolve()
        self.parallel = parallel
        self.pool = None
        self.profile = None
        self.active = False

    def __enter__(self):
        require(not self.active, "already_started")
        if self.parallel:
            root = self.provider.archive.root.resolve()
            require(root.name == "provider-archive", "invalid_archive")
            self.pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"),
                initializer=_init_lane, initargs=(self.directory, root.parent))
            try:
                # Submit initialization now, overlap it with local planning.
                # A caller may await warmup() at host startup if desired.
                self.profile = self.pool.submit(_profile)
            except BaseException:
                self.pool.shutdown(wait=True, cancel_futures=True)
                self.pool = None
                raise
        self.active = True
        return self

    def warmup(self):
        require(self.active, "use_pair_context")
        if self.profile is not None:
            require(self.profile.result() == self.provider.describe(),
                    "different_lane_profile", "source_mismatch")

    def __exit__(self, *exc):
        self.active = False
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
            self.profile = None

    def generate(self, items, current):
        """current() must return the trusted (frame_id, exposure_time) or
        reject on any intervening motion, restore, failure or registration change.
        """
        require(self.active, "use_pair_context")
        start = perf_counter()
        stamp = current()
        jobs = _inputs(items, stamp)
        pool = self.pool
        future = pool.submit(_right, *jobs["right"]) if pool is not None else None
        try:
            left = _compute(self.provider, *jobs["left"])
        except BaseException:
            if future is not None:
                future.cancel()
            raise
        self.warmup()
        right = future.result() if future is not None else _compute(self.provider, *jobs["right"])
        results = {"left": left, "right": right}
        require(current() == stamp, "pair_observation_changed", "stale_observation")
        if any(r.get("completed") is not True or not r.get("candidates") for r in results.values()):
            return {"completed": False, "physics_advanced": False,
                    "status": "no_pair", "sides": {k: {f: r.get(f) for f in
                    ("completed","status","reason","solve_ms","timeout")} for k, r in results.items()}}
        archive = copy(self.provider.archive)
        archive.allowed = set()
        archive.approvals = {}
        for side, r in results.items():
            q, scene = jobs[side]
            ids = [c["id"] for c in r["candidates"]]
            require(ids == r["rank"] and len(set(ids)) == len(ids), "inconsistent_rank")
            archive.allowed.update(ids)
            for c in r["candidates"]:
                archive.verify(c, scene.binding, request=q)
        require(current() == stamp, "pair_observation_changed", "stale_observation")
        self.provider.archive.allowed.update(archive.allowed)
        return {"completed": True, "physics_advanced": False, "status": "geometry_only",
                "frame_id": stamp[0], "parallel": self.parallel, "joint_preview_required": True,
                "sides": results, "wall_ms": round(1000*(perf_counter() - start), 3)}

