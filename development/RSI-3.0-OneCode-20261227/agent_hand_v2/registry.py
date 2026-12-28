"""Host-only, bounded reference store. There is intentionally no addressable device here."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
import json
import re
from threading import RLock

from . import SIDES
from .common import bound, canonical, check, clone, digest, evidence, pose

HEX = re.compile("[0-9a-f]{64}")
CHANNELS = ("program", "tools", "solver", "scene", "left_model", "right_model",
            "left_calibration", "right_calibration", "feedback")


@dataclass(frozen=True)
class Binding:
    session: str
    program: str
    tools: str
    solver: str
    scene: str
    left_model: str
    right_model: str
    left_calibration: str
    right_calibration: str
    feedback: str
    frame: str
    observation: str
    state: int
    world: str
    generation: int = 0

    def __post_init__(self):
        check(all(isinstance(getattr(self, k), str) and HEX.fullmatch(getattr(self, k))
                  for k in CHANNELS), "invalid_digest")
        check(all(type(x) is str and x for x in (self.session, self.frame, self.observation, self.world)),
              "incomplete_binding")
        check(type(self.state) is int and self.state >= 0 and type(self.generation) is int
              and self.generation >= 0, "state_version")

    def key(self):
        return digest(asdict(self))

    def comparable(self, other):
        return all(getattr(self, k) == getattr(other, k) for k in (*CHANNELS, "session", "world"))


@dataclass(frozen=True)
class Record:
    kind: str
    binding: Binding
    value: str


class Registry:
    """Trusted Toolkit ingestion only. A request never inserts observations or authorization."""

    def __init__(self, binding, capacity=1024, *, domain="simulation"):
        check(type(capacity) is int and 16 <= capacity <= 16384, "record_limit")
        check(domain in ("fixture", "simulation"), "unsupported_capability", "unsupported_capability")
        self.domain = domain
        self._latest = {}
        self._time = {}
        self._retired_epochs = set()
        self._epochs = {}
        self._binding = binding
        self._records = OrderedDict()
        self._lock = RLock()
        self._capacity = capacity
        self._disposition = None
        self._revision = 0
        self._seen = set()
        self._frames = {binding.frame: binding.state}
        self._exposed = {binding.state: binding.frame}

    @property
    def binding(self):
        return self._binding

    @property
    def disposition(self):
        return self._disposition

    def tick(self, clock, ns):
        """A host clock notification, not a new action or image."""
        with self._lock:
            check(type(ns) is int and ns >= self._time.get(clock, 0), "clock_mismatch")
            self._time[clock] = ns

    def invalidate(self, reason):
        with self._lock:
            self._disposition = reason
            self._revision += 1

    def transition(self, *, state, frame, observation, **changes):
        """Notification of an actual host transition. Never obtains a new frame."""
        with self._lock:
            old = self.binding
            check(self._disposition is None, "session_closed", "stale_binding")
            check(not (set(changes) - set(CHANNELS) - {"world"}), "bad_transition")
            bound(state >= old.state and (frame == old.frame) == (observation == old.observation))
            bound(self._exposed.get(state, frame) == frame, "duplicate_exposure")
            planned = replace(old, state=state, frame=frame, observation=observation,
                              generation=old.generation+1, **changes)
            if frame != old.frame:
                bound(frame not in self._frames and state not in self._exposed, "duplicate_exposure")
                self._frames[frame] = state
                self._exposed[state] = frame
            self._binding = planned
            self._revision += 1
            return self.binding

    @staticmethod
    def _key(kind, ref, binding):
        # Scene names repeat across captures. Candidate and evidence IDs never rebind.
        if kind in {"object", "profile", "axis", "path", "support", "target", "arm_geometry"}:
            return kind, binding.generation, ref
        return kind, ref

    def publish(self, kind, ref, data, *, expected=None):
        with self._lock:
            if expected is not None:
                bound(expected == self.binding)
            check(isinstance(data, dict) and type(ref) is str and 0 < len(ref) <= 192,
                  "invalid_record")
            raw = canonical(data)
            check(len(raw) <= 2**21, "oversize_record")
            doc = json.loads(raw)
            key = self._key(kind, ref, self.binding)
            old = self._records.get(key)
            if old and old.binding == self.binding and old.value == raw:
                return ref
            # Opaque IDs may never be rebound, including after eviction.
            bound(key not in self._seen, "reference_reused")
            check(len(self._seen) < self._capacity*64, "session_capacity", "budget_exhausted")
            if kind == "object":
                bound(self._frames.get(self.binding.frame) == self.binding.state, "capture_required")
                bound(doc["observation_id"] == self.binding.observation and doc["frame_id"] == self.binding.frame)
                bound(doc["object_id"] == ref and doc["instance_id"] and doc["cad_sha256"]
                      and HEX.fullmatch(doc["cad_sha256"]), "object_identity")
                check(doc["source"] == "sam3_wapr_rgbd" and doc["calibration"] == "current"
                      and doc["pose_source"] == "current" and doc["depth_ns"] == doc["frame_ns"],
                      "registration_missing", "insufficient_evidence")
                pose(doc["world_T_object"])
            if kind == "feedback":
                side, epoch = doc["side"], doc["grasp_epoch"]
                bound(side in SIDES and doc["domain"] == self.domain, "feedback_domain")
                check(type(epoch) is str and epoch, "grasp_epoch")
                previous = self._epochs.get(side)
                bound((side, epoch) not in self._retired_epochs, "retired_epoch")
                if previous and previous[0] == epoch:
                    bound(previous[1] == doc["instance_id"], "epoch_instance_changed")
                self.tick(doc["sync"]["paired_clock"], doc["now_ns"])
                if previous and previous[0] != epoch:
                    self._retired_epochs.add((side, previous[0]))
                self._epochs[side] = (epoch, doc["instance_id"])
                self._latest[side] = ref
                self._revision += 1
            if kind == "profile":
                bound(doc["domain"] in (self.domain, "geometry_only"), "profile_domain")
                side = doc["side"]
                bound(side in SIDES and doc["model_sha256"] == getattr(self.binding, side+"_model")
                      and digest(doc) == getattr(self.binding, side+"_calibration"), "profile_identity")
            self._records[key] = Record(kind, self.binding, raw)
            self._seen.add(key)
            if len(self._records) > self._capacity:
                self._records.popitem(last=False)
            return ref

    def view(self):
        with self._lock:
            return View(self, self.binding, self._revision)

    def commit(self, view):
        with self._lock:
            bound(self._revision == view.revision and self.binding == view.binding, "changed_during_compute")
            for clock, stamp in view.validity:
                evidence(self._time.get(clock, 0) <= stamp, "stale_feedback")
            for (kind, ref), value in view.pending.items():
                bound((kind, ref) not in self._seen or self._records.get((kind, ref)) ==
                      Record(kind, view.binding, canonical(value)), "reference_reused")
            for (kind, ref), value in view.pending.items():
                self.publish(kind, ref, value, expected=view.binding)


class View:
    """Optimistic read transaction. Never lock a sensor stream across a solve."""

    def __init__(self, registry, binding, revision):
        self.registry, self.binding, self.revision = registry, binding, revision
        self.pending = {}
        self.validity = []

    def until(self, clock, end_ns):
        with self.registry._lock:
            evidence(self.registry._time.get(clock, 0) <= end_ns, "stale_feedback")
        self.validity.append((clock, end_ns))

    def get(self, kind, ref, *, history=False, optional=False):
        if (kind, ref) in self.pending:
            return clone(self.pending[kind, ref])
        with self.registry._lock:
            row = self.registry._records.get(self.registry._key(kind, ref, self.binding))
        if optional and row is None:
            return None
        evidence(row is not None, kind + "_missing", kind)
        if kind in ("rules", "pair_policy"):
            bound(self.binding.comparable(row.binding), "calibration_or_context_changed")
        elif history:
            check(kind in {"feedback", "grip", "execution", "request", "preview"}, "history_forbidden")
            bound(self.binding.comparable(row.binding), "history_incomparable")
        else:
            bound(self.binding == row.binding)
        result = json.loads(row.value)
        if not history and kind in ("feedback", "grip"):
            latest = self.registry._latest.get(result["side"])
            bound(latest == (ref if kind == "feedback" else result["feedback_ref"]), "superseded_feedback")
            if kind == "grip":
                self.until(result["clock"], result["valid_until_ns"])
            else:
                self.until(result["sync"]["paired_clock"], result["now_ns"]+result["sync"]["max_age_ns"])
        return result

    def put(self, kind, data):
        ref = kind + "-" + digest([self.binding.key(), kind, data])
        self.pending[kind, ref] = clone(data)
        return ref

    def object(self, obj, *, side=None, bilateral=False):
        bound(obj["observation_id"] == self.binding.observation, "wrong_observation")
        row = self.get("object", obj["object_id"])
        bound(row["observation_id"] == obj["observation_id"])
        evidence(obj["region"] in row["regions"], "region_unregistered", obj["region"])
        for s in SIDES if bilateral else ([side] if side else []):
            evidence(row.get("hand_frames", {}).get(s) == row["frame_id"],
                     "hand_not_registered", s+"_hand")
        return row
