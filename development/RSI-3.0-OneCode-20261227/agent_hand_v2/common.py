"""Pure arithmetic, finite JSON, rigid transforms and monotonic computation costs."""
from __future__ import annotations

import hashlib
import math
from time import perf_counter_ns

import numpy as np

from rsi_code.contracts import canonical, clone, digest


class Decline(Exception):
    def __init__(self, reason, status="invalid_request", *, missing=(), **details):
        self.reason, self.status = reason, status
        self.missing, self.details = list(missing), details
        super().__init__(reason)


def check(condition, reason, status="invalid_request", **details):
    if not condition:
        raise Decline(reason, status, **details)


def evidence(condition, reason, *missing):
    check(condition, reason, "insufficient_evidence", missing=missing or [reason])


def bound(condition, reason="stale_binding"):
    check(condition, reason, "stale_binding")


def finite(x):
    return type(x) in (int, float) and -1e100 < x < 1e100 and math.isfinite(x)


def number(x, low=-math.inf, high=math.inf):
    check(finite(x) and low <= x <= high, "numeric_range")
    return float(x)


def vec(x, n=3):
    check(isinstance(x, (tuple, list)) and len(x) == n and all(finite(y) for y in x),
          "invalid_vector")
    return np.asarray(x, dtype=float)


def unit(x):
    a = vec(x)
    check(abs(np.linalg.norm(a) - 1.) < 1e-5, "unit_direction_required")
    return a


def pose(x):
    check(isinstance(x, (tuple, list)) and len(x) == 4, "transform_shape")
    a = np.array([vec(row, 4) for row in x])
    r = a[:3, :3]
    check(np.max(np.abs(a[3] - [0, 0, 0, 1])) < 1e-8 and
          np.max(np.abs(r.T @ r - np.eye(3))) < 1e-5 and abs(np.linalg.det(r) - 1) < 1e-5,
          "invalid_rotation_or_transform")
    return a


def xyzw(q, order="xyzw"):
    x, y, z, w = vec(q, 4)
    check(order == "xyzw" and abs(np.linalg.norm(q) - 1) < 1e-6, "quaternion_order_or_norm")
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def rigid(pos, q):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = xyzw(q), vec(pos)
    return t


def inv(a):
    x = np.eye(4)
    x[:3, :3] = a[:3, :3].T
    x[:3, 3] = -x[:3, :3] @ a[:3, 3]
    return x


def angle(r):
    return math.acos(min(1., max(-1., float((np.trace(r[:3, :3]) - 1.) / 2.))))


def twist(axis, pivot, rad):
    u, p = unit(axis), vec(pivot)
    s = np.array([[0., -u[2], u[1]], [u[2], 0., -u[0]], [-u[1], u[0], 0.]])
    t = np.eye(4)
    t[:3, :3] += math.sin(rad) * s + (1 - math.cos(rad)) * s @ s
    t[:3, 3] = p - t[:3, :3] @ p
    return t


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Budget:
    """Only a child of the host budget. A new request cannot extend its parent's deadline."""

    def __init__(self, milliseconds, *, deadline_ns=None, clock=perf_counter_ns):
        self.clock = clock
        self.start = clock()
        self.end = self.start + int(number(milliseconds, 0, 3_600_000) * 1e6)
        if deadline_ns is not None:
            self.end = min(self.end, deadline_ns)

    def remaining(self):
        return max(0., (self.end - self.clock()) / 1e6)

    def require(self):
        check(self.remaining() > 0, "budget_exhausted", "budget_exhausted")

    def receipt(self):
        now = self.clock()
        return dict(elapsed_ms=round((now - self.start)/1e6, 6),
                    budget_ms=max(0., (self.end - self.start)/1e6),
                    budget_remaining_ms=max(0., (self.end - now)/1e6),
                    deadline_exceeded=now >= self.end)
