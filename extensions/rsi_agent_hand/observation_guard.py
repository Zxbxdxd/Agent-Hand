"""Fresh-evidence control for a single pressure-optional observation stream.

No actuator, I/O, simulation or clock calls. A consumer must call poll at its
own control rate, even while camera packets are missing. A positive result can
only support a bounded pose correction in a higher layer. It is never proof of
contact, successful transport or authority to drive a device.
"""

from __future__ import annotations

from .common import require, scalar
from .sensors import Observer


class ObservationGuard:
    """Require a pair of consecutive positive exposures and expire them by age.

    Uses the same monotonic seconds as Observer. It owns the observer, so
    packets and reconciliations must be submitted through this instance.
    Kept separately from the underlying channel's instantaneous estimate.
    """

    def __init__(self, profile, calibration, limits, *, verify_receipt=None):
        self._stream = Observer(
            profile, calibration, limits, verify_receipt=verify_receipt
        )
        self._clock = -1.0
        self._reset("awaiting_baseline")

    def _reset(self, reason):
        self._until = -1.0
        self._binding = None
        self._id = None
        self._positive = 0
        self._reason = reason

    def _advance(self, now):
        try:
            t = scalar(now, "now_s", 0.0)
            require(t >= self._clock, "time_regression", "stale_observation")
        except ValueError:
            self._stream.clear_track()
            self._reset("invalid_clock")
            raise
        self._clock = t
        if self._until >= 0.0 and t >= self._until:
            self._stream.clear_track()
            self._reset("sample_expired")
        return t

    def _view(self):
        latched = self._stream.inhibit is not None
        return {
            "correction_permitted": not latched and self._positive == 2,
            "sample_valid_until_s": None if self._until < 0.0 else self._until,
            "command_id": self._id,
            "reason": "reconcile" if latched else self._reason,
            "latched": latched,
            "replay_allowed": False,
            "task_success": None,
            "can_send_hardware": False,
        }

    def poll(self, now, *, command_id):
        """Inspect one acknowledged command. An intervening ID revokes the old grant."""
        self._advance(now)
        if self._id is not None and (
            type(command_id) is not str or command_id != self._id
        ):
            self._stream.clear_track()
            self._reset("command_changed")
        return self._view()

    def reconcile(self, receipt, now):
        """Authenticated ledger only. No sample can survive reconciliation."""
        self._advance(now)
        self._reset("awaiting_reobservation")
        return self._stream.reconcile(receipt, now)

    def read(self, packet, now):
        t = self._advance(now)
        result = self._stream.read(packet, t)
        if not result["accepted"]:
            self._reset(result["reason"])
        else:
            source = result["source"]
            limits = self._stream.limits
            tv = source["camera"]["time_s"]
            binding = (
                result["unit"],
                result["side"],
                result["object_id"],
                result["phase"],
            )
            if binding != self._binding:
                self._reset("awaiting_baseline")
            self._binding = binding
            self._id = source["command"]["id"]
            # A missing optional channel does not renew the mandatory ones.
            self._until = min(
                tv + limits.max_camera_age_s,
                tv + limits.max_frame_gap_s,
                source["command"]["time_s"] + limits.max_command_age_s,
            )
            if t >= self._until:
                self._stream.clear_track()
                self._reset("sample_expired")
            elif not result["correction_permitted"]:
                self._positive = 0
                self._reason = (
                    result["decision"]
                    if result["decision"] != "track"
                    else "awaiting_baseline"
                )
            else:
                self._positive = min(self._positive + 1, 2)
                self._reason = "fresh" if self._positive == 2 else "confirm_next_frame"
        gate = self._view()
        result["instantaneous_follow_allowed"] = result["correction_permitted"]
        result["correction_permitted"] = gate["correction_permitted"]
        result["guard"] = gate
        return result
