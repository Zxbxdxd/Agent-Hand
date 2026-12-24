"""A short, optional palm retreat for previewing cylindrical side releases.

Units are SI. At the opening boundary, use the measured hand base and the
approved goal (never an object's actual pose). Zero Z and zero wrist rotation
commands. Does not issue commands, certify clearance or decide task success.
"""

from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True)
class PalmExit:
    dx: float
    dy: float
    wait: int
    rise: int
    hold_until: int = 24
    restore: int = 32

    def __post_init__(self):
        if not all(
            type(i) is int
            for i in (self.wait, self.rise, self.hold_until, self.restore)
        ):
            raise ValueError("invalid_exit_clock")
        if (
            not isinstance(self.dx, float)
            or not isinstance(self.dy, float)
            or not all(isfinite(i) for i in (self.dx, self.dy))
            or not 0 <= self.wait <= 8
            or not 6 <= self.rise <= 20
            or not self.wait + self.rise <= self.hold_until <= 32
            or not 20 <= self.restore <= 50
        ):
            raise ValueError("invalid_exit_curve")
        # Cubic smoothstep: derivative at most 1.5 per normalized interval.
        amount = hypot(self.dx, self.dy)
        if (
            amount > 0.0120000001
            or amount * 75 / min(self.rise, self.restore) > 0.1000000001
        ):
            raise ValueError("palm_speed_or_distance")

    @staticmethod
    def from_plan(hand_xy, goal_xy, *, travel_m, wait, rise):
        # Bias the direction only. A goal and an opening-hand registration are
        # mandatory, even if the requested additional displacement is zero.
        if (
            len(hand_xy) != 2
            or len(goal_xy) != 2
            or isinstance(travel_m, bool)
            or not 0 <= travel_m <= 0.012
            or not all(isfinite(x) for x in (*hand_xy, *goal_xy))
        ):
            raise ValueError("invalid_exit_geometry")
        x, y = (float(a) - float(b) for a, b in zip(hand_xy, goal_xy, strict=True))
        gap = hypot(x, y)
        if not 0.045 <= gap <= 0.19:
            raise ValueError("unsupported_grip_radius")
        return PalmExit(
            float(x / gap * travel_m), float(y / gap * travel_m), wait, rise
        )

    def delta(self, tick):
        if type(tick) is not int or tick < 0:
            raise ValueError("invalid_open_tick")
        u = max(
            0.0,
            min(
                1.0,
                (tick - self.wait) / self.rise,
                (self.hold_until + self.restore - tick) / self.restore,
            ),
        )
        w = u * u * (3 - 2 * u)
        return self.dx * w, self.dy * w
