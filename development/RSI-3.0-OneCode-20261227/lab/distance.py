"""A task-distance readout for engineering review, isolated from the judge and the robot."""
from decimal import Decimal
import math


def chair_travel(result):
    """2.00 m minimum, provisional 1% lower tolerance, no upper truncation.

    Keep chair seat and wheel base separate. No movement inferred from palms.
    Never promote this readout into the compound parking gate or a task pass.
    """
    target = Decimal('2.00')
    tolerance = Decimal('0.02')
    metrics = {}
    for key in ('wheel_m', 'seat_m'):
        v = result.get(key)
        if type(v) not in (int, float) or not math.isfinite(v):
            metrics[key] = dict(status='unknown', meets_distance=None)
            continue
        actual = Decimal(str(v))
        gap = target - actual
        status = 'reached' if gap <= 0 else ('within_tolerance' if gap <= tolerance else 'short')
        metrics[key] = dict(value_m=v, shortfall_mm=float(max(0, gap)*1000),
                            meets_distance=gap <= tolerance, status=status)
    complete = all(x['meets_distance'] is not None for x in metrics.values())
    return dict(protocol='chair-travel-review/1', criterion='minimum', target_m=float(target),
                tolerance_m=float(tolerance), provisional=True,
                minimum_m=float(target-tolerance), measurements=metrics,
                meets_distance=all(x['meets_distance'] for x in metrics.values()) if complete else None,
                strict_parking=(result.get('gates') or {}).get('parked_two_metres'),
                other_failed_gates=[k for k, v in (result.get('gates') or {}).items()
                                    if k!='parked_two_metres' and v is False])
