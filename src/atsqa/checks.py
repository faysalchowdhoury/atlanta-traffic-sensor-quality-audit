"""Automated hourly data-quality checks.

Every check returns an hour-level boolean mask with the same shape as the
volumes, so downstream code can repair exactly the hours that failed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .loaders import DayData

CHECKS = ["missing", "stuck", "zero", "spike", "drop", "overcap"]


@dataclass(frozen=True)
class Thresholds:
    stuck_run: int = 4             # identical consecutive hours
    stuck_min_volume: float = 10   # ignore repeats of tiny night-time counts
    zero_min_baseline: float = 20  # a zero is suspicious only if traffic is normally there
    zero_min_hours: int = 2
    dead_day_volume: float = 100   # all-zero day on a sensor that normally exceeds this
    spike_mads: float = 6.0
    spike_ratio: float = 1.0       # excess over median, as a share of the median
    spike_min_excess: float = 100
    drop_ratio: float = 0.25       # below this share of the median
    drop_min_baseline: float = 100
    drop_min_hours: int = 2
    min_baseline_days: int = 4
    max_hourly: float = float("inf")  # set to ~2400 for single-lane sensors
    event_share: float = 0.20      # share of sensors low on one date => network event


def day_type(dates: pd.Series) -> np.ndarray:
    """0 = Mon-Thu, 1 = Fri, 2 = Sat, 3 = Sun."""
    dow = pd.DatetimeIndex(dates).day_of_week.to_numpy()
    return np.select([dow <= 3, dow == 4, dow == 5], [0, 1, 2], 3)


def baseline(data: DayData, t: Thresholds = Thresholds()) -> tuple[np.ndarray, np.ndarray]:
    """Median and MAD per sensor x day type x hour, aligned to the rows of ``data``."""
    keys = [data.meta.sensor_id.to_numpy(), day_type(data.meta.date)]
    frame = pd.DataFrame(data.hours)
    grouped = frame.groupby(keys)
    median = grouped.transform("median").to_numpy("float32")
    count = grouped.transform("count").to_numpy()
    mad = (frame - median).abs().groupby(keys).transform("median").to_numpy("float32")
    median = np.where(count >= t.min_baseline_days, median, np.nan)
    return median, mad


def stuck_mask(hours: np.ndarray, t: Thresholds = Thresholds()) -> np.ndarray:
    """Runs of ``stuck_run`` or more identical values of at least ``stuck_min_volume``."""
    out = np.zeros(hours.shape, dtype=bool)
    same = (hours[:, 1:] == hours[:, :-1]) & (hours[:, 1:] >= t.stuck_min_volume)
    need = t.stuck_run - 1
    for start in range(same.shape[1] - need + 1):
        hit = same[:, start:start + need].all(axis=1)
        out[hit, start:start + t.stuck_run] = True
    return out


def zero_mask(data: DayData, median: np.ndarray, t: Thresholds = Thresholds()) -> np.ndarray:
    """Zeros where traffic is normally present, plus dead (all-zero) days."""
    zeros = data.hours == 0
    suspicious = zeros & (median >= t.zero_min_baseline)
    suspicious &= (suspicious.sum(axis=1) >= t.zero_min_hours)[:, None]
    # Dead-day rule survives a sensor being broken so long that its median is zero.
    totals = pd.Series(np.nansum(data.hours, axis=1))
    typical = totals.groupby(data.meta.sensor_id.to_numpy()).transform("quantile", 0.9)
    dead = zeros.all(axis=1) & (typical.to_numpy() >= t.dead_day_volume)
    return suspicious | (dead[:, None] & zeros)


def spike_mask(hours, median, mad, t: Thresholds = Thresholds()) -> np.ndarray:
    excess = hours - median
    limit = np.maximum(t.spike_mads * 1.4826 * mad, t.spike_ratio * median)
    return (excess > limit) & (excess >= t.spike_min_excess)


def drop_mask(hours, median, t: Thresholds = Thresholds()) -> np.ndarray:
    low = (hours > 0) & (median >= t.drop_min_baseline) & (hours < t.drop_ratio * median)
    return low & (low.sum(axis=1) >= t.drop_min_hours)[:, None]


def run_checks(data: DayData, t: Thresholds = Thresholds(),
               holidays=()) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run all checks.

    Returns the sensor-day table (one boolean column per check, ``degraded``,
    ``regional_event``) and the hour-level masks. Holidays are exempt from the
    spike and drop checks. Dates when many sensors are low at once (snow,
    evacuation) are marked ``regional_event`` and their zero/drop flags cleared,
    because the road, not the sensor, changed.
    """
    median, mad = baseline(data, t)
    masks = {
        "missing": np.isnan(data.hours),
        "stuck": stuck_mask(data.hours, t),
        "zero": zero_mask(data, median, t),
        "spike": spike_mask(data.hours, median, mad, t),
        "drop": drop_mask(data.hours, median, t),
        "overcap": data.hours > t.max_hourly,  # physically implausible for the lane
    }
    dates = data.meta.date.to_numpy()
    holiday = data.meta.date.isin(pd.to_datetime(list(holidays))).to_numpy()
    for name in ("spike", "drop"):
        masks[name][holiday] = False

    low = (masks["zero"] | masks["drop"]).any(axis=1)
    by_date = pd.Series(low).groupby(dates).agg(["mean", "size"])
    events = by_date.index[(by_date["mean"] > t.event_share) & (by_date["size"] >= 10)]
    event = np.isin(dates, events.to_numpy())
    for name in ("zero", "drop"):
        masks[name][event] = False

    report = data.meta.copy()
    for name in CHECKS:
        report[name] = masks[name].any(axis=1)
    report["degraded"] = report[CHECKS].any(axis=1)
    report["regional_event"] = event
    report["holiday"] = holiday
    return report, masks
