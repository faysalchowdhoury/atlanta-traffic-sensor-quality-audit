"""Screening estimate of how bad counts move signal timing, delay, VMT and CO2.

Each station-direction is treated as the main approach of a two-phase signal.
This is a transparent sensitivity model (Webster cycle length + HCM control
delay), not a calibrated corridor simulation and not MOVES or AEEMAT.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .checks import day_type
from .loaders import DayData


@dataclass(frozen=True)
class SignalModel:
    sat_flow: float = 1800          # veh/h/lane
    cross_lanes: int = 2
    cross_flow_ratio: float = 0.20  # fixed cross-street v/s
    lost_time: float = 8            # s per cycle
    min_green: float = 10           # s
    min_cycle: float = 60
    max_cycle: float = 150
    analysis_h: float = 1.0
    idle_gal_per_h: float = 0.25    # light-duty idle fuel use (assumption)
    kg_co2_per_gal: float = 8.887   # EPA, gasoline
    segment_miles: float = 0.5      # approach segment for VMT
    kg_co2_per_mile: float = 0.400  # EPA typical passenger vehicle


def timing(volume, lanes, m: SignalModel = SignalModel()):
    """Cycle and main-street green (s) designed for ``volume`` veh/h."""
    y = np.asarray(volume, float) / (m.sat_flow * lanes)
    total = np.minimum(y + m.cross_flow_ratio, 0.95)
    cycle = np.clip((1.5 * m.lost_time + 5) / (1 - total), m.min_cycle, m.max_cycle)
    usable = cycle - m.lost_time
    green = np.clip(usable * y / (y + m.cross_flow_ratio), m.min_green, usable - m.min_green)
    return cycle, green


def control_delay(volume, cycle, green, lanes, m: SignalModel = SignalModel()):
    """HCM control delay in s/veh (uniform + incremental, pretimed, isolated)."""
    volume = np.asarray(volume, float)
    g_c = green / cycle
    capacity = m.sat_flow * lanes * g_c
    x = volume / capacity
    d1 = 0.5 * cycle * (1 - g_c) ** 2 / (1 - np.minimum(x, 1) * g_c)
    T = m.analysis_h
    d2 = 900 * T * ((x - 1) + np.sqrt((x - 1) ** 2 + 4 * x / (capacity * T)))
    return d1 + d2


def intersection_delay_veh_h(volume, lanes, cycle, green, m: SignalModel = SignalModel()):
    """Vehicle-hours of delay in one hour on the main and cross approaches."""
    cross_volume = m.cross_flow_ratio * m.sat_flow * m.cross_lanes
    main = volume * control_delay(volume, cycle, green, lanes, m)
    cross_green = cycle - m.lost_time - green
    cross = cross_volume * control_delay(cross_volume, cycle, cross_green, m.cross_lanes, m)
    return (main + cross) / 3600


def approaches(data: DayData, masks: dict[str, np.ndarray],
               min_baseline_days: int = 4) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Sum lanes into station-direction-days and estimate a repaired series.

    Only complete days are kept (every lane reported every hour). An hour with any
    flagged lane is replaced by the typical *approach total* for that day type and
    hour. Repairing lane by lane would count vehicles twice whenever traffic moves
    from a blocked or failed lane into its neighbour.
    """
    keys = [data.meta.station_id.to_numpy(), data.meta.direction.to_numpy(),
            data.meta.date.to_numpy()]
    lanes_today = pd.Series(1, index=range(len(data))).groupby(keys).sum()
    total = pd.DataFrame(data.hours).groupby(keys).sum(min_count=1)
    n_nan = pd.DataFrame(np.isnan(data.hours)).groupby(keys).sum()
    bad = np.logical_or.reduce(list(masks.values()))
    flagged = pd.DataFrame(bad).groupby(keys).sum().to_numpy() > 0

    meta = total.index.to_frame(index=False)
    meta.columns = ["station_id", "direction", "date"]
    meta["lanes"] = lanes_today.to_numpy()
    usual = meta.groupby(["station_id", "direction"]).lanes.transform("max")
    keep = ((meta.lanes == usual) & (n_nan.to_numpy().sum(axis=1) == 0)).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    recorded, flagged = total.to_numpy("float64")[keep], flagged[keep]

    groups = [meta.station_id.to_numpy(), meta.direction.to_numpy(), day_type(meta.date)]
    grouped = pd.DataFrame(recorded).groupby(groups)
    typical = np.where(grouped.transform("count") >= min_baseline_days,
                       grouped.transform("median"), np.nan)
    repaired = np.where(flagged & ~np.isnan(typical), typical, recorded)
    return meta, recorded, repaired


def evaluate(meta: pd.DataFrame, recorded: np.ndarray, repaired: np.ndarray,
             m: SignalModel = SignalModel()) -> pd.DataFrame:
    """Daily totals per approach, as recorded versus QA-repaired.

    ``excess_delay_vh`` is the extra delay when timing designed from the recorded
    counts serves the repaired traffic, compared with timing designed from the
    repaired counts.
    """
    lanes = meta.lanes.to_numpy()[:, None]
    c_rec, g_rec = timing(recorded, lanes, m)
    c_rep, g_rep = timing(repaired, lanes, m)
    delay_rec = intersection_delay_veh_h(recorded, lanes, c_rec, g_rec, m)
    delay_rep = intersection_delay_veh_h(repaired, lanes, c_rep, g_rep, m)
    delay_mis = intersection_delay_veh_h(repaired, lanes, c_rec, g_rec, m)

    out = meta.copy()
    for tag, volume, delay in (("rec", recorded, delay_rec), ("rep", repaired, delay_rep)):
        out[f"volume_{tag}"] = volume.sum(axis=1)
        out[f"delay_vh_{tag}"] = delay.sum(axis=1)
        out[f"vmt_{tag}"] = volume.sum(axis=1) * m.segment_miles
        out[f"co2_kg_{tag}"] = (out[f"vmt_{tag}"] * m.kg_co2_per_mile
                                + out[f"delay_vh_{tag}"] * m.idle_gal_per_h * m.kg_co2_per_gal)
    out["excess_delay_vh"] = (delay_mis - delay_rep).sum(axis=1)
    out["changed"] = ~np.isclose(recorded, repaired).all(axis=1)
    return out
