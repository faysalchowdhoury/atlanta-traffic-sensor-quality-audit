"""The two audits behind the figures. Each writes small, committed result files."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from . import checks, health, impact, loaders

ROOT = Path(__file__).resolve().parents[2]
GA_FILE = ROOT / "data" / "sample" / "atlanta_arterials_2025.csv.gz"
VIC_FILE = ROOT / "data" / "raw" / "vic_scats_2026_10.zip"
RESULTS = ROOT / "results"

# Daylight-saving changeover (Sun 4 Oct 2026). On these two dates every detector
# reports short records with no alarm: a clock artifact, not a sensor fault.
VIC_EXCLUDE = ("2026-10-03", "2026-10-04")
VIC_ACTIVE_VOLUME = 500  # 90th-percentile veh/day; drops unwired detector slots
# Both sources report one lane per sensor, so a capacity ceiling applies.
LANE_CAPACITY = 2400  # veh/h/lane
GA_THRESHOLDS = checks.Thresholds(max_hourly=LANE_CAPACITY)
VIC_THRESHOLDS = checks.Thresholds(min_baseline_days=3, max_hourly=LANE_CAPACITY)  # one month

LOOSE = dict(stuck_run=6, zero_min_hours=3, spike_mads=8, spike_ratio=1.5,
             spike_min_excess=150, drop_ratio=0.15)
STRICT = dict(stuck_run=3, zero_min_hours=1, spike_mads=4, spike_ratio=0.5,
              spike_min_excess=50, drop_ratio=0.35)


def _write_json(name: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=2) + "\n")


def us_holidays(data: loaders.DayData):
    return USFederalHolidayCalendar().holidays(data.meta.date.min(), data.meta.date.max())


def audit_georgia(path=GA_FILE) -> dict:
    """Quality checks, completeness and downstream impact for the Atlanta extract."""
    data = loaders.load(path)
    report, masks = checks.run_checks(data, GA_THRESHOLDS, holidays=us_holidays(data))

    meta, recorded, repaired = impact.approaches(data, masks)
    daily = impact.evaluate(meta, recorded, repaired)
    changed = daily[daily.changed]
    totals = {}
    for key in ("volume", "vmt", "delay_vh", "co2_kg"):
        rec, rep = float(daily[f"{key}_rec"].sum()), float(daily[f"{key}_rep"].sum())
        totals[key] = dict(recorded=rec, repaired=rep, pct_diff=100 * (rec - rep) / rep)
    pct = lambda key: 100 * (changed[f"{key}_rec"] - changed[f"{key}_rep"]) / changed[f"{key}_rep"]
    spread = {key: dict(p05=float(pct(key).quantile(0.05)), p95=float(pct(key).quantile(0.95)),
                        min=float(pct(key).min()), max=float(pct(key).max()),
                        over_5pct=int((pct(key).abs() > 5).sum()))
              for key in ("volume", "delay_vh", "co2_kg")}

    days = (data.meta.date.max() - data.meta.date.min()).days + 1
    expected = data.meta.sensor_id.nunique() * days
    summary = {
        "stations": int(data.meta.station_id.nunique()),
        "lanes": int(data.meta.sensor_id.nunique()),
        "lane_days": int(len(data)),
        "expected_lane_days": int(expected),
        "completeness_pct": 100 * len(data) / expected,
        "lane_days_by_check": {c: int(report[c].sum()) for c in checks.CHECKS},
        "degraded_lane_days": int(report.degraded.sum()),
        "regional_event_dates": sorted({str(d.date()) for d in report[report.regional_event].date}),
        "approach_days": int(len(daily)),
        "approach_days_changed_by_repair": int(len(changed)),
        "totals": totals,
        "affected_day_pct_diff": spread,
        "excess_delay_vh_from_bad_timing": float(daily.excess_delay_vh.sum()),
        "model": impact.SignalModel().__dict__,
    }
    _write_json("georgia_summary.json", summary)
    daily[daily.changed].to_csv(RESULTS / "georgia_affected_approach_days.csv", index=False,
                                float_format="%.3f")
    health.mismatch_scores(report.assign(healthy=True)).to_csv(
        RESULTS / "georgia_lane_scores.csv", index=False, float_format="%.4f")
    return summary


def audit_victoria(path=VIC_FILE) -> dict:
    """Controller health log versus actual counts on signal detectors."""
    data = loaders.load(path)
    detectors_total = int(data.meta.sensor_id.nunique())
    data = data.subset(~data.meta.date.isin(pd.to_datetime(list(VIC_EXCLUDE))))
    daily_total = pd.Series(np.nansum(data.hours, axis=1))
    typical = daily_total.groupby(data.meta.sensor_id.to_numpy()).transform("quantile", 0.9)
    data = data.subset(typical.to_numpy() >= VIC_ACTIVE_VOLUME)

    def audit(t):
        report, masks = checks.run_checks(data, t)
        report["healthy"] = health.scats_health(report)
        return report, masks

    report, masks = audit(VIC_THRESHOLDS)
    summary = health.summarize(report)
    table = health.confusion(report)
    healthy = report.healthy.to_numpy()
    fault_hours = masks["missing"][~healthy].sum(axis=1)
    signature = (report.stuck | report.zero)[report.healthy]

    sensitivity = {}
    for name, t in (("loose", replace(VIC_THRESHOLDS, **LOOSE)), ("default", VIC_THRESHOLDS),
                    ("strict", replace(VIC_THRESHOLDS, **STRICT))):
        sensitivity[name] = health.summarize(audit(t)[0])["degraded_share_of_healthy"]

    scores = health.mismatch_scores(report)
    summary.update({
        "detectors_in_file": detectors_total,
        "detectors_active": int(report.sensor_id.nunique()),
        "days": int(report.date.nunique()),
        "excluded_dates": list(VIC_EXCLUDE),
        "confusion": {row: {col: int(v) for col, v in table.loc[row].items()} for row in table.index},
        "healthy_with_stuck_or_zero": int(signature.sum()),
        "fault_days_with_at_most_2_bad_hours": float((fault_hours <= 2).mean()),
        "detectors_with_any_mismatch": int((scores.mismatch_score > 0).sum()),
        "detectors_mismatched_20pct_plus": int((scores.mismatch_score >= 0.2).sum()),
        "sensitivity_degraded_share_of_healthy": sensitivity,
    })
    _write_json("victoria_summary.json", summary)
    scores.head(200).to_csv(RESULTS / "victoria_top_mismatch_detectors.csv", index=False,
                            float_format="%.4f")

    # Illustration for figure 2: the healthy-log detector-day with most impossible hours.
    over = masks["overcap"].sum(axis=1) * healthy
    summary["healthy_overcap_days"] = int((over > 0).sum())
    summary["healthy_overcap_detectors"] = int(report.sensor_id[over > 0].nunique())
    _write_json("victoria_summary.json", summary)
    if over.any():
        i = int(np.argmax(over * 1e7 + np.nansum(data.hours, axis=1)))
        pd.DataFrame({"sensor_id": data.meta.sensor_id[i], "date": str(data.meta.date[i].date()),
                      "hour": range(24), "recorded": data.hours[i], "capacity": LANE_CAPACITY,
                      "alarms": data.meta.alarms[i], "records": data.meta.records[i]}).to_csv(
            RESULTS / "victoria_example_day.csv", index=False)
    return summary
