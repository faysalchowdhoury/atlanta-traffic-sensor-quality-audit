"""Command line: ``python -m atsqa {reproduce,figures,audit}``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import checks, health, loaders


def audit_file(args) -> None:
    kwargs = {}
    if args.format == "generic":
        kwargs = dict(station_col=args.station_col, time_col=args.time_col,
                      volume_col=args.volume_col, sensor_col=args.sensor_col)
    data = loaders.load(args.input, fmt=args.format, **kwargs)
    limit = args.max_lane_volume or float("inf")
    report, _ = checks.run_checks(data, checks.Thresholds(max_hourly=limit))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    log = None
    if args.health_log:
        log = health.attach_health(report, loaders.load_health_log(args.health_log))
    elif "alarms" in report.columns:
        log = report.assign(healthy=health.scats_health(report))

    report.to_csv(out / "sensor_day_flags.csv", index=False)
    summary = {"sensor_days": len(report),
               "degraded_sensor_days": int(report.degraded.sum()),
               "by_check": {c: int(report[c].sum()) for c in checks.CHECKS}}
    if log is not None:
        if log.empty:
            raise SystemExit("health log shares no sensor_id/date with the counts")
        summary["health"] = health.summarize(log)
        health.mismatch_scores(log).to_csv(out / "mismatch_scores.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="atsqa", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reproduce", help="run both audits and draw the figures")
    sub.add_parser("figures", help="redraw figures from committed data and results")
    a = sub.add_parser("audit", help="run the checks on your own count file")
    a.add_argument("input")
    a.add_argument("--format", default="auto", choices=["auto", "tmas", "dot", "scats", "generic"])
    a.add_argument("--health-log", help="CSV with sensor_id,date,status")
    a.add_argument("--station-col", default="station_id")
    a.add_argument("--time-col", default="timestamp")
    a.add_argument("--volume-col", default="volume")
    a.add_argument("--sensor-col", help="lane/detector column, if any")
    a.add_argument("--max-lane-volume", type=float,
                   help="flag hours above this (e.g. 2400) when each sensor is one lane")
    a.add_argument("--out", default="audit_output")
    args = parser.parse_args(argv)

    if args.command == "audit":
        audit_file(args)
        return

    from . import figures, pipeline
    if args.command == "reproduce":
        g = pipeline.audit_georgia()
        print(f"Georgia: {g['degraded_lane_days']:,} of {g['lane_days']:,} lane-days flagged")
        if pipeline.VIC_FILE.exists():
            v = pipeline.audit_victoria()
            print(f"Victoria: {v['degraded_share_of_healthy']:.2%} of healthy detector-days flagged")
        else:
            print("Victoria raw file not found (run scripts/download_data.py); "
                  "keeping the committed results.")
    figures.make_all()
    print("figures written to assets/")
