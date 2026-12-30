"""The three figures: 300 DPI, white background, Times New Roman throughout."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle

from . import checks, impact, loaders
from .pipeline import GA_FILE, GA_THRESHOLDS, RESULTS, ROOT, us_holidays

ASSETS = ROOT / "assets"
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e4e4e4"
BLUE, ORANGE, RED, GREEN = "#1f5a96", "#e08a1e", "#b2262b", "#3d7d4f"

# Figure text is Times New Roman; on systems without it, a metric-compatible
# clone is used rather than a sans-serif fallback.
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes"],
    "mathtext.fontset": "stix",
    "font.size": 14, "axes.titlesize": 15.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 14, "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5, "legend.fontsize": 12.5,
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
}


def _headline(fig, title: str, subtitle: str, source: str) -> None:
    fig.text(0.012, 0.985, title, fontsize=21, fontweight="bold", va="top")
    fig.text(0.012, 0.935, subtitle, fontsize=14, color=MUTED, va="top")
    fig.text(0.012, 0.012, source, fontsize=11, color=MUTED, va="bottom")


def _save(fig, name: str) -> None:
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name, dpi=300)
    plt.close(fig)


def _read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def figure1() -> None:
    """Station x day status and station x hour flag rate for the Atlanta extract."""
    data = loaders.load(GA_FILE)
    report, masks = checks.run_checks(data, GA_THRESHOLDS, holidays=us_holidays(data))
    summary = _read("georgia_summary.json")
    stations = sorted(data.meta.station_id.unique())
    dates = pd.date_range(data.meta.date.min(), data.meta.date.max())
    row = data.meta.station_id.map({s: i for i, s in enumerate(stations)}).to_numpy()
    col = (data.meta.date - dates[0]).dt.days.to_numpy()

    lanes = data.meta.groupby("station_id").sensor_id.nunique().reindex(stations).to_numpy()
    reported = np.zeros((len(stations), len(dates)))
    np.add.at(reported, (row, col), 1)
    status = np.where(reported == 0, 4, np.where(reported < lanes[:, None], 3, 0))
    # Later assignments win: event < volume anomaly < fault signature.
    for code, flag in ((5, report.regional_event), (1, report["spike"] | report["drop"] | report["overcap"]),
                       (2, report.stuck | report.zero | report.missing)):
        status[row[flag], col[flag]] = code

    colors = ["#dbe7f3", ORANGE, RED, "#8a8a8a", INK, "#7b5ea7"]
    labels = ["All lanes, no flag", "Volume anomaly", "Stuck / zero signature",
              "Some lanes absent", "No record", "Region-wide event day"]

    fig = plt.figure(figsize=(14, 8.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[3.1, 1], left=0.075, right=0.915,
                            top=0.83, bottom=0.2, wspace=0.07)
    ax = fig.add_subplot(grid[0])
    ax.imshow(status, aspect="auto", interpolation="nearest", cmap=ListedColormap(colors),
              norm=BoundaryNorm(range(len(colors) + 1), len(colors)))
    months = pd.date_range(dates[0], dates[-1], freq="MS")
    ax.set_xticks([(m - dates[0]).days for m in months], [m.strftime("%b") for m in months])
    ax.set_yticks(range(len(stations)), [s.lstrip("0") for s in stations])
    ax.set_ylabel("GDOT count station ID")
    ax.set_title("a. Daily status, 2025")
    ax.legend(handles=[Patch(facecolor=c, edgecolor="#999999", label=l)
                       for c, l in zip(colors, labels)],
              loc="upper left", bbox_to_anchor=(0, -0.07), ncol=3, frameon=False)

    bad = np.logical_or.reduce(list(masks.values()))
    hourly = pd.DataFrame(bad.astype(float)).groupby(row).mean().to_numpy() * 100
    ax2 = fig.add_subplot(grid[1])
    im = ax2.imshow(hourly, aspect="auto", interpolation="nearest", cmap="Reds",
                    vmin=0, vmax=max(1.0, float(np.quantile(hourly, 0.98))))
    ax2.set_xticks([0, 6, 12, 18, 23], ["00", "06", "12", "18", "23"])
    ax2.set_yticks([])
    ax2.set_xlabel("Hour of day")
    ax2.set_title("b. Share of hours flagged")
    bar = fig.colorbar(im, ax=ax2, fraction=0.06, pad=0.04, extend="max")
    bar.set_label("% of lane-hours flagged")

    _headline(fig, f"{summary['completeness_pct']:.1f}% of expected lane-days are present. "
                   "Present is not the same as correct.",
              f"{summary['stations']} metro Atlanta arterial count stations, {summary['lanes']} lanes: "
              f"{summary['degraded_lane_days']:,} of {summary['lane_days']:,} reported lane-days "
              "carry at least one flag",
              "Data: FHWA/BTS NTAD TMAS Volume 2025 (Georgia). Flags are screening results, "
              "not confirmed equipment faults.")
    _save(fig, "fig1_sensor_missingness_heatmap.png")


def figure2() -> None:
    """Controller health log against what the counts show."""
    s = _read("victoria_summary.json")
    table = s["confusion"]
    rows, cols = ["Log: healthy", "Log: fault"], ["Data: clean", "Data: degraded"]
    matrix = np.array([[table[r][c] for c in cols] for r in rows], dtype=float)

    fig = plt.figure(figsize=(14, 8.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], left=0.11, right=0.97,
                            top=0.8, bottom=0.13, wspace=0.34, hspace=0.6)
    ax = fig.add_subplot(grid[:, 0])
    notes = [["agree", "MISSED by the log"], ["alarm, data fine", "caught*"]]
    fills = [["#dbe7f3", "#f4c7c3"], ["#eeeeee", "#dbe7f3"]]
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fills[i][j], edgecolor="white", lw=3))
            share = matrix[i, j] / matrix[i].sum()
            ax.text(j + 0.5, i + 0.36, f"{int(matrix[i, j]):,}", ha="center", va="center",
                    fontsize=23, fontweight="bold", color=RED if (i, j) == (0, 1) else INK)
            ax.text(j + 0.5, i + 0.58, f"{share:.1%} of row", ha="center", va="center")
            ax.text(j + 0.5, i + 0.76, notes[i][j], ha="center", va="center", fontsize=12.5,
                    color=MUTED, style="italic")
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], ["Counts pass\nall checks", "Counts fail\n≥ 1 check"])
    ax.set_yticks([0.5, 1.5], ["Log says\nhealthy", "Log says\nfault"])
    ax.tick_params(length=0, labelsize=14)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("a. Detector-days: health log vs. counts", pad=12)

    ax2 = fig.add_subplot(grid[0, 1])
    by_check = s["healthy_degraded_by_check"]
    names = {"spike": "Spike", "drop": "Sharp drop", "zero": "Suspicious zeros", "stuck": "Stuck value",
             "overcap": "Over lane capacity"}
    order = sorted(names, key=lambda k: by_check[k])
    ax2.barh([names[k] for k in order], [by_check[k] for k in order], color=ORANGE, height=0.65)
    for y, k in enumerate(order):
        ax2.text(by_check[k], y, f"  {by_check[k]:,}", va="center")
    ax2.set_xlim(0, max(by_check.values()) * 1.18)
    ax2.set_title("b. What fails on \"healthy\" days")
    ax2.set_xlabel("Detector-days (a day can fail more than one check)")

    ax3 = fig.add_subplot(grid[1, 1])
    example = pd.read_csv(RESULTS / "victoria_example_day.csv")
    ax3.axhline(example.capacity[0], color=MUTED, ls="--", lw=1.8,
                label=f"Single-lane ceiling ({example.capacity[0]:,} veh/h)")
    ax3.step(example.hour, example.recorded, where="mid", color=RED, lw=2.2, label="Recorded")
    if example.recorded.nunique() == 1:
        ax3.text(11.5, example.recorded[0] * 0.6,
                 f"The same value, {example.recorded[0]:,.0f} veh/h, in all 24 hours",
                 ha="center", color=RED, fontweight="bold")
    ax3.set_xlim(0, 23)
    ax3.set_ylim(0, max(example.recorded.max(), example.capacity[0]) * 1.45)
    ax3.set_xticks(range(0, 24, 3))
    ax3.set_xlabel("Hour of day")
    ax3.set_ylabel("veh/h")
    ax3.legend(frameon=False, loc="upper left", ncol=2)
    ax3.set_title(f"c. Detector {example.sensor_id[0]}, {example.date[0]}: "
                  f"{int(example.alarms[0])} alarms, {int(example.records[0])}/96 records")

    _headline(fig, f"{s['degraded_share_of_healthy']:.1%} of \"healthy\" detector-days still "
                   "fail a data check",
              f"{s['detectors_active']:,} active signal loop detectors, {s['days']} days, Victoria "
              f"(Australia). {s['share_of_degraded_logged_healthy']:.0%} of all failing days were "
              "logged healthy.\n"
              f"Looser or stricter thresholds move the headline share from "
              f"{s['sensitivity_degraded_share_of_healthy']['loose']:.1%} to "
              f"{s['sensitivity_degraded_share_of_healthy']['strict']:.1%}.",
              "Data: Transport Victoria Traffic Signal Volume Data, Oct 2026 (CC BY 4.0). "
              "Healthy = 0 SCATS alarms and 96 records; 3-4 Oct excluded (daylight saving).\n"
              "*Alarmed intervals are stored as invalid values, so alarmed days fail by "
              "construction. Spikes and drops can be real traffic.")
    _save(fig, "fig2_health_log_vs_reality.png")


def figure3() -> None:
    """Downstream effect of the flagged hours on delay, VMT and CO2."""
    s = _read("georgia_summary.json")
    affected = pd.read_csv(RESULTS / "georgia_affected_approach_days.csv",
                           dtype={"station_id": str}, parse_dates=["date"])
    affected["delay_pct"] = 100 * (affected.delay_vh_rec / affected.delay_vh_rep - 1)
    affected["volume_pct"] = 100 * (affected.volume_rec / affected.volume_rep - 1)

    data = loaders.load(GA_FILE)
    _, masks = checks.run_checks(data, GA_THRESHOLDS, holidays=us_holidays(data))
    meta, rec, rep = impact.approaches(data, masks)
    worst = affected.loc[affected.delay_pct.abs().idxmax()]
    i = meta.index[(meta.station_id == worst.station_id) & (meta.direction == worst.direction)
                   & (meta.date == worst.date)][0]

    fig = plt.figure(figsize=(14, 8.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], left=0.075, right=0.97,
                            top=0.81, bottom=0.12, wspace=0.27, hspace=0.62)
    ax = fig.add_subplot(grid[0, 0])
    ax.plot(range(24), rec[i], color=RED, lw=2.4, marker="o", ms=4, label="As recorded")
    ax.plot(range(24), rep[i], color=BLUE, lw=2, ls="--", label="Flagged hours set to typical")
    ax.set_xlim(0, 23)
    ax.set_ylim(0, max(rec[i].max(), rep[i].max()) * 1.3)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Approach volume (veh/h)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title(f"a. Largest delay shift: station {worst.station_id.lstrip('0')}, "
                 f"{worst.date:%d %b %Y}")

    ax2 = fig.add_subplot(grid[1, 0])
    ax2.scatter(affected.volume_pct, affected.delay_pct, s=26, color=ORANGE, alpha=0.75,
                edgecolor="none")
    ax2.axhline(0, color=GRID, zorder=0)
    ax2.axvline(0, color=GRID, zorder=0)
    ax2.set_xlabel("Daily volume, recorded vs. repaired (%)")
    ax2.set_ylabel("Daily delay (%)")
    ax2.set_title(f"b. {len(affected):,} affected approach-days")

    ax3 = fig.add_subplot(grid[:, 1])
    keys = [("volume", "Traffic volume"), ("delay_vh", "Signal delay"), ("co2_kg", "CO$_2$")]
    y = np.arange(len(keys))[::-1]
    annual = [abs(s["totals"][k]["pct_diff"]) for k, _ in keys]
    spread = s["affected_day_pct_diff"]
    daily = [max(abs(spread[k]["min"]), abs(spread[k]["max"])) for k, _ in keys]
    ax3.barh(y + 0.19, daily, height=0.36, color=RED, label="Worst single approach-day")
    ax3.barh(y - 0.19, annual, height=0.36, color=BLUE, label="Full-year total, all approaches")
    for yy, d, a in zip(y, daily, annual):
        ax3.text(d, yy + 0.19, f"  {d:.0f}%", va="center", fontweight="bold")
        ax3.text(a, yy - 0.19, f"  {a:.3f}%", va="center", fontweight="bold")
    ax3.set_yticks(y, [label for _, label in keys])
    ax3.set_xlim(0, max(daily) * 1.2)
    ax3.set_xlabel("Absolute difference, recorded vs. repaired (%)")
    ax3.set_ylim(-1.15, len(keys) - 0.45)
    ax3.legend(frameon=False, loc="lower right")
    ax3.set_title("c. Annual totals hide the daily error")

    _headline(fig, "Flagged hours barely move the annual total, but can shift a single day sharply",
              f"Screening estimate on {s['approach_days']:,} approach-days; "
              f"{s['approach_days_changed_by_repair']:,} contain a flagged hour that was replaced "
              "by the typical value",
              "Data: FHWA/BTS NTAD TMAS Volume 2025 (Georgia). Webster timing + HCM control delay, "
              "assumed signal geometry; CO2 = VMT + idling factors.\n"
              "Not a calibrated corridor model, MOVES or AEEMAT. \"Repaired\" values are "
              "estimates; a spike or drop may be real (event, detour, closure).")
    _save(fig, "fig3_downstream_emissions_impact.png")


def make_all() -> None:
    with plt.rc_context(STYLE):
        figure1()
        figure2()
        figure3()
