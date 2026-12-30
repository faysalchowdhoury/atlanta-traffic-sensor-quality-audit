# Atlanta Traffic Sensor Quality Audit

Automated QA/QC for hourly traffic counts: find stuck values, false zeros, spikes, drops and gaps,
test a sensor health log against what the counts actually show, and estimate what the bad hours do
to signal delay and emissions numbers. Everything runs on public data.

Signal timing plans, performance dashboards, AADT submissions and emissions inventories all start
from counts. A count that is wrong but present passes straight through every one of them.

## What the audit found

| Question | Result | Data |
|---|---|---|
| Are records there? | 97.1% of expected lane-days present | Metro Atlanta arterials, 2025 |
| Are they clean? | 324 of 26,932 reported lane-days (1.2%) carry a flag | same |
| Does "healthy" mean usable? | 2.0% of healthy-logged detector-days fail a check (1.2% to 5.1% across thresholds) | Victoria signal detectors, Oct 2026 |
| Who catches the failures? | 22% of all failing detector-days were logged healthy | same |
| Does it matter downstream? | Annual totals move 0.04%; single approach-days move -19% to +41% in volume | Atlanta |

### 1. Completeness is not quality

![Station by day completeness and anomaly heatmap](assets/fig1_sensor_missingness_heatmap.png)

Long blank runs (stations 86 and 274) are easy to spot in any report. The scattered flags are not.
Station 231 shows a run of anomalies from January to mid-February: one lane read far below its
normal volume while the lane beside it read above. That could be a lane closure or a detector fault,
and only a field or work-zone record can tell them apart.

January 10-11 and 21-22 are marked as region-wide events (they coincide with winter storms): many
stations were low at once, so the sensors are not blamed.

### 2. A healthy log is not a clean dataset

![Health log versus actual data](assets/fig2_health_log_vs_reality.png)

SCATS writes an alarm count and a record count next to each detector's daily volumes. Of 1,035,670
detector-days with no alarm and a full set of records, 20,793 still failed at least one check:

- 3,098 showed stuck values or suspicious zeros;
- 751 reported more than 2,400 vehicles in an hour on a single lane (107 detectors), including a
  detector reporting the same impossible value for 24 hours.

Read the other cells with care. An alarmed interval is stored as `-1`, so "alarmed days fail" is true
by definition. Most alarmed days (82%) lose two hours or less and are otherwise usable.

This comparison uses Melbourne and regional Victoria, **not Atlanta**. The public US files used here
carry no usable health field: the TMAS `restrictions` column is blank in every 2025 record.

### 3. What bad hours do downstream

![Downstream impact on delay and emissions](assets/fig3_downstream_emissions_impact.png)

Flagged approach-hours are replaced with the typical value for that approach, day type and hour, then
delay and CO2 are recomputed. 252 of 14,202 approach-days change. Over the year the differences
nearly cancel, but a timing study or before/after evaluation often uses only a few days of counts,
and there one flagged day can matter.

This is a **screening estimate**, not a calibrated corridor model, MOVES or AEEMAT. Signal geometry,
cross-street demand, idle fuel rate and segment length are assumptions listed in
[`impact.SignalModel`](src/atsqa/impact.py). The input data had already been submitted to a federal
program, so it is probably cleaner than raw field counts.

## Why it matters

- **SigOps:** a health dashboard that reads device status only will miss failures visible in the
  counts. Check both.
- **Signal timing:** screen the specific count days before retiming from them.
- **Municipal reporting:** report completeness *and* flag rates. "97% complete" says nothing about
  correctness.
- **Lane-level data:** repair or judge an approach as a whole. Traffic that moves to the next lane
  looks like a drop in one and a spike in the other.

## Reproduce

Python 3.10+.

```bash
pip install -r requirements.txt
pip install -e .
pytest -q

python -m atsqa figures        # redraw from the committed extract and results (offline)

python scripts/download_data.py   # about 700 MB of public data into data/raw/
python -m atsqa reproduce         # rerun both audits and redraw
```

Figures use Times New Roman. On systems without it, a metric-compatible serif is used if installed.

## Audit your own counts

```bash
# Any CSV with one row per station per timestamp (municipal or GDOT exports)
python -m atsqa audit counts.csv --format generic \
    --station-col station --time-col datetime --volume-col volume \
    --health-log health.csv --out my_audit

# TMAS wide records, data.transportation.gov exports, SCATS files: auto-detected
python -m atsqa audit my_tmas_file.csv --max-lane-volume 2400
```

The health log needs `sensor_id,date,status`; `ok`, `healthy`, `good` and `operational` count as
healthy. With `--sensor-col`, sensor IDs are `station-lane`. Outputs: `sensor_day_flags.csv`,
`summary.json` and, with a health log, `mismatch_scores.csv`.

The zero, spike and drop checks need a baseline, so give the tool at least four weeks per sensor
(one day of data runs only the missing, stuck and capacity checks). The generic loader has been
tested on small constructed files, not on a specific GDOT export layout.

## Checks

| Check | Rule (defaults, see [`checks.Thresholds`](src/atsqa/checks.py)) |
|---|---|
| Missing | hour absent or negative |
| Stuck | same value of 10 or more for 4+ hours |
| Zero | 2+ zero hours where the typical volume is 20+, or a dead day on a normally active sensor |
| Spike | above the median by more than max(6 robust SD, 100% of median) and at least 100 veh |
| Drop | 2+ hours below 25% of a median of 100+ |
| Over capacity | above 2,400 veh/h, for single-lane sensors only |

Baselines are the median by sensor, day type (Mon-Thu, Fri, Sat, Sun) and hour.

## Limitations

- Flags are statistical screens, not verified faults. No field ground truth was available.
- Spikes are the largest category and can be real traffic (events, detours).
- A sensor that is wrong most of the time corrupts its own baseline.
- One month of Victorian data: baselines rest on as few as 3 days per group. 3-4 October are
  excluded because daylight saving shortened records on every detector.
- Detector slots whose 90th-percentile day is under 500 vehicles are excluded, which also drops
  very quiet lanes and detectors broken for most of the month.

## Layout

```
src/atsqa/   loaders, checks, health, impact, pipeline, figures, cli
scripts/     download_data.py
data/sample/ Atlanta arterial extract (20 stations, 2025)
results/     summaries behind the figures
tests/
```

## Data and attribution

- FHWA / BTS National Transportation Atlas Database, *Travel Monitoring Analysis System Volume* and
  *Stations* (2025). US government work, public domain.
- Transport Victoria, *Traffic Signal Volume Data*, October 2026,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  [Dataset page](https://opendata.transport.vic.gov.au/dataset/traffic-signal-volume-data).
  The figures and result files are derived from it.

The project is inspired by Atlanta-region monitoring workflows and by
[AEEMAT](https://modelingmobility.org/presentations/2025/Monday/10_30-12_00/AI%20Support%20in%20Planning/2_20250916_AEEMAT_V3_ATLggeditpagenumbers.pptx.pdf).
It is independent: not affiliated with or endorsed by AEEMAT, the Atlanta Regional Commission, GDOT,
FHWA or Transport Victoria, and it uses no AEEMAT code or outputs.

Code: MIT license.
