"""Fetch the two public sources and write the files the pipeline reads.

1. FHWA/BTS NTAD "TMAS Volume" (2025), filtered to Georgia arterial stations in
   metro Atlanta. Public domain (US government work). ~550 MB download.
2. Transport Victoria "Traffic Signal Volume Data", October 2026. CC BY 4.0.
   ~140 MB download.

Needs ``pyogrio`` to read the File Geodatabase. Usage:
    python scripts/download_data.py
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from pyogrio.raw import read

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SAMPLE = ROOT / "data" / "sample"

TMAS_URL = "https://www.arcgis.com/sharing/rest/content/items/5a9462b519854ec6a2334b3c0bdfc3c1/data"
STATIONS_URL = ("https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/"
                "NTAD_Travel_Monitoring_Analysis_System_Stations/FeatureServer/0/query?")
VIC_URL = ("https://opendata.transport.vic.gov.au/dataset/331b846b-1e18-415f-a3f3-ce4198d86c82/"
           "resource/001ace40-280b-462d-b580-7a79e70185fb/download/"
           "traffic_signal_volume_data_october_2026.zip")

# Metro Atlanta bounding box and arterial functional-class codes in the GA file
# (2/6 = rural principal/minor arterial, 14/16 = urban principal/minor arterial).
BBOX = dict(lat=(33.35, 34.25), lon=(-84.90, -83.90))
ARTERIAL = {"2", "6", "14", "16"}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"downloading {dest.name} ...", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def georgia_stations() -> pd.DataFrame:
    query = urllib.parse.urlencode(dict(where="state='GA'", outFields="*", f="json",
                                        returnGeometry="false"))
    with urllib.request.urlopen(STATIONS_URL + query, timeout=120) as response:
        features = json.load(response)["features"]
    return pd.DataFrame([f["attributes"] for f in features])


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    SAMPLE.mkdir(parents=True, exist_ok=True)

    archive = fetch(TMAS_URL, RAW / "tmas_volume_2025.zip")
    gdb = RAW / "2025_TMAS_Volume.gdb"
    if not gdb.exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(RAW)
    meta, _, _, data = read(gdb, where="state_code = '13'", read_geometry=False)
    georgia = pd.DataFrame(dict(zip(meta["fields"], data)))

    stations = georgia_stations()
    stations["station_id"] = stations.Station_Id.str.strip().str.zfill(6)
    stations = stations.drop_duplicates("station_id")
    metro = stations[stations.latitude.between(*BBOX["lat"])
                     & stations.longitude.between(*BBOX["lon"])]

    subset = georgia[georgia.station_id.str.zfill(6).isin(set(metro.station_id))
                     & georgia.f_system.str.strip().isin(ARTERIAL)]
    subset = subset.drop(columns=["record_type", "restrictions"])
    subset.to_csv(SAMPLE / "atlanta_arterials_2025.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})
    kept = metro[metro.station_id.isin(set(subset.station_id.str.zfill(6)))]
    kept[["station_id", "latitude", "longitude"]].sort_values("station_id").to_csv(
        SAMPLE / "atlanta_stations.csv", index=False)

    summary = {"georgia_station_lane_days": int(len(georgia)),
               "georgia_stations": int(georgia.station_id.nunique()),
               "georgia_restriction_values_present": int((~georgia.restrictions.fillna("").str.strip().isin(["", "nan"])).sum()),
               "atlanta_arterial_stations": int(subset.station_id.nunique()),
               "atlanta_arterial_lane_days": int(len(subset))}
    (SAMPLE / "extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)

    fetch(VIC_URL, RAW / "vic_scats_2026_10.zip")


if __name__ == "__main__":
    main()
