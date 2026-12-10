"""Open this file in Spyder and press F5 to generate a fresh geography path check."""

import csv
from datetime import datetime, timezone
import os
from pathlib import Path

from respiratory_file_paths import DEFAULT_DATA, ZIP_GEOGRAPHY_FOLDER, geography_inventory

DATA = Path(os.environ.get("RED_TIDE_DATA_ROOT", DEFAULT_DATA))


def main():
    now = datetime.now(timezone.utc)
    script = Path(__file__).resolve()
    geography = DATA / ZIP_GEOGRAPHY_FOLDER
    rows = geography_inventory(geography)
    print(f"Running: {script}", flush=True)
    print(f"Project data folder: {DATA}", flush=True)
    print(f"ZIP geography folder: {geography}", flush=True)
    for row in rows:
        print(f"{row['status']}  {row['path']}", flush=True)
        if row["detail"]:
            print(f"  {row['detail']}", flush=True)
    if not DATA.is_dir():
        raise FileNotFoundError(f"Set RED_TIDE_DATA_ROOT or DATA to the project directory: {DATA}")
    folder = DATA / "ML Models" / "Prepared Respiratory Inputs"
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / f"zip_geography_path_check_{now:%Y%m%d_%H%M%S_%f}.csv"
    for row in rows:
        row.update(checked_at_utc=now.isoformat(), script=str(script))
    with report.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Fresh geography report: {report}", flush=True)


if __name__ == "__main__":
    main()
