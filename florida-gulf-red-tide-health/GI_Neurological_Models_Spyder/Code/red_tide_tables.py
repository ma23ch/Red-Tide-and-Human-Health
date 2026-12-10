"""Validation and joins shared by the ZIP-quarter models."""

import re

import numpy as np
import pandas as pd

ZIP = "residence_zip"
COUNTY = "county_fips"
TIME = ["year", "quarter"]
KEY = [ZIP, *TIME]
POP = "quarter_person_years_estimate"
BLOOM = "bloom_log_cells"
Y = "encounters"
TRUE_FLAGS = {"1", "1.0", "true", "yes", "y"}
FALSE_FLAGS = {"0", "0.0", "false", "no", "n"}


def code(value, width, label):
    raw = re.sub(r"\.0+$", "", str(value).strip())
    if not re.fullmatch(rf"[0-9]{{1,{width}}}", raw):
        raise ValueError(f"Invalid {label} code.")
    return raw.zfill(width)


def flag(value, label, allow_missing=True):
    if pd.isna(value) or not str(value).strip():
        if allow_missing:
            return False
        raise ValueError(f"{label}: blank status where an explicit flag is required.")
    raw = str(value).strip().lower()
    if raw in TRUE_FLAGS:
        return True
    if raw in FALSE_FLAGS:
        return False
    raise ValueError(f"{label}: expected a 1/0, true/false, or yes/no flag.")


def quarter_number(value):
    raw = str(value).strip().upper()
    return int(code(raw.removeprefix("Q").strip(), 1, "quarter"))


def require(frame, fields, label):
    absent = sorted(set(fields) - set(frame.columns))
    if absent:
        raise ValueError(f"{label} missing columns: {', '.join(absent)}")


def table(path, keys, sheet=0):
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(path, sheet_name=sheet, dtype=str)
    else:
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    aliases = {"residence_zip_code": ZIP, "zip_code": ZIP, "zipcode": ZIP,
               "qtr": "quarter", "reporting_year": "year", "reporting_quarter": "quarter"}
    headers = frame.columns.str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True)
    frame.columns = [aliases.get(name, name) for name in headers]
    if frame.columns.duplicated().any():
        raise ValueError(f"{path.name}: ambiguous column aliases.")
    require(frame, keys, path.name)
    for key in keys:
        if key in {ZIP, COUNTY}:
            frame[key] = frame[key].map(lambda value: code(value, 5, key))
        else:
            values = (frame[key].map(quarter_number) if key == "quarter"
                      else pd.to_numeric(frame[key], errors="raise"))
            if values.isna().any() or not values.mod(1).eq(0).all():
                raise ValueError(f"{path.name}: invalid integer key {key}.")
            if key == "quarter" and not values.between(1, 4).all():
                raise ValueError(f"{path.name}: quarter must be 1–4.")
            frame[key] = values.astype(int)
    if frame.duplicated(keys).any():
        raise ValueError(f"{path.name}: duplicate keys {keys}.")
    if "year" in keys:
        frame = frame.loc[frame.year.between(2013, 2023)].copy()
    return frame


def join(frame, right, keys, label, joins):
    common = (set(frame) & set(right)) - set(keys)
    if common:
        raise ValueError(f"{label} duplicates columns: {sorted(common)}")
    frame = frame.merge(right, on=keys, how="left", validate="many_to_one", indicator=True)
    joins.append({"source": label, "rows_after_join": len(frame),
                  "matched_rows": int(frame["_merge"].eq("both").sum())})
    return frame.drop(columns="_merge")


def numeric(frame, fields):
    for col in fields:
        values = pd.to_numeric(frame[col], errors="raise").astype(float)
        if np.isinf(values).any():
            raise ValueError(f"{col} contains nonfinite values.")
        frame[col] = values


def daily_input(path):
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    require(frame, [ZIP, "date"], path.name)
    frame[ZIP] = frame[ZIP].map(lambda x: code(x, 5, ZIP))
    date = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
    if date.isna().any() or frame.assign(date=date).duplicated([ZIP, "date"]).any():
        raise ValueError(f"{path.name}: missing or duplicate ZIP-day key.")
    frame["date"] = date
    frame["year"], frame["quarter"] = date.dt.year, date.dt.quarter
    return frame.loc[frame.year.between(2013, 2023)].copy()


def log_time(frame):
    return np.log(frame[POP].to_numpy(dtype=float) / 1000.0)
