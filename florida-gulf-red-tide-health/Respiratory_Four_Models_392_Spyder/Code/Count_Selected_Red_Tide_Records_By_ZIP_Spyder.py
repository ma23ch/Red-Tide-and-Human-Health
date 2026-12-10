"""Count selected red tide diagnosis records by ZIP, disease group and care setting."""

from array import array
from collections import Counter
from contextlib import closing, contextmanager
import csv
import json
import mmap
import os
from pathlib import Path
import posixpath
import re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as xml
from zipfile import ZipFile

try:
    from lxml import etree as fast_xml
except ImportError:
    fast_xml = None


DATA = Path(os.environ.get("RED_TIDE_DATA_ROOT",
    (Path.home() / "Red Tide" / "Data")))
INPUT_DIR = DATA / "FDOH Data" / "Final Redtide Related Diseases 1118"
OUTPUT_DIR = DATA / "FDOH Data" / "Extracted Diseases 1123" / "Selected_Red_Tide_ZIP_Counts"
EXTRACTION_REPORT = (INPUT_DIR / "_Selected_Source_Work" / "6d4c2592f464b1c8"
                     / "Reports" / "Quarterly_Selected_Record_Counts.csv")

GROUPS = ("Respiratory", "Neurological", "GI")
SETTINGS = ("ED", "IN")
WORKBOOKS = tuple(f"{group}_{setting}" for group in GROUPS for setting in SETTINGS)
PERIODS = tuple((year, quarter) for year in range(2013, 2024) for quarter in range(1, 5))
PERIOD_SET = frozenset(PERIODS)
SELECTED_SHEET = re.compile(r"RedTide_Selected(?:_\d+)?", re.IGNORECASE)
MAP_ONLY_ZIPS = {"00041", "00043", "00097", "00098"}
TRUE_FLAGS = {"true", "yes", "1", "1.0"}
CACHE_VERSION = 1
EXCLUSIONS = ("period_invalid", "outside_period", "zip_invalid", "map_only_zip",
              "outside_study_zip", "setting_mismatch", "diagnosis_flag_not_true")
AUDIT_COUNTS = ("rows_read", "rows_counted", *EXCLUSIONS)


def xml_elements(archive, part, tag):
    """Yield matching XML elements and free the consumed portion of the tree."""
    with archive.open(part) as source:
        if fast_xml is not None:
            for _, element in fast_xml.iterparse(
                source, events=("end",), tag=f"{{*}}{tag}", no_network=True, resolve_entities=False,
            ):
                yield element
                element.clear()
                while element.getprevious() is not None:
                    del element.getparent()[0]
            return

        parents = []
        wanted_tag = None
        for event, element in xml.iterparse(source, events=("start", "end")):
            if event == "start":
                if wanted_tag is None:
                    namespace = element.tag.rpartition("}")[0]
                    wanted_tag = f"{namespace}}}{tag}" if namespace else tag
                parents.append(element)
                continue
            if element.tag == wanted_tag:
                yield element
                element.clear()
                if len(parents) > 1:
                    parents[-2].remove(element)
            parents.pop()


def excel_text(element):
    """Read both plain Excel strings and strings with formatted runs."""
    namespace = element.tag.rpartition("}")[0]
    tag = f"{namespace}}}t" if namespace else "t"
    return "".join(node.text or "" for node in element.iter(tag))


@contextmanager
def shared_strings(archive, part, directory):
    """Index shared string bytes on disk and retain only offsets in memory."""
    if part is None:
        yield lambda i: ""
        return
    offsets = array("Q", [0])
    path = directory / "strings.bin"
    with path.open("wb") as store:
        for item in xml_elements(archive, part, "si"):
            value = excel_text(item).encode("utf-8")
            store.write(value)
            offsets.append(offsets[-1] + len(value))
    if not offsets[-1]:
        yield lambda i: ""
        return
    with path.open("rb") as store, mmap.mmap(store.fileno(), 0, access=mmap.ACCESS_READ) as data:
        def get_string(index):
            return data[offsets[index]:offsets[index + 1]].decode("utf-8")
        yield get_string


def workbook_parts(archive):
    workbook_part = "xl/workbook.xml"
    workbook = xml.fromstring(archive.read(workbook_part))
    links = xml.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    parts = {}
    string_part = None
    for link in links:
        target = link.get("Target", "")
        if link.get("TargetMode") == "External":
            continue
        part = target.lstrip("/") if target.startswith("/") else posixpath.normpath(
            posixpath.join(posixpath.dirname(workbook_part), target)
        )
        kind = link.get("Type", "").rsplit("/", 1)[-1]
        if kind == "worksheet":
            parts[link.get("Id")] = part
        elif kind == "sharedStrings":
            string_part = part
    worksheets = []
    for sheet in workbook.findall("./{*}sheets/{*}sheet"):
        relationship_id = next((value for key, value in sheet.attrib.items() if key.endswith("}id")), None)
        if relationship_id in parts:
            worksheets.append((sheet.get("name"), parts[relationship_id]))
    return worksheets, string_part


def cell_data(cell, get_string):
    cell_type = cell.get("t", "n")
    if cell_type == "inlineStr":
        return excel_text(cell).strip(), False
    value = cell.findtext("{*}v", default="").strip()
    if cell_type == "s" and value:
        return get_string(int(value)).strip(), False
    return value, cell_type == "n"




def integer(value):
    if re.fullmatch(r"\d+(?:\.0+)?", value or ""):
        return int(value.split(".")[0])
    return None


def clean_zip(value):
    if match := re.fullmatch(r"(\d{5})(?:-?\d{4})?", value):
        return match[1]
    if number := integer(value):
        if number < 100_000:
            return f"{number:05d}"
    return ""


def sheet_records(archive, part, get_string, flag):
    """Read the ZIP, period, and extraction flag columns from each row."""
    wanted = {
        "RT_ZIP_NORMALIZED", "ZIPCODE", "RT_YEAR", "YEAR", "RT_QUARTER", "QTR",
        "RT_IN_STUDY_ZIP", "RT_SETTING", flag,
    }
    with closing(xml_elements(archive, part, "row")) as rows:
        header = next(rows, None)
        if header is None:
            raise ValueError("Worksheet is empty.")
        headers = {}
        for cell in header.iterfind("{*}c"):
            value, _ = cell_data(cell, get_string)
            if value.upper() in wanted:
                column = cell.get("r", "").rstrip("0123456789")
                if not column or value.upper() in headers.values():
                    raise ValueError(f"Ambiguous worksheet column {value}.")
                headers[column] = value.upper()
        present = set(headers.values())
        required = ({flag}, {"RT_ZIP_NORMALIZED", "ZIPCODE"},
                    {"RT_YEAR", "YEAR"}, {"RT_QUARTER", "QTR"})
        if not all(present.intersection(aliases) for aliases in required):
            raise ValueError(f"Expected the ZIP, year, quarter and {flag} headers.")

        for row in rows:
            values = {}
            for cell in row.iterfind("{*}c"):
                key = headers.get(cell.get("r", "").rstrip("0123456789"))
                if key is not None:
                    values[key] = cell_data(cell, get_string)[0]
            if any(values.values()):
                yield values


def classify(values, setting, flag):
    year, raw_year = (integer(values.get(field)) for field in ("RT_YEAR", "YEAR"))
    quarter, raw_quarter = (integer(values.get(field)) for field in ("RT_QUARTER", "QTR"))
    if ((year is not None and raw_year is not None and year != raw_year)
            or (quarter is not None and raw_quarter is not None and quarter != raw_quarter)):
        return "period_invalid"
    year = year if year is not None else raw_year
    quarter = quarter if quarter is not None else raw_quarter
    if year is None or quarter not in range(1, 5):
        return "period_invalid"
    if (year, quarter) not in PERIOD_SET:
        return "outside_period"

    zipcode = clean_zip(values.get("RT_ZIP_NORMALIZED") or values.get("ZIPCODE", ""))
    if zipcode in MAP_ONLY_ZIPS:
        return "map_only_zip"
    if not zipcode or zipcode.startswith("00") or zipcode == "99999":
        return "zip_invalid"
    in_study = values.get("RT_IN_STUDY_ZIP", "").casefold()
    if in_study and in_study not in TRUE_FLAGS:
        return "outside_study_zip"

    tagged_setting = values.get("RT_SETTING", "").upper()
    if tagged_setting and tagged_setting != setting:
        return "setting_mismatch"
    if values.get(flag, "").casefold() not in TRUE_FLAGS:
        return "diagnosis_flag_not_true"
    return zipcode, year, quarter


def find_workbooks():
    sources = {}
    for key in WORKBOOKS:
        candidates = [file for file in INPUT_DIR.iterdir() if file.is_file()
                      and file.stem.casefold() == key.casefold()
                      and file.suffix.casefold() in {".xlsx", ".xlsm"}]
        if len(candidates) != 1:
            raise ValueError(f"Expected one workbook for {key} in {INPUT_DIR}. Found {len(candidates)}.")
        sources[key] = candidates[0]
    return sources


def scan_workbook(path, key):
    group, setting = key.rsplit("_", 1)
    flag = f"RT_REDTIDE_{group.upper()}_MAIN"
    counts = Counter()
    audit = []
    print(f"Reading {path.name}", flush=True)
    with TemporaryDirectory(prefix="red_tide_workbook_") as temp, ZipFile(path) as archive:
        sheets, strings_part = workbook_parts(archive)
        selected = [(name, part) for name, part in sheets if SELECTED_SHEET.fullmatch(name)]
        if not selected:
            if len(sheets) != 1:
                raise ValueError(f"{path.name}: expected RedTide_Selected sheets.")
            selected = sheets
        with shared_strings(archive, strings_part, Path(temp)) as get_string:
            for sheet, sheet_part in selected:
                print(f"  {sheet}", flush=True)
                stats = Counter()
                try:
                    with closing(sheet_records(archive, sheet_part, get_string, flag)) as rows:
                        for values in rows:
                            stats["rows_read"] += 1
                            result = classify(values, setting, flag)
                            if isinstance(result, str):
                                stats[result] += 1
                            else:
                                counts[result] += 1
                                stats["rows_counted"] += 1
                            if stats["rows_read"] % 250_000 == 0:
                                print(f"    {stats['rows_read']:,} records read", flush=True)
                except ValueError as exc:
                    raise ValueError(f"{path.name}, {sheet}. {exc}") from exc
                assert stats["rows_read"] == stats["rows_counted"] + sum(stats[x] for x in EXCLUSIONS)
                audit.append({"workbook": path.name, "worksheet": sheet, "group": group, "setting": setting,
                              **{column: stats[column] for column in AUDIT_COUNTS}})
                print(f"    {stats['rows_counted']:,} records counted", flush=True)
    return counts, audit


def cached_counts(path, key):
    cache = OUTPUT_DIR / "_ZIP_Count_Cache"
    cache.mkdir(exist_ok=True)
    receipt = cache / f"{key}.json"

    def signature():
        stat = path.stat()
        return [CACHE_VERSION, str(path.resolve()), stat.st_size, stat.st_mtime_ns]

    snapshot = signature()
    if receipt.is_file():
        try:
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if saved["signature"] == snapshot:
                print(f"Reusing counts for {path.name}", flush=True)
                return Counter({tuple(row[:3]): row[3] for row in saved["counts"]}), saved["audit"]
        except (OSError, ValueError, KeyError, TypeError):
            print(f"Rebuilding cache for {path.name}", flush=True)

    counts, audit = scan_workbook(path, key)
    if signature() != snapshot:
        raise ValueError(f"{path.name} changed during counting. Close it and rerun.")
    save = {"signature": snapshot, "counts": [(*cell, n) for cell, n in counts.items()], "audit": audit}
    with TemporaryDirectory(dir=cache) as temp:
        staged = Path(temp) / receipt.name
        staged.write_text(json.dumps(save), encoding="utf-8")
        staged.replace(receipt)
    return counts, audit


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def extraction_totals(path):
    if not path.is_file():
        print("Extraction report missing. The reconciliation output will show counted totals only.")
        return {}
    expected = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"Setting", "Year", "Quarter", *GROUPS}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} is missing setting, period or diagnosis counts.")
        for row in reader:
            setting, year, quarter = row["Setting"], integer(row["Year"]), integer(row["Quarter"])
            if setting not in SETTINGS or (year, quarter) not in PERIOD_SET:
                continue
            for group in GROUPS:
                key = f"{group}_{setting}", year, quarter
                if key in expected:
                    raise ValueError(f"{path.name} has duplicate rows for {setting} {year} Q{quarter}.")
                expected[key] = integer(row[group])
                if expected[key] is None:
                    raise ValueError(f"{path.name} has an invalid {group} count for {setting} {year} Q{quarter}.")
    return expected


def summarize(counts, audit, expected):
    by_zip = {key: Counter() for key in WORKBOOKS}
    by_quarter = {key: Counter() for key in WORKBOOKS}
    for key, rows in counts.items():
        for (zipcode, year, quarter), n in rows.items():
            by_zip[key][zipcode] += n
            by_quarter[key][year, quarter] += n
    zip_keys = sorted(set().union(*(rows.keys() for rows in by_zip.values())))
    zip_quarter_keys = sorted(set().union(*(rows.keys() for rows in counts.values())))
    headers = [f"{key.lower()}_records" for key in WORKBOOKS]

    def totals(data, key):
        values = [data[name][key] for name in WORKBOOKS]
        ed, inpatient = sum(values[0::2]), sum(values[1::2])
        return (*values, ed, inpatient, ed + inpatient)

    comparison = []
    for name in WORKBOOKS:
        group, setting = name.rsplit("_", 1)
        for year, quarter in PERIODS:
            actual = by_quarter[name][year, quarter]
            reference = expected.get((name, year, quarter))
            difference = actual - reference if reference is not None else None
            status = ("no_reference" if difference is None else
                      "match" if difference == 0 else "difference")
            comparison.append((group, setting, year, quarter, actual, reference, difference, status))

    output_fields = (*headers, "ed_records", "in_records", "selected_records")
    with TemporaryDirectory(prefix="selected_zip_", dir=OUTPUT_DIR) as temp:
        folder = Path(temp)
        write_csv(folder / "Selected_Records_by_ZIP.csv", ("residence_zip", *output_fields),
                  ((zipcode, *totals(by_zip, zipcode)) for zipcode in zip_keys))
        write_csv(folder / "Selected_Records_by_ZIP_Quarter.csv",
                  ("residence_zip", "year", "quarter", *output_fields),
                  ((*key, *totals(counts, key)) for key in zip_quarter_keys))
        audit_fields = ("workbook", "worksheet", "group", "setting", *AUDIT_COUNTS)
        write_csv(folder / "Selected_Records_Count_Audit.csv", audit_fields,
                  ((record[field] for field in audit_fields) for record in audit))
        write_csv(folder / "Selected_Records_Report_Check.csv",
                  ("group", "setting", "year", "quarter", "counted_records",
                   "extraction_report_records", "difference", "status"), comparison)
        for path in folder.iterdir():
            path.replace(OUTPUT_DIR / path.name)

    for key in WORKBOOKS:
        print(f"{key}: {sum(by_zip[key].values()):,} selected records")
    statuses = Counter(row[-1] for row in comparison)
    print(f"Compared {statuses['match'] + statuses['difference']} diagnosis-group quarters.")
    print(f"Report differences: {statuses['difference']}. Missing reference counts: {statuses['no_reference']}.")
    print(f"Saved ZIP counts for {len(zip_keys)} residence ZIPs to {OUTPUT_DIR}.")


def main():
    sources = find_workbooks()
    expected = extraction_totals(EXTRACTION_REPORT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if fast_xml is None:
        print("Using the built-in XML reader. Large workbooks can take longer.", flush=True)
    counts, audit = {}, []
    for key, path in sources.items():
        counts[key], sheets = cached_counts(path, key)
        audit.extend(sheets)
    summarize(counts, audit, expected)


if __name__ == "__main__":
    main()
