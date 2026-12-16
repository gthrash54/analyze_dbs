"""
The release tables (C6) and writing them so a rebuild is byte-identical (C7).

final_tables(merged) takes merge.merge_blocks' result and gives the tables a release holds:
    erna_mV          one row per ERNA waveform, raw units converted from volts to mV (the amplitude-like measures)
    erna_z           the same waveforms in z units (baseline SDs)
    baselines_mV     each channel's z-score zero and each group's ruler, in mV
    skipped          what wasn't merged and why
    end_ms           the coastline end time used per subject, stage, branch and condition
Rows are never dropped for missing measures (Garrett, 2026-11-24: peaks 5-8 are blank for most waveforms; her R
drop_na() is a selection for the analysis, Q8, not for the release). Names are this pipeline's (his condition names,
erna_measures' columns), not hers; the translation to her labels lives in the comparison, outside the toolbox.

write_release(tables, folder, provenance) writes each table as <name>.csv, rows sorted, every number in one fixed
format (FLOAT_FORMAT), plus columns.csv (each column's table, units and meaning) and provenance.json (the release
format, analyze_dbs's own version and commit, the merge settings, and per block file its checksum, commit, release
stamp, config hash, profile, settings and clean version). The same block files give the same bytes. Path columns
(path, output, input) hold file names only, and folder paths inside reasons are cut to file names, so a release
names no folder. Pass collect_reports' table as a "coverage" table to put the run's ledger in the release.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dbs.merge import KEYS

#measures in the signal's units: volts in the block files, mV in the release (x 1000). Latencies and intervals are in
#ms, freq in Hz and n_peaks a count, so they are left as they are
VOLT_COLUMNS = ("rms", "coastline", "zero", "ruler")
VOLT_PREFIXES = ("amplitudes_",)
FLOAT_FORMAT = "%.10g" #10 significant digits: far below any measure's precision, and the same text every time
RELEASE_FORMAT = 3 #the release's own layout version: bump when a table or column changes meaning (2: baselines have a
#block column, one zero per block's channel; the coastline end counts only ERNA samples; her hand exclusions. 3: a
#retake column, and each take has its own ruler)
PATH_COLUMNS = ("path", "output", "input")
_FOLDER = re.compile(r"(?:[A-Za-z]:)?(?:/[^/\s'\",;:()]+)+/") #a folder path ending in "/", inside free text

#what each column holds, for columns.csv: (column or column prefix, units, meaning)
DICTIONARY = [
    ("study_id", "", "study ID"), ("stage", "", "stage1 (intraoperative TDT) or stage2 (externalized leads)"),
    ("increment", "", "the increment run: 1 = first lead stimulated, 2 = second"), ("depth", "", "depth label"),
    ("retake", "", "the take's mark at the end of the block name (v2, v3, or 2 for increment2_depth1_2); blank for a "
                   "first take. Each take has its own z baseline"),
    ("block", "", "block name (a retake keeps its _v2 / _2 mark)"),
    ("stim_contact", "", "the stimulated contact's segment: stim2, stim3 or stim4 (a retake of other contacts: the "
                         "ones the block table lists, e.g. stim1)"),
    ("lead", "", "the recording lead"), ("branch", "", "deartifacted or not_deartifacted waveform"),
    ("condition", "", "pulse condition (this pipeline's names)"),
    ("channel", "", "bipolar pair, first contact minus second"), ("target", "", "the recording lead's target"),
    ("stimulating", "", "True when the recording lead is the stimulated one"), ("nave", "count", "epochs averaged"),
    ("rms", "mV or z", "RMS over 3-20 ms of the 600 Hz low-passed waveform"),
    ("reason", "", "why a measure is blank; empty when measured"), ("n_peaks", "count", "ERNA peaks found"),
    ("freq", "Hz", "1000 / mean inter-peak interval"), ("duration", "ms", "latency of the last odd extremum"),
    ("latencies_", "ms", "latency of extremum k (odd-numbered extrema), blank past the last"),
    ("amplitudes_", "mV or z", "peak-to-trough amplitude k, blank past the last"),
    ("intervals_", "ms", "inter-peak interval k, blank past the last"),
    ("coastline", "mV or z", "coastline burst index over 3-20 ms, noise-corrected (not clamped at 0)"),
    ("zero", "mV", "z-score zero of the channel (single pulses)"),
    ("ruler", "mV", "z-score ruler (pooled SD) of the baseline group"),
    ("end_ms", "ms", "coastline noise window end: latest time per subject, stage, branch and condition"),
]


def _volt_columns(table: pd.DataFrame) -> list:
    return [c for c in table.columns if c in VOLT_COLUMNS or c.startswith(VOLT_PREFIXES)]


def final_tables(merged: dict) -> dict:
    """
    The release tables from merge.merge_blocks' result (the module docstring lists them)
    Input: merged: {"measures", "baselines", "skipped", "end_ms"} from merge_blocks
    Returns: {"erna_mV", "erna_z", "baselines_mV", "skipped", "end_ms"}, each a new DataFrame (the input is left
        unchanged). erna_mV and erna_z drop the units column; their volt columns (VOLT_COLUMNS, amplitudes_*) are x 1000
        in erna_mV only
    Raises ValueError when measures holds a units value other than "V" or "z"
    """
    measures = merged["measures"]
    if "units" not in measures: #nothing was merged (every block skipped): empty tables, the skipped list kept
        measures = pd.DataFrame(columns=KEYS + ["units"])
    units = set(measures["units"])
    if units - {"V", "z"}:
        raise ValueError(f"unknown units in the measures: {sorted(units - {'V', 'z'})}")
    raw = measures[measures["units"] == "V"].drop(columns="units").reset_index(drop=True)
    for column in _volt_columns(raw):
        raw[column] = raw[column] * 1000
    z = measures[measures["units"] == "z"].drop(columns="units").reset_index(drop=True)
    baselines = merged["baselines"].copy()
    for column in _volt_columns(baselines):
        baselines[column] = baselines[column] * 1000
    return {"erna_mV": raw, "erna_z": z, "baselines_mV": baselines, "skipped": merged["skipped"].copy(),
            "end_ms": merged["end_ms"].copy()}


def _checkout_version(pyproject: Path):
    #the version in a checkout's pyproject.toml when its [project] name is analyze_dbs, else None. tomllib where it
    #exists (3.11+); on 3.10 a regex on the first version line under [project]
    try:
        text = pyproject.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        import tomllib
    except ImportError:
        import re
        project = re.search(r"^[ \t]*\[project\][ \t]*(?:#[^\n]*)?$(.*?)(?=^[ \t]*\[|\Z)", text, re.M | re.S)
        if not project or not re.search(r"^\s*name\s*=\s*[\"']analyze_dbs[\"']", project.group(1), re.M):
            return None
        found = re.search(r"^\s*version\s*=\s*[\"']([^\"']+)[\"']", project.group(1), re.M)
        return found.group(1) if found else None
    try:
        project = tomllib.loads(text).get("project", {})
    except tomllib.TOMLDecodeError:
        return None
    return str(project["version"]) if project.get("name") == "analyze_dbs" and "version" in project else None


def _analysis_code() -> dict:
    #analyze_dbs's own version and commit (the merge and the measures are its code)
    import subprocess
    from importlib.metadata import PackageNotFoundError, version
    repo = Path(__file__).resolve().parents[1]
    #the checkout's pyproject.toml first (an old install's metadata could mask a bump), then the installed version
    package = _checkout_version(repo / "pyproject.toml")
    if not package:
        try:
            package = version("analyze_dbs")
        except PackageNotFoundError:
            package = ""
    try:
        top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             timeout=30)
        commit = ""
        dirty = None
        if top.returncode == 0 and Path(top.stdout.strip()).resolve() == repo:
            commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    timeout=30).stdout.strip()
            dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                        capture_output=True, text=True, timeout=30).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "", None
    return {"version": package, "commit": commit, "dirty": dirty}


def provenance(paths, output: str = "dbs_bipolar", exclusions=None) -> dict:
    """
    Where a release's numbers came from: {"release_format", "analysis": analyze_dbs's version, commit and whether its
    checkout had changes, "merge": the output measured and the merge's fixed choices, "blocks": per block file its
    name, sha256, study_id, stage, block, status, code, commit, release stamp, config hash, pipeline version, profile,
    crop_ms, input clean version and settings (sorted by study, stage, block, file name), "commits", "releases": the
    distinct ones}. File names only, no folders. Every merged block is listed: z-score baselines and coastline end
    times depend on the whole set. exclusions: the ones merge_blocks was given (None: merge.HAND_EXCLUSIONS, its
    default), recorded under "merge"
    """
    import h5py
    from analyze_dbs.merge import COASTLINE_NOISE_MS, HAND_EXCLUSIONS, MERGE_SETTINGS
    rows = []
    for path in paths:
        with h5py.File(path, "r") as f:
            text = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in f.attrs.items()}
            block = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in f["block"].attrs.items()} \
                if "block" in f else {}
        settings = json.loads(text.get("settings") or "{}")
        rows.append({"block_file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                     "study_id": block.get("study_id", ""), "stage": block.get("stage", ""),
                     "block": block.get("block", ""), "status": text.get("status", ""), "code": text.get("code", ""),
                     "commit": text.get("commit", ""), "release": text.get("release", ""),
                     "config_hash": text.get("config_hash", ""), "pipeline_version": text.get("pipeline_version", ""),
                     "profile": text.get("profile", ""), "crop_ms": text.get("crop_ms", ""),
                     "input_clean_version": text.get("input_clean_version", ""),
                     "settings": {k: settings[k] for k in sorted(settings)}})
    rows.sort(key=lambda r: (r["study_id"], r["stage"], r["block"], r["block_file"], r["sha256"]))
    return {"release_format": RELEASE_FORMAT, "analysis": _analysis_code(),
            "merge": {"output": output, "settings_read": list(MERGE_SETTINGS), "coastline_noise_ms": COASTLINE_NOISE_MS,
                      "float_format": FLOAT_FORMAT,
                      "exclusions": [list(e) for e in (HAND_EXCLUSIONS if exclusions is None else exclusions)]},
            "blocks": rows, "commits": sorted({r["commit"] for r in rows}),
            "releases": sorted({r["release"] for r in rows})}


def _no_folders(table: pd.DataFrame) -> pd.DataFrame:
    #path columns to file names, folder paths inside text to nothing (a release names no folder)
    table = table.copy()
    for column in table.columns:
        if column in PATH_COLUMNS:
            table[column] = table[column].map(lambda v: Path(v).name if isinstance(v, str) and v else v)
        elif not pd.api.types.is_numeric_dtype(table[column]) and not pd.api.types.is_bool_dtype(table[column]):
            table[column] = table[column].map(lambda v: _FOLDER.sub("", v) if isinstance(v, str) else v)
    return table


def columns_table(tables: dict) -> pd.DataFrame:
    """columns.csv: one row per (table, column) with its units and meaning from DICTIONARY ("" when not listed)"""
    rows = []
    for name in sorted(tables):
        for column in tables[name].columns:
            entry = next((d for d in DICTIONARY if column == d[0] or (d[0].endswith("_") and column.startswith(d[0]))),
                         (column, "", ""))
            units = entry[1]
            if units == "mV or z":
                units = "z" if name.endswith("_z") else "mV"
            rows.append({"table": name, "column": column, "units": units, "meaning": entry[2]})
    return pd.DataFrame(rows, columns=["table", "column", "units", "meaning"])


def write_release(tables: dict, folder, provenance_info: dict) -> list:
    """
    Writes the release: each table as <name>.csv (rows sorted by KEYS for the measure tables, by every column for the
    others; FLOAT_FORMAT; NaN as an empty cell, as her tables; path columns as file names), columns.csv (columns_table) and provenance.json (sorted keys). The folder is made if missing; files there
    with these names are replaced, others are left alone
    Returns: the paths written
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tables = {name: _no_folders(table) for name, table in tables.items()}
    tables["columns"] = columns_table(tables)
    written = []
    for name in sorted(tables):
        table = tables[name]
        if not table.empty:
            #the measure tables are unique on KEYS; the small ones are sorted on every column
            by = KEYS if set(KEYS) <= set(table.columns) else list(table.columns)
            table = table.sort_values(by, kind="stable", na_position="first")
        path = folder / f"{name}.csv"
        table.to_csv(path, index=False, float_format=FLOAT_FORMAT, na_rep="", lineterminator="\n")
        written.append(path)
    path = folder / "provenance.json"
    path.write_text(json.dumps(provenance_info, indent=1, sort_keys=True, default=_json_default) + "\n")
    written.append(path)
    return written


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return str(value)
