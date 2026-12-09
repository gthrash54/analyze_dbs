"""
The cohort manifest: which cleaned files a release run takes, and a disposition for every row of the block table.

make_manifest reads the block table (clean_dbs's _cases/blocks.csv, passed in, so clean_dbs isn't imported) and the
cleaned folder, and returns a ledger with one row per block-table row plus one per cleaned file the table doesn't list.
Each row's disposition is one of:
    run               in this release's scope and its cleaned file is there: `erna run` gets it, and its block file
                      says done, partial or refused with a code (the check, not the manifest, decides those). A
                      cleaned file in scope that the table doesn't list is run too (reason "no block-table row"): the
                      check gives it a coded answer (a stage 1 block refused for its missing row, a stage 2 block
                      waiting for its profile), so nothing in scope is left out silently
    no cleaned file   in scope, but <clean_root>/<study>/<stage>/<block>.h5 isn't there (not cleaned yet, or left out
                      by clean_dbs)
    out of scope      not part of this release (reason names why: another cohort, or not an increment block)
    duplicate row     the same study, stage and block as an earlier row of the table
A row's path is its cleaned file whenever that file exists, whatever its disposition, so the ledger tells "out of
scope" apart from "out of scope and not cleaned". MOTIF and DLPFC files (listed in motif_runs.csv, not the block
table) are out of scope, with their paths.

The release scope (RELEASE_SCOPE; the milestones note's "Done means"): UH3 studies (uh + 4 digits), stage 1 increment
blocks (increment1 or increment2, an optional "_", depth<n>, then an optional "_" tail; any case, as
preprocess_dbs.blocks.parse_block_name reads them) and every stage 2 block. UG rows, other cohorts and the other stage 1 blocks
(MER, motor, clinical, crosstalk and the rest) are out of scope.

Counts (count_summary). Three sources disagree, and none is forced to match:
    - the milestones note: 201 stage 1 candidates (139 increment1, 62 increment2) and 69 stage 2, from no named file
    - the full block table: 212 increment rows (147 + 65) and 70 stage 2 rows (56 UH, 14 UG)
    - the raw-data inventory: 384 UH increment rows (196 TDT tanks, 188 .mat exports) and 11 BrainVision rows
      holding 66 recordings
count_summary reports the table's own numbers; the reconciliation is a question for Garrett (PIPELINE.md). Tank and
.mat duplicates don't reach the manifest: clean_dbs cleans TDT tank folders and BrainVision headers only, one cleaned
file per block.

Retakes (_v2, _2) are separate blocks with separate block files; which one counts is decided at merge, not here.
"""
import re
from pathlib import Path

import pandas as pd

#this release (the milestones note): UH3 stage 1 increments and UH3 stage 2
RELEASE_SCOPE = {"study": r"uh\d{4}", "stage1_block": r"(?i)increment[12]_?depth\d+(?:_.+)?",
                 "stages": ("stage1", "stage2")}

LEDGER_COLUMNS = ["study_id", "stage", "block", "table_status", "disposition", "reason", "path"]


def _scope(study: str, stage: str, block: str) -> str:
    #"" when the row is in this release's scope, otherwise why not
    if not re.fullmatch(RELEASE_SCOPE["study"], study):
        cohort = re.match(r"[A-Za-z]*", study).group(0) or "no study ID"
        return f"another cohort ({cohort})"
    if stage not in RELEASE_SCOPE["stages"]:
        return f"stage {stage or 'blank'!r} isn't stage1 or stage2"
    if stage == "stage1" and not re.fullmatch(RELEASE_SCOPE["stage1_block"], block):
        kind = re.match(r"[A-Za-z]*", block).group(0) or block
        return f"not an increment block ({kind})"
    return ""


def _cleaned_files(clean_root) -> list[Path]:
    #every cleaned file under the root, leaving out the run's own top-level folders (_cases, _reports, _unread)
    root = Path(clean_root)
    return sorted(p for p in root.rglob("*.h5") if not p.relative_to(root).parts[0].startswith("_"))


def make_manifest(blocks, clean_root) -> pd.DataFrame:
    """
    The release ledger: a disposition for every block-table row and every cleaned file (the module docstring)
    Input: blocks: the block table (a DataFrame or the path of blocks.csv; needs study_id, block, stage and status),
        clean_root: the cleaned folder (<study>/<stage>/<block>.h5 for UH and UG, as clean_dbs writes it)
    Returns: the ledger (LEDGER_COLUMNS), in the table's order, then the files it doesn't list. path is the cleaned
        file whenever it exists, "" otherwise
    """
    table = blocks if isinstance(blocks, pd.DataFrame) else pd.read_csv(blocks, dtype=str, keep_default_na=False)
    missing = {"study_id", "block", "stage", "status"} - set(table.columns)
    if missing:
        raise ValueError(f"the block table has no {', '.join(sorted(missing))} column(s)")
    root = Path(clean_root).resolve() #absolute paths, so the manifest doesn't depend on where erna run starts
    rows, seen = [], set()
    for record in table.astype(str).to_dict("records"):
        study, stage, block = record["study_id"].strip(), record["stage"].strip(), record["block"].strip()
        row = {"study_id": study, "stage": stage, "block": block, "table_status": record["status"], "path": ""}
        key = (study, stage, block)
        if key in seen:
            row.update(disposition="duplicate row", reason="the same study, stage and block as an earlier row")
        else:
            seen.add(key)
            why = _scope(study, stage, block)
            path = root / study / stage / f"{block}.h5"
            if why:
                row.update(disposition="out of scope", reason=why, path=str(path) if path.is_file() else "")
            elif path.is_file():
                row.update(disposition="run", reason="", path=str(path))
            else:
                row.update(disposition="no cleaned file", reason=f"no {study}/{stage}/{block}.h5 in the cleaned folder")
        rows.append(row)
    #cleaned files the table doesn't list: in scope they are run (the check answers for them), otherwise out of scope
    for path in _cleaned_files(root):
        parts = path.relative_to(root).parts
        key = (parts[0], parts[1] if len(parts) == 3 else "", path.stem)
        if len(parts) == 3 and key in seen:
            continue
        why = _scope(*key)
        rows.append({"study_id": parts[0], "stage": key[1], "block": path.stem, "table_status": "",
                     "disposition": "out of scope" if why else "run",
                     "reason": why or "no block-table row", "path": str(path)})
    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def write_manifest(ledger: pd.DataFrame, path) -> int:
    """
    Writes the rows to run (disposition "run") as the manifest `erna run --manifest` reads: path first, then
    study_id, stage and block, sorted by path so a task number always means the same block. It lists study IDs and
    local paths, so its name must start with "manifest" and end in .csv, which both repos' .gitignore files block
    Returns: the number of rows written
    Raises: ValueError for another file name, or two rows naming one cleaned file
    """
    name = Path(path).name
    if not (name.startswith("manifest") and name.endswith(".csv")):
        raise ValueError(f"call the manifest manifest*.csv (not {name}), so .gitignore keeps it out of the repos")
    run = ledger[ledger["disposition"] == "run"][["path", "study_id", "stage", "block"]].sort_values("path")
    if run["path"].duplicated().any():
        raise ValueError("two manifest rows name one cleaned file") #can't happen from make_manifest; a guard on edits
    run.to_csv(path, index=False)
    return len(run)


def count_summary(ledger: pd.DataFrame) -> pd.DataFrame:
    """
    Counts per stage, block kind (increment1, increment2, stage2, other) and disposition, for the record against the
    milestones note's 201 / 69 (the module docstring says where the sources disagree). It counts the whole ledger:
    the table's rows and the cleaned files the table doesn't list
    """
    kind = ledger["block"].str.lower().str.extract(r"^(increment[12])(?=_?depth)", expand=False).fillna("other")
    kind = kind.mask(ledger["stage"] == "stage2", "stage2") #stage 2 block names vary (LFP..., stage2_lead1, ...)
    return (ledger.assign(kind=kind).groupby(["stage", "kind", "disposition"]).size()
            .rename("rows").reset_index())


#a run's report columns (preprocess_dbs.run.REPORT_COLUMNS) and the collected table's
COLLECTED_COLUMNS = ["path", "study_id", "stage", "block", "state", "code", "reason", "output", "report"]


def _report_tag(manifest) -> str:
    #the tag erna run puts in a manifest's report names: the first 8 hex of the manifest file's sha1
    import hashlib
    return hashlib.sha1(Path(manifest).read_bytes()).hexdigest()[:8]


def _block_state(output) -> tuple | None:
    #(status, code, reason, input file name) written in a block file, or None if there is no readable block file there
    import h5py
    try:
        with h5py.File(output, "r") as f:
            a = f.attrs
            return tuple(v.decode() if isinstance(v, bytes) else str(v)
                         for v in (a["status"], a["code"], a["reason"], a["input_file"]))
    except (OSError, KeyError):
        return None


def _resolve_output(output: str, out_dir) -> Path:
    #a report's output path. erna run writes absolute paths; an older report's relative one is found under out_dir
    #(<study>/<stage>/<block>.h5, or _unread/<name>.h5)
    path = Path(output)
    if path.is_absolute():
        return path
    tail = path.parts[-2:] if "_unread" in path.parts else path.parts[-3:]
    return Path(out_dir) / Path(*tail)


def collect_reports(manifest, out_dir, retries=()) -> pd.DataFrame:
    """
    Where every row of a cohort run's manifest stands, from the task reports `erna run --manifest` wrote to
    <out>/_reports/ and the block files themselves
    Input: manifest: the manifest file the run used, unedited (its reports are named with a tag of its contents, so an
        edited manifest finds none), out_dir: the run's --out folder, retries: the retry manifests run since
        (write_retry_manifest's), whose reports count too
    Returns: one row per manifest row (COLLECTED_COLUMNS), in the manifest's order. state is:
        done, partial, refused   the block file's own status (code and reason from the file)
        crashed                  the latest report row for it crashed (reason from the report); a block file from an
                                 earlier run may still be there. An OutputCollision crash needs the manifest fixed
                                 (two inputs, one block file), so write_retry_manifest leaves it out
        not run                  no report mentions it (a task that never ran, or ran under another manifest)
        no block file            a report says done, partial, refused or skipped but its block file is gone, or the
                                 file there now was written from another input (its input_file differs)
    report is the report file the row's latest line came from (latest by modification time, across the manifest's and
    the retries' reports; a task killed before writing its report leaves no line)
    """
    rows = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if "path" not in rows:
        raise ValueError(f"{manifest} has no 'path' column")
    folder = Path(out_dir) / "_reports"
    reports = sorted((r for m in [manifest, *retries]
                      for r in folder.glob(f"erna_{Path(m).stem}_{_report_tag(m)}_chunk*_task*.csv")),
                     key=lambda p: p.stat().st_mtime)
    latest = {}
    for report in reports: #later files overwrite earlier ones
        for r in pd.read_csv(report, dtype=str, keep_default_na=False).to_dict("records"):
            latest[r["input"]] = {**r, "report": report.name}
    out = []
    for row in rows.to_dict("records"):
        r = latest.get(row["path"])
        entry = {"path": row["path"], "study_id": row.get("study_id", ""), "stage": row.get("stage", ""),
                 "block": row.get("block", ""), "output": "", "report": "", "code": "", "reason": ""}
        if r is None:
            entry.update(state="not run")
        elif r["status"] == "crashed":
            entry.update(state="crashed", code=r["code"], reason=r["reason"], output=r["output"], report=r["report"])
        else:
            output = _resolve_output(r["output"], out_dir) if r["output"] else None
            written = _block_state(output) if output else None
            entry.update(output=str(output or ""), report=r["report"])
            if written is None:
                entry.update(state="no block file", reason=f"the report says {r['status']}, but there is no block "
                                                          "file at its output")
            elif written[3] != Path(row["path"]).name:
                entry.update(state="no block file", reason=f"the block file at its output was written from "
                                                          f"{written[3]}, another input")
            else:
                entry.update(state=written[0], code=written[1], reason=written[2])
        out.append(entry)
    return pd.DataFrame(out, columns=COLLECTED_COLUMNS)


def write_retry_manifest(collected: pd.DataFrame, path) -> int:
    """
    Writes the rows to run again (crashed, not run, no block file) as a manifest for `erna run --manifest`, sorted by
    path, each path once, under a manifest*.csv name (write_manifest's rules). OutputCollision rows are left out: they
    would collide again until the manifest is fixed. Pass the file to collect_reports' retries once it has run
    Returns: the number of rows written (0 still writes the header)
    """
    retry = collected[collected["state"].isin(["crashed", "not run", "no block file"])
                      & (collected["code"] != "OutputCollision")].drop_duplicates("path")
    return write_manifest(retry.assign(disposition="run"), path)


QC_COLUMNS = ["block_file", "study_id", "block", "status", "code", "stim_contact", "segment_short_conditions",
              "segment_epochs_saturated", "branch", "branch_status", "conditions", "channels_left_out",
              "detrend_linear", "detrend_quadratic", "detrend_none"]


def qc_report(paths, output: str = "dbs_bipolar") -> pd.DataFrame:
    """
    A quality summary of block files, read from their small datasets only (no waveforms): one row per block, segment
    and branch, or one row per block for a block with no segments (refused)
    Input: paths: block files, output: the waveform output looked at
    Returns: a table (QC_COLUMNS), sorted by study_id, block, stim_contact and branch. block_file is the file's name
    (a refused block may have blank labels). Two counts belong to the segment, before either branch, and repeat on
    each of its branch rows (don't sum them across branches):
        segment_short_conditions   conditions where fewer epochs were averaged than labelled (dropped at the
                                   block's edges, or no usable average)
        segment_epochs_saturated   epochs that overlap a saturation flag, summed over conditions (flagged, averaged)
    and per branch:
        conditions          condition groups stored in this branch (a stored waveform can still be all NaN)
        channels_left_out   (condition, channel) waveforms left out, with a reason in the block file (flat, NaN ...)
        detrend_*           (condition, channel) waveforms by her detrend choice (post-processing)
    """
    import h5py

    def text(v):
        return v.decode() if isinstance(v, bytes) else str(v)
    rows = []
    for path in paths:
        with h5py.File(path, "r") as f:
            block = {k: text(v) for k, v in f["block"].attrs.items()} if "block" in f else {}
            base = {"block_file": Path(path).name, "study_id": block.get("study_id", ""), "block": block.get("block", ""),
                    "status": text(f.attrs.get("status", "")), "code": text(f.attrs.get("code", ""))}
            segments = f["segments"] if "segments" in f else {}
            if not len(segments):
                rows.append(base)
                continue
            for stim, g in segments.items():
                counts = g["counts"][output] if "counts" in g and output in g["counts"] else None
                short = int((counts["averaged"][:] < counts["labelled"][:]).sum()) if counts is not None else 0
                saturated = int(g["saturated"]["epochs"][:].sum()) if "saturated" in g else 0
                for branch, b in (g[output].items() if output in g else []):
                    left_out, detrend = [], []
                    for cg in b.values():
                        left_out += [text(x) for x in cg["left_out"][:]]
                        detrend += [text(x) for x in cg["detrend"][:]]
                    rows.append({**base, "stim_contact": stim, "branch": branch,
                                 "branch_status": text(b.attrs["status"]), "conditions": len(b),
                                 "segment_short_conditions": short, "segment_epochs_saturated": saturated,
                                 "channels_left_out": sum(1 for x in left_out if x),
                                 "detrend_linear": detrend.count("linear"),
                                 "detrend_quadratic": detrend.count("quadratic"),
                                 "detrend_none": detrend.count("none")})
    table = pd.DataFrame(rows, columns=QC_COLUMNS)
    return (table.sort_values(["study_id", "block", "block_file", "stim_contact", "branch"], na_position="first")
            .reset_index(drop=True))
