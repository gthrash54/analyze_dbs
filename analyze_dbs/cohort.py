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
