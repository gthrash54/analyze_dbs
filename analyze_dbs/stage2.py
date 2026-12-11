"""
Stage 2 tables (UH BrainVision recordings from externalized leads): what preprocess_dbs's "stage2" profile wrote, as
tables to analyze. One segment per run (stim<contact>), DBS bipolar (her 12 pairs, her sign: lead1_c2-lead1_c3 is
c2 - c3) and common average, two branches: "not_deartifacted" (her PAR averages) and "deartifacted" (her DEA output;
a pair's de-artifacted waveform is its test pulse's response, the conditioning pulse's removed).

No measures and no z-scores: her stage 2 peak script crashes, and the measure window and the z baseline are still to
be chosen (PROFILES["stage2"]: measure_window_ms, zscore_* REQUIRED). Once chosen, erna.erna_measures can run on the
waveforms here as on stage 1's.

Time 0 is the epoch's own pulse (her TTL, 1 ms after the epoch start), in both branches: her export axis is fixed
there. In the de-artifacted branch the template was moved by her +-1 sample shift before it was subtracted, so the
template's own TTL can sit one sample either side of 0. Rest has no pulse: its time runs from its first kept sample.

Units: the block files hold volts; the tables are in mV.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dbs.blocks import read_block

PROFILE = "stage2"
INDEX_COLUMNS = ["study_id", "block", "stim_lead", "stim", "output", "branch", "branch_status", "condition", "nave",
                 "n_samples", "fs", "channels", "left_out"]
SKIPPED_COLUMNS = ["path", "study_id", "block", "reason"]


def _readable(paths, skipped: list):
    #yields (path, block) of each stage 2 file, refusing a recording given twice; other profiles and refused ones are
    #added to skipped. One file is read per step, so memory holds the recording being read and what the caller still
    #holds of the one or two before it, never every file's (the stage 2 block files are several GB together)
    seen = {}
    for path in sorted(map(str, paths)):
        block = None #this function's hold on the file before goes before the next file is read
        block = read_block(path)
        labels = block["block"]
        where = {"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", "")}
        if block["status"] == "refused":
            skipped.append({**where, "reason": f"refused {block['code']}: {block['reason']}"})
            continue
        if block["provenance"]["profile"] != PROFILE:
            skipped.append({**where, "reason": f"profile {block['provenance']['profile']!r}, not {PROFILE}"})
            continue
        key = (where["study_id"], where["block"])
        if key in seen:
            raise ValueError(f"{key} is in {seen[key]} and {path}: give each recording once")
        seen[key] = path
        if block["status"] == "partial":
            skipped.append({**where, "reason": f"partial: {block['reason']}"})
        yield path, block


def _walk(block):
    #(stim, output, branch, branch status, condition, its dict) for every stored average
    for stim, seg in block["segments"].items():
        for output, branches in seg["outputs"].items():
            for branch, b in branches.items():
                for condition, c in b["conditions"].items():
                    yield stim, output, branch, b["status"], condition, c


def stage2_index(paths) -> dict:
    """
    One row per stored average of every stage 2 block file in paths
    Returns: {"index": INDEX_COLUMNS (channels and left_out as ";"-joined text; left_out names the channels a branch
              left out and why), "skipped": files not read (another profile, refused) and partial ones (kept in the
              index, listed with their reason)}
    Raises ValueError for a recording in two stage 2 files that aren't refused (a refused copy is listed in skipped,
        whichever file name sorts first)
    """
    rows, skipped = [], []
    for _, block in _readable(paths, skipped):
        labels = block["block"]
        for stim, output, branch, status, condition, c in _walk(block):
            left = [f"{ch}: {w}" for ch, w in zip(c["channels"], c.get("left_out", [])) if w]
            rows.append({"study_id": labels.get("study_id", ""), "block": labels.get("block", ""),
                         "stim_lead": labels.get("stim_lead", ""), "stim": stim, "output": output, "branch": branch,
                         "branch_status": status, "condition": condition, "nave": c["nave"],
                         "n_samples": int(np.shape(c["data"])[1]), "fs": c["fs"], "channels": ";".join(c["channels"]),
                         "left_out": "; ".join(left)})
    return {"index": pd.DataFrame(rows, columns=INDEX_COLUMNS),
            "skipped": pd.DataFrame(skipped, columns=SKIPPED_COLUMNS)}


def stage2_waveforms(paths, output="dbs_bipolar", branch="deartifacted", conditions=None, channels=None,
                     stims=None) -> pd.DataFrame:
    """
    Stage 2 averages as one long table, one row per sample, for plots and analysis
    Input: paths: block files; output: "dbs_bipolar" or "dbs_commonavg"; branch: "deartifacted" or
        "not_deartifacted"; conditions, channels, stims: None for all, or lists of names (e.g. ["single",
        "pair_isi2"], ["lead1_c3-lead1_c4"], ["stim3"])
    Returns: study_id, block, stim_lead, stim, output, branch, condition, nave, channel, time_ms, value_mV. A channel
        left out (all NaN) has no rows
    One block file is read at a time, and the conditions, channels and stims asked for are picked before any row is
    made. The full set (every run, condition and channel) is hundreds of millions of samples: pick what is needed
    Raises ValueError for a recording given twice, as stage2_index
    """
    parts = []
    for _, block in _readable(paths, []):
        labels = block["block"]
        for stim, out_name, branch_name, _, condition, c in _walk(block):
            if out_name != output or branch_name != branch or (conditions is not None and condition not in conditions) \
                    or (stims is not None and stim not in stims):
                continue
            times = np.asarray(c["times"]) * 1000
            for channel, signal in zip(c["channels"], c["data"]):
                if (channels is not None and channel not in channels) or not np.isfinite(signal).any():
                    continue
                n = len(signal)
                parts.append(pd.DataFrame({
                    "study_id": labels.get("study_id", ""), "block": labels.get("block", ""),
                    "stim_lead": labels.get("stim_lead", ""), "stim": stim, "output": out_name, "branch": branch_name,
                    "condition": condition, "nave": c["nave"], "channel": channel, "time_ms": times[:n],
                    "value_mV": np.asarray(signal) * 1000}))
    columns = ["study_id", "block", "stim_lead", "stim", "output", "branch", "condition", "nave", "channel", "time_ms",
               "value_mV"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def write_tables(paths, out_dir) -> dict:
    """stage2_index written as CSV in out_dir: stage2_index.csv and stage2_skipped.csv. Returns stage2_index's dict"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = stage2_index(paths)
    tables["index"].to_csv(out_dir / "stage2_index.csv", index=False)
    tables["skipped"].to_csv(out_dir / "stage2_skipped.csv", index=False)
    return tables
