"""
Cohort merge: block files in, the ERNA measure tables out (raw units and z units), with the steps that need more than
one block: the z-score baseline (a subject's single pulses across its blocks) and the coastline index's end time (the
latest time across a subject's signals of one condition).

merge_blocks(paths) works one subject at a time, so memory holds one subject's ERNA waveforms, never the cohort's:
    1. every file's summary is read without its waveforms (block_summary): its block labels, status, settings and
       each condition's end time. A refused block, a block with no waveforms of the output, or a branch that didn't
       finish is listed in "skipped" with its reason, not merged
    2. per subject, pass A: the single-pulse ERNA waveforms of every block give the z-score baselines
       (erna.zscore_baselines; Garrett's Q4 option B, single pulses only), one zero per channel and one ruler per
       baseline group
    3. pass B, block by block: every ERNA waveform (erna.select_erna_signals: her 7 pairs per lead, with target and
       stimulating) is measured raw (erna.erna_measures, erna.coastline_index) and z-scored (erna.apply_zscore) and
       measured again
The result doesn't depend on the order of paths: rows are sorted by their keys.

Baseline group (PROVISIONAL, X2 in PIPELINE.md): her z-score tables are one per target and stimulating status, i.e.
one per recording lead within one increment, each holding every depth. So the baseline is computed separately for
each (stage, branch, increment, recording lead): its ruler is per depth inside that (Q4's "(subject, depth)" read
within one of her tables) and its post window ends at that table's latest single-pulse time across depths, as hers.
The "depth" key of the baselines table is increment<k>_<depth>_<lead>. Retakes at one depth (increment1_depth1 and
increment1_depth1_v2) share their group, as both land under one depth label in her code; which retake counts is a
question for Garrett (PIPELINE.md), and each row keeps its block name so either can be filtered out.

Coastline end time: per (study_id, stage, branch, condition), the latest time across that subject's measured
waveforms of that condition (finished branches the profile measures) in every block merged (her end time across "all
tables"). So a subject's coastline indexes depend on which of its blocks are merged together.

Units: the measures are in the block files' units (volts) for units "V", in baseline SDs for units "z". The release
tables convert volts to mV (C6).
"""
import json

import h5py
import numpy as np
import pandas as pd

from analyze_dbs import erna
from analyze_dbs.blocks import BLOCK_FILE_VERSION, read_block

#the settings the merge reads from each block file's profile; one merge needs one value of each per stage
MERGE_SETTINGS = ("measure_branches", "max_peaks", "measure_window_ms", "zscore_pre_ms", "zscore_post_ms",
                  "zscore_baseline_condition")
#coastline noise window: the last 7 ms of the epoch (her stage 1 choice; erna.coastline_index's default)
COASTLINE_NOISE_MS = 7.0
KEYS = ["study_id", "stage", "increment", "depth", "block", "stim_contact", "lead", "branch", "condition", "channel"]
SKIPPED_COLUMNS = ["path", "study_id", "block", "stim_contact", "branch", "reason"]


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def block_summary(path, output: str = "dbs_bipolar") -> dict:
    """
    What a block file holds, without its waveforms
    Input: path: a block file (version BLOCK_FILE_VERSION), output: the waveform output to look at
    Returns: {"path", "status", "code", "reason", "block": the /block labels, "settings": the profile's settings,
        "branches": {(stim_contact, branch): status}, "missing": [segments without the output],
        "end_ms": {(branch, condition): latest time in ms, over the finished ("ok") branches}}
    Raises ValueError for a file of another block file version (blocks.read_block's rule)
    """
    with h5py.File(path, "r") as f:
        version = f.attrs.get("block_file_version")
        if version is None or float(version) != BLOCK_FILE_VERSION:
            raise ValueError(f"{path} has block_file_version {version!r}; this merge reads {BLOCK_FILE_VERSION} only")
        summary = {"path": str(path), "status": _text(f.attrs["status"]), "code": _text(f.attrs["code"]),
                   "reason": _text(f.attrs["reason"]), "settings": json.loads(_text(f.attrs["settings"]) or "{}"),
                   "block": {k: (int(v) if k == "increment" else _text(v)) for k, v in f["block"].attrs.items()},
                   "branches": {}, "missing": [], "end_ms": {}}
        for stim, g in f["segments"].items():
            if output not in g:
                summary["missing"].append(stim)
                continue
            for branch, b in g[output].items():
                summary["branches"][(stim, branch)] = _text(b.attrs["status"])
                if summary["branches"][(stim, branch)] != "ok": #a failed branch's waveforms aren't measured
                    continue
                for condition, cg in b.items():
                    n = cg["data"].shape[1]
                    end = (float(cg.attrs["tmin"]) + (n - 1) / float(cg.attrs["fs"])) * 1000
                    key = (branch, condition)
                    summary["end_ms"][key] = max(end, summary["end_ms"].get(key, -np.inf))
    return summary


def _settings(summaries: list) -> dict:
    #one value of each merge setting per stage, none still to be chosen
    chosen = {}
    for s in summaries:
        stage = s["block"].get("stage", "")
        values = {name: s["settings"].get(name) for name in MERGE_SETTINGS}
        missing = [n for n, v in values.items() if v is None or v == "REQUIRED"]
        if missing:
            raise ValueError(f"{s['path']}: its profile hasn't chosen {', '.join(missing)}, so it can't be measured")
        #erna_measures' RMS and peaks use their own fixed 3-20 ms window: another window would reach the coastline only
        if [float(v) for v in values["measure_window_ms"]] != [3.0, 20.0]:
            raise ValueError(f"{s['path']}: measure window {values['measure_window_ms']} ms; erna.erna_measures "
                             "measures 3 to 20 ms only")
        if stage in chosen and chosen[stage] != values:
            raise ValueError(f"the {stage} blocks were run with different measure settings ({s['path']} differs): "
                             "merge one run's block files at a time")
        chosen[stage] = values
    return chosen


def _erna_rows(block: dict, output: str, branches) -> pd.DataFrame:
    #one row per ERNA waveform of a block: labels, signal, times in ms
    rows = []
    labels = block["block"]
    for stim, seg in block["segments"].items():
        for branch, b in seg["outputs"].get(output, {}).items():
            if branch not in branches or b["status"] != "ok":
                continue
            for condition, c in b["conditions"].items():
                for channel, signal in zip(c["channels"], c["data"]):
                    rows.append({"study_id": labels["study_id"], "stage": labels.get("stage", ""),
                                 "increment": labels.get("increment"), "depth": labels.get("depth", ""),
                                 "block": labels["block"], "stim_contact": stim, "stim_lead": labels.get("stim_lead"),
                                 "branch": branch, "condition": condition, "channel": channel, "nave": c["nave"],
                                 "fs": c["fs"], "_signal": signal, "_times_ms": c["times"] * 1000})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    targets = pd.DataFrame([{"study_id": labels["study_id"], "target1": labels.get("target1", ""),
                             "target2": labels.get("target2", "")}])
    return erna.select_erna_signals(table, targets)


def _long(rows: pd.DataFrame) -> pd.DataFrame:
    #one row per sample, as zscore_baselines and apply_zscore read them; "depth" is the baseline group's depth key
    lengths = rows["_signal"].map(len).to_numpy()
    long = rows.drop(columns=["_signal", "_times_ms"]).loc[rows.index.repeat(lengths)].reset_index(drop=True)
    long["depth"] = [f"increment{i}_{d}_{lead}" for i, d, lead in zip(long["increment"], long["depth"], long["lead"])]
    long["time_ms"] = np.concatenate(rows["_times_ms"].to_list())
    long["value"] = np.concatenate(rows["_signal"].to_list())
    long["_row"] = np.repeat(np.arange(len(rows)), lengths)
    return long


def _measure(rows: pd.DataFrame, settings: dict, end_ms: dict, units: str) -> list:
    #erna_measures and the coastline index for each waveform row; a row with "_why" set isn't measured (NaN, reason)
    t1, t2 = settings["measure_window_ms"]
    out = []
    for r in rows.to_dict("records"):
        if r.get("_why"):
            m = erna.erna_measures(np.full(len(r["_signal"]), np.nan), r["_times_ms"], r["fs"],
                                   max_peaks=int(settings["max_peaks"]))
            m.update(coastline=np.nan, reason=r["_why"])
            out.append({**{k: r[k] for k in KEYS}, "target": r["target"], "stimulating": r["stimulating"],
                        "nave": r["nave"], "units": units, **m})
            continue
        m = erna.erna_measures(r["_signal"], r["_times_ms"], r["fs"], max_peaks=int(settings["max_peaks"]))
        try:
            m["coastline"] = erna.coastline_index(r["_signal"], r["_times_ms"], t1=t1, t2=t2,
                                                  noise_ms=COASTLINE_NOISE_MS,
                                                  end_ms=end_ms[(r["study_id"], r["stage"], r["branch"],
                                                                 r["condition"])])
        except erna.UnmeasurableWaveform as error:
            m["coastline"] = np.nan
            m["reason"] = m["reason"] or f"coastline: {error}"
        out.append({**{k: r[k] for k in KEYS}, "target": r["target"], "stimulating": r["stimulating"],
                    "nave": r["nave"], "units": units, **m})
    return out


def merge_blocks(paths, output: str = "dbs_bipolar", echo=None) -> dict:
    """
    The ERNA measure tables of a set of block files (the module docstring has the steps)
    Input: paths: block files (one run's, from `erna run`), output: the waveform output measured (her pairs are in
        dbs_bipolar), echo: a function given one line per subject as it finishes (print), or None
    Returns: {
        "measures": one row per ERNA waveform and units ("V", then "z"): KEYS, target, stimulating, nave, units, then
            erna.erna_measures' columns and coastline. Sorted by KEYS and units
        "baselines": the z-score zero of each channel and ruler of each group: study_id, stage, branch, depth (the
            group key, increment<k>_<depth>_<recording lead>), stim_contact, channel, zero, ruler
        "skipped": what wasn't merged and why: path, study_id, block, stim_contact, branch, reason (SKIPPED_COLUMNS)
        "end_ms": the coastline end time used per (study_id, stage, branch, condition)
    }
    Raises ValueError when a block is given twice, when the blocks of one stage were run with different measure
        settings or a setting still to be
        chosen (merge one run at a time), a measure window other than 3-20 ms, or when a subject's blocks disagree on
        its targets
    """
    summaries = [block_summary(p, output) for p in paths]
    #one block once: a block listed twice (or two files of one block) would double its rows and its baseline weight
    seen = {}
    for s in summaries:
        key = (s["block"].get("study_id", ""), s["block"].get("stage", ""), s["block"].get("block", ""))
        if s["status"] in ("done", "partial") and key in seen:
            raise ValueError(f"{key} is in {seen[key]} and {s['path']}: merge each block once")
        seen.setdefault(key, s["path"])
    skipped = []

    def skip(s, reason, stim="", branch=""):
        b = s["block"]
        skipped.append({"path": s["path"], "study_id": b.get("study_id", ""), "block": b.get("block", ""),
                        "stim_contact": stim, "branch": branch, "reason": reason})
    usable = []
    for s in summaries:
        if s["status"] not in ("done", "partial"):
            skip(s, f"{s['status']} {s['code']}: {s['reason']}")
        elif not s["branches"]:
            skip(s, f"no {output} waveforms")
        else:
            usable.append(s)
    settings = _settings(usable)
    for s in usable:
        measured = settings[s["block"].get("stage", "")]["measure_branches"]
        for stim in s["missing"]:
            skip(s, f"no {output} waveforms in this segment", stim=stim)
        for (stim, branch), status in sorted(s["branches"].items()):
            if branch not in measured:
                skip(s, "not a branch this profile measures", stim, branch)
            elif status != "ok":
                skip(s, f"branch status: {status}", stim, branch)
    #a subject's targets must agree across its blocks: they label every row
    targets = {}
    for s in usable:
        key, value = s["block"]["study_id"], (s["block"].get("target1", ""), s["block"].get("target2", ""))
        if targets.setdefault(key, value) != value:
            raise ValueError(f"{key}'s blocks disagree on its targets ({targets[key]} and {value})")
    #coastline end time: the latest time per subject, stage, branch and condition, over every measured waveform
    end_ms = {}
    for s in usable:
        b = s["block"]
        measured = settings[b.get("stage", "")]["measure_branches"]
        for (branch, condition), end in s["end_ms"].items():
            if branch in measured:
                key = (b["study_id"], b.get("stage", ""), branch, condition)
                end_ms[key] = max(end, end_ms.get(key, -np.inf))
    measures, baselines = [], []
    partition = ["stage", "branch", "increment", "lead"] #one of her z-score tables: one lead in one increment
    for study in sorted({s["block"]["study_id"] for s in usable}):
        mine = sorted((s for s in usable if s["block"]["study_id"] == study), key=lambda s: s["path"])
        #pass A: the single pulses of every block of this subject
        singles = []
        for s in mine:
            stage_settings = settings[s["block"].get("stage", "")]
            rows = _erna_rows(read_block(s["path"]), output, stage_settings["measure_branches"])
            if rows.empty:
                skip(s, "no ERNA pair among its waveforms")
                continue
            singles.append(rows[rows["condition"] == stage_settings["zscore_baseline_condition"]])
        singles = pd.concat(singles, ignore_index=True) if singles else pd.DataFrame()
        zeros = {}
        for key, part in (singles.groupby(partition) if not singles.empty else []):
            stage_settings = settings[key[0]]
            means, sds = erna.zscore_baselines(_long(part), pre=tuple(stage_settings["zscore_pre_ms"]),
                                               post_ms=stage_settings["zscore_post_ms"],
                                               baseline_condition=stage_settings["zscore_baseline_condition"])
            zeros[key] = (means, sds)
            table = means.rename("zero").reset_index().join(sds.rename("ruler"), on=["study_id", "depth"])
            baselines.append(table.assign(stage=key[0], branch=key[1]))
        #pass B: every ERNA waveform, raw then z-scored
        for s in mine:
            stage = s["block"].get("stage", "")
            rows = _erna_rows(read_block(s["path"]), output, settings[stage]["measure_branches"])
            if rows.empty:
                continue
            rows = rows.reset_index(drop=True)
            measures += _measure(rows, settings[stage], end_ms, "V")
            for key, part in rows.groupby(partition):
                part = part.reset_index(drop=True)
                if key in zeros:
                    z = erna.apply_zscore(_long(part), zeros[key])
                    by_row = z.groupby("_row", sort=True)
                    part["_signal"] = [g["value_z"].to_numpy() for _, g in by_row]
                    #a channel or depth with no baseline: its z rows say so instead of a generic "NaN" reason
                    no_zero = by_row["zero"].first().isna().to_numpy()
                    no_ruler = by_row["ruler"].first().isna().to_numpy()
                    part["_why"] = np.where(no_zero, "z units: no single-pulse baseline for this channel",
                                            np.where(no_ruler, "z units: no single-pulse ruler at this depth", ""))
                else:
                    part["_why"] = "z units: no single-pulse baseline for this lead and increment"
                measures += _measure(part, settings[stage], end_ms, "z")
        if echo:
            echo(f"{study}: {len(mine)} block(s) merged")
    measure_table = pd.DataFrame(measures)
    if not measure_table.empty:
        measure_table = measure_table.sort_values(KEYS + ["units"], kind="stable").reset_index(drop=True)
    baseline_table = (pd.concat(baselines, ignore_index=True)[["study_id", "stage", "branch", "depth", "stim_contact",
                                                               "channel", "zero", "ruler"]]
                      .sort_values(["study_id", "stage", "branch", "depth", "stim_contact", "channel"])
                      .reset_index(drop=True) if baselines else pd.DataFrame())
    end_table = pd.DataFrame([{"study_id": k[0], "stage": k[1], "branch": k[2], "condition": k[3], "end_ms": v}
                              for k, v in sorted(end_ms.items())])
    skipped_table = (pd.DataFrame(skipped, columns=SKIPPED_COLUMNS).sort_values(SKIPPED_COLUMNS[:5])
                     .reset_index(drop=True))
    return {"measures": measure_table, "baselines": baseline_table, "skipped": skipped_table, "end_ms": end_table}
