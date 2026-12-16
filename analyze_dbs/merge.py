"""
Cohort merge: block files in, the ERNA measure tables out (raw units and z units), with the steps that need more than
one block: the z-score baseline (a subject's single pulses across its blocks) and the coastline index's end time (the
latest time across a subject's signals of one condition).

merge_blocks(paths) works one subject at a time, so memory holds one subject's ERNA waveforms, never the cohort's:
    1. every file's summary is read without its waveforms (block_summary): its block labels, status, settings and
       branches. A refused block, a block with no waveforms of the output, or a branch that didn't finish is listed
       in "skipped" with its reason, not merged
    2. per subject, its ERNA waveforms (erna.select_erna_signals: her 7 pairs per lead, with target and stimulating)
       are read from every block once
    3. pass A: the single-pulse ERNA waveforms of every block give the z-score baselines
       (erna.zscore_baselines; Garrett's Q4 option B, single pulses only), one zero per channel and one ruler per
       baseline group
    4. her hand exclusions (HAND_EXCLUSIONS) are dropped; the rows left give the coastline end times
    5. pass B, block by block: every ERNA waveform left is measured raw (erna.erna_measures, erna.coastline_index) and
       z-scored (erna.apply_zscore) and measured again
The result doesn't depend on the order of paths: rows are sorted by their keys.

Baseline group (PROVISIONAL, X2 in PIPELINE.md): her z-score tables are one per target and stimulating status, i.e.
one per recording lead within one increment, each holding every depth. So the baseline is computed separately for
each (stage, branch, increment, recording lead): its ruler is per depth inside that (Q4's "(subject, depth)" read
within one of her tables) and its post window ends at that table's latest single-pulse time across depths, as hers.
The "depth" key of the baselines table is the block name and the recording lead (increment1_depth1_lead1;
increment1_depth1_v2_lead1 for a retake): one ruler per take. Retakes (Garrett, 2026-12-15: keep both, mark the
retake): every row has a retake column (retake_of: "v2", "v3", or "2" for increment2_depth1_2; blank for a first
take), and each take has its own z baseline: its own ruler and, per channel, its own zero. Keyed by the block, two
takes are never pooled, however their names are spelled. Her code puts both takes under one depth label, so they shared one
ruler. Pooled under one key, the two recordings' level difference would count as noise in the ruler and shift both
zeros. Her hand exclusions match the depth label, so they drop every take at that depth, as hers.

Coastline end time: per (study_id, stage, branch, condition), the latest time with a sample, across that subject's
ERNA waveforms of that condition (finished branches the profile measures, her hand exclusions dropped) in every block
merged: her end time across "all tables", taken after her exclusions (FASTER.m:339-342, then 363-368). Rows that
aren't her ERNA pairs, rows left out (NaN throughout) and the NaN tail of a lead trimmed shorter than the other don't
count, because her tables hold none of them. So a subject's coastline indexes depend on which of its blocks are
merged together.

Hand exclusions (HAND_EXCLUSIONS): her FASTER.m:339-342 drops the stimulating STN rows of uh3004 depth4 and of uh3005,
uh3010 and uh3012 depth1, after her z-score and before her coastline end (FASTER.m:363-368). Same order here: they
are in pass A (their single pulses can set the post window's end for the other depths of their table, as in hers;
under option B their values touch only their own channels' zeros and their own depth's ruler), then dropped before
the end times and pass B. Their baseline rows are left out of the baselines table, and the dropped rows are listed in
"skipped".

Units: the measures are in the block files' units (volts) for units "V", in baseline SDs for units "z". The release
tables convert volts to mV (C6).

increment_waveforms(paths) gives the same ERNA waveforms as one long table in mV, one row per sample, for plots.
"""
import json
import re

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
KEYS = ["study_id", "stage", "increment", "depth", "retake", "block", "stim_contact", "lead", "branch", "condition",
        "channel"]
WAVEFORM_COLUMNS = KEYS + ["target", "stimulating", "nave", "time_ms", "value_mV"]
PROFILE = "stage1" #the profile of the increment block files (crosstalk blocks are stage 1 too, with their own profile)
SKIPPED_COLUMNS = ["path", "study_id", "block", "stim_contact", "branch", "reason"]
#her hand exclusions (incrementingExperiment_pull_wave_parameters_FASTER.m:339-342): (study_id, depth, target,
#stimulating). Her depth is the depth label alone, so every increment at that depth is matched
HAND_EXCLUSIONS = (("uh3004", "depth4", "stn", True), ("uh3005", "depth1", "stn", True),
                   ("uh3010", "depth1", "stn", True), ("uh3012", "depth1", "stn", True))


#a retake's mark at the end of its block name: _v2, _v3 (any block), or _2, _1 after an increment's depth
#(increment2_depth1_2). A stage 2 name like dbs1_2 (lead 1, contact 2) isn't a retake
#(any case, as cohort.py accepts Increment1depth2)
_RETAKE = (re.compile(r"_(v\d+)$", re.IGNORECASE), re.compile(r"^increment\d+_?depth\d+_(\d+)$", re.IGNORECASE))


def retake_of(block) -> str:
    """
    The take mark of a block name, lowercased: "v2" for increment1_depth1_v2, STN_dbs1_V2 or stage2_lead2_v2, "2"
    for increment2_depth1_2 or Increment1depth2_2, and "" for a first take (increment1_depth1, increment1depth1,
    contact3, dbs1_2)
    """
    for pattern in _RETAKE:
        found = pattern.search(str(block))
        if found:
            return found.group(1).lower()
    return ""


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def block_summary(path, output: str = "dbs_bipolar") -> dict:
    """
    What a block file holds, without its waveforms
    Input: path: a block file (version BLOCK_FILE_VERSION), output: the waveform output to look at
    Returns: {"path", "status", "code", "reason", "profile", "block": the /block labels, "settings": the profile's
        settings, "branches": {(stim_contact, branch): status}, "missing": [segments without the output]}
    Raises ValueError for a file of another block file version (blocks.read_block's rule)
    """
    with h5py.File(path, "r") as f:
        version = f.attrs.get("block_file_version")
        if version is None or float(version) != BLOCK_FILE_VERSION:
            raise ValueError(f"{path} has block_file_version {version!r}; this merge reads {BLOCK_FILE_VERSION} only")
        summary = {"path": str(path), "status": _text(f.attrs["status"]), "code": _text(f.attrs["code"]),
                   "reason": _text(f.attrs["reason"]), "profile": _text(f.attrs.get("profile", "")),
                   "settings": json.loads(_text(f.attrs["settings"]) or "{}"),
                   "block": {k: (int(v) if k == "increment" else _text(v)) for k, v in f["block"].attrs.items()},
                   "branches": {}, "missing": []}
        for stim, g in f["segments"].items():
            if output not in g:
                summary["missing"].append(stim)
                continue
            for branch, b in g[output].items():
                summary["branches"][(stim, branch)] = _text(b.attrs["status"])
    return summary


def _each_block_once(summaries: list, verb: str) -> None:
    #one block once: a block listed twice (or two files of one block) would double its rows and its baseline weight
    seen = {}
    for s in summaries:
        key = (s["block"].get("study_id", ""), s["block"].get("stage", ""), s["block"].get("block", ""))
        if s["status"] not in ("done", "partial"): #a refused file gives nothing, so it can't double a block
            continue
        if key in seen:
            raise ValueError(f"{key} is in {seen[key]} and {s['path']}: {verb} each block once")
        seen[key] = s["path"]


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


def _without_nan_tail(signal, times_ms):
    #preprocess_dbs trims each lead (and ECoG strip) on its own, as hers: a lead that ends earlier than the other has a
    #NaN tail in the block file. Measured over its own samples, as her tables hold them. A row NaN throughout (left
    #out, with its reason) stays as it is
    #NaN only: an infinite value is a fault the measures refuse, not padding, so it stays
    kept = np.flatnonzero(~np.isnan(signal))
    if len(kept) == 0:
        return signal, times_ms
    return signal[:kept[-1] + 1], times_ms[:kept[-1] + 1]


def _excluded(rows: pd.DataFrame, exclusions) -> np.ndarray:
    #True for the rows her hand exclusions drop: (study_id, depth, target, stimulating)
    drop = np.zeros(len(rows), dtype=bool)
    for study, depth, target, stimulating in exclusions:
        drop |= ((rows["study_id"] == study) & (rows["depth"] == depth) & (rows["target"] == target)
                 & (rows["stimulating"] == stimulating)).to_numpy()
    return drop


def _end_times(rows: pd.DataFrame) -> dict:
    #coastline end per (study_id, stage, branch, condition): the latest time with a sample, over rows with any sample
    ends = {}
    for r in rows.to_dict("records"):
        if (~np.isnan(r["_signal"])).any(): #tails are already off (_without_nan_tail); a NaN row has no end
            key = (r["study_id"], r["stage"], r["branch"], r["condition"])
            ends[key] = max(float(r["_times_ms"][-1]), ends.get(key, -np.inf))
    return ends


def _zscore_long(rows: pd.DataFrame) -> pd.DataFrame:
    #_long with each channel keyed by its block too: a retake's channel is another channel, with its own zero
    long = _long(rows)
    long["stim_contact"] = long["block"].astype(str) + "/" + long["stim_contact"].astype(str)
    return long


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
                    signal, times_ms = _without_nan_tail(signal, c["times"] * 1000)
                    rows.append({"study_id": labels["study_id"], "stage": labels.get("stage", ""),
                                 "increment": labels.get("increment"), "depth": labels.get("depth", ""),
                                 "retake": retake_of(labels["block"]), "block": labels["block"], "stim_contact": stim, "stim_lead": labels.get("stim_lead"),
                                 "branch": branch, "condition": condition, "channel": channel, "nave": c["nave"],
                                 "fs": c["fs"], "_signal": signal, "_times_ms": times_ms})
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
    #each take its own ruler (Garrett, 2026-12-15): the group is the block (one take) and the recording lead. For
    #the usual names that is increment<k>_<depth>[_<take>]_<lead>
    long["depth"] = [f"{b}_{lead}" for b, lead in zip(long["block"], long["lead"])]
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
        end = end_ms.get((r["study_id"], r["stage"], r["branch"], r["condition"]))
        if end is None: #no ERNA row of this condition has a sample, so nothing sets its end
            m["coastline"] = np.nan
            m["reason"] = m["reason"] or "coastline: no ERNA waveform of this condition has a sample to set its end"
            out.append({**{k: r[k] for k in KEYS}, "target": r["target"], "stimulating": r["stimulating"],
                        "nave": r["nave"], "units": units, **m})
            continue
        try:
            m["coastline"] = erna.coastline_index(r["_signal"], r["_times_ms"], t1=t1, t2=t2,
                                                  noise_ms=COASTLINE_NOISE_MS, end_ms=end)
        except erna.UnmeasurableWaveform as error:
            m["coastline"] = np.nan
            m["reason"] = m["reason"] or f"coastline: {error}"
        out.append({**{k: r[k] for k in KEYS}, "target": r["target"], "stimulating": r["stimulating"],
                    "nave": r["nave"], "units": units, **m})
    return out


def merge_blocks(paths, output: str = "dbs_bipolar", echo=None, exclusions=HAND_EXCLUSIONS) -> dict:
    """
    The ERNA measure tables of a set of block files (the module docstring has the steps)
    Input: paths: block files (one run's, from `erna run`), output: the waveform output measured (her pairs are in
        dbs_bipolar), echo: a function given one line per subject as it finishes (print), or None, exclusions: rows
        dropped before anything is measured, (study_id, depth, target, stimulating) each; her hand exclusions by
        default, () for none. Dropped rows are listed in "skipped"
    Returns: {
        "measures": one row per ERNA waveform and units ("V", then "z"): KEYS, target, stimulating, nave, units, then
            erna.erna_measures' columns and coastline. Sorted by KEYS and units
        "baselines": the z-score zero of each channel and ruler of each group: study_id, stage, branch, depth (the
            group key: the block name and the recording lead, e.g. increment1_depth1_v2_lead1), block, stim_contact,
            channel, zero, ruler
        "skipped": what wasn't merged and why: path, study_id, block, stim_contact, branch, reason (SKIPPED_COLUMNS)
        "end_ms": the coastline end time used per (study_id, stage, branch, condition)
    }
    Raises ValueError when a block is given twice, when the blocks of one stage were run with different measure
        settings or a setting still to be
        chosen (merge one run at a time), a measure window other than 3-20 ms, or when a subject's blocks disagree on
        its targets
    """
    exclusions = tuple(exclusions) #read once per block, so an iterator would be used up by the first
    summaries = [block_summary(p, output) for p in paths]
    _each_block_once(summaries, "merge")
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
    end_ms = {}
    measures, baselines = [], []
    partition = ["stage", "branch", "increment", "lead"] #one of her z-score tables: one lead in one increment
    for study in sorted({s["block"]["study_id"] for s in usable}):
        mine = sorted((s for s in usable if s["block"]["study_id"] == study), key=lambda s: s["path"])
        #this subject's ERNA waveforms, block by block, with the rows her hand exclusions drop marked
        subject_rows = []
        for s in mine:
            rows = _erna_rows(read_block(s["path"]), output, settings[s["block"].get("stage", "")]["measure_branches"])
            if rows.empty:
                skip(s, "no ERNA pair among its waveforms")
                continue
            subject_rows.append((s, rows, _excluded(rows, exclusions)))
        #pass A: the single pulses of every block of this subject, the excluded rows too (her z-score comes first)
        singles = []
        for s, rows, _ in subject_rows:
            stage_settings = settings[s["block"].get("stage", "")]
            singles.append(rows[rows["condition"] == stage_settings["zscore_baseline_condition"]])
        singles = pd.concat(singles, ignore_index=True) if singles else pd.DataFrame()
        zeros, subject_baselines = {}, []
        for key, part in (singles.groupby(partition) if not singles.empty else []):
            stage_settings = settings[key[0]]
            means, sds = erna.zscore_baselines(_zscore_long(part), pre=tuple(stage_settings["zscore_pre_ms"]),
                                               post_ms=stage_settings["zscore_post_ms"],
                                               baseline_condition=stage_settings["zscore_baseline_condition"])
            zeros[key] = (means, sds)
            if means.empty: #no single-pulse sample in either window: no baseline row (the z rows say why)
                continue
            table = means.rename("zero").reset_index().join(sds.rename("ruler"), on=["study_id", "depth"])
            table[["block", "stim_contact"]] = table["stim_contact"].str.rsplit("/", n=1, expand=True)
            subject_baselines.append(table.assign(stage=key[0], branch=key[1]))
        #her hand exclusions go now, before the end times and the measures; their channels' baseline rows go too
        kept_rows, gone = [], set()
        for s, rows, drop in subject_rows:
            for stim, branch in sorted(set(zip(rows["stim_contact"][drop], rows["branch"][drop]))):
                skip(s, "hand exclusion: rows of an excluded study, depth, target and stimulating status "
                        "(hers by default, FASTER.m:339-342)", stim, branch)
            gone |= set(rows.loc[drop, ["stage", "branch", "block", "stim_contact", "channel"]].itertuples(index=False,
                                                                                                         name=None))
            if not drop.all():
                kept_rows.append((s, rows[~drop].reset_index(drop=True)))
        for table in subject_baselines:
            keys = table[["stage", "branch", "block", "stim_contact", "channel"]].itertuples(index=False, name=None)
            baselines.append(table[[k not in gone for k in keys]])
        #coastline end times, from the rows measured
        for _, rows in kept_rows:
            for key, end in _end_times(rows).items():
                end_ms[key] = max(end, end_ms.get(key, -np.inf))
        #pass B: every ERNA waveform, raw then z-scored
        for s, rows in kept_rows:
            stage = s["block"].get("stage", "")
            measures += _measure(rows, settings[stage], end_ms, "V")
            for key, part in rows.groupby(partition):
                part = part.reset_index(drop=True)
                if key in zeros:
                    z = erna.apply_zscore(_zscore_long(part), zeros[key])
                    by_row = z.groupby("_row", sort=True)
                    part["_signal"] = [g["value_z"].to_numpy() for _, g in by_row]
                    #a channel or depth with no baseline: its z rows say so instead of a generic "NaN" reason
                    no_zero = by_row["zero"].first().isna().to_numpy()
                    ruler = by_row["ruler"].first() #0 when every baseline sample is equal: no ruler either
                    no_ruler = (ruler.isna() | (ruler <= 0)).to_numpy()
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
    baseline_table = (pd.concat(baselines, ignore_index=True)[["study_id", "stage", "branch", "depth", "block",
                                                               "stim_contact", "channel", "zero", "ruler"]]
                      .sort_values(["study_id", "stage", "branch", "depth", "block", "stim_contact", "channel"])
                      .reset_index(drop=True) if baselines else pd.DataFrame())
    end_table = pd.DataFrame([{"study_id": k[0], "stage": k[1], "branch": k[2], "condition": k[3], "end_ms": v}
                              for k, v in sorted(end_ms.items())],
                             columns=["study_id", "stage", "branch", "condition", "end_ms"])
    skipped_table = (pd.DataFrame(skipped, columns=SKIPPED_COLUMNS).sort_values(SKIPPED_COLUMNS[:5])
                     .reset_index(drop=True))
    return {"measures": measure_table, "baselines": baseline_table, "skipped": skipped_table, "end_ms": end_table}


def _block_waveforms(path, output: str, branch: str, wanted: dict, exclusions):
    #one block file's part of increment_waveforms' table, or None when nothing of it is asked for. In its own function
    #so that nothing of the block is still held when the next file is read
    rows = _erna_rows(read_block(path), output, (branch,))
    if rows.empty:
        return None
    keep = ~_excluded(rows, exclusions) & rows["_signal"].map(lambda v: bool(np.isfinite(v).any())).to_numpy()
    for column, names in wanted.items():
        keep &= rows[column].isin(names).to_numpy()
    rows = rows[keep]
    if rows.empty:
        return None
    lengths = rows["_signal"].map(len).to_numpy()
    part = rows[WAVEFORM_COLUMNS[:-2]].loc[rows.index.repeat(lengths)].reset_index(drop=True)
    part["time_ms"] = np.concatenate(rows["_times_ms"].to_list())
    part["value_mV"] = np.concatenate(rows["_signal"].to_list()) * 1000
    return part


def increment_waveforms(paths, output: str = "dbs_bipolar", branch: str = "deartifacted", conditions=None,
                        channels=None, stims=None, exclusions=HAND_EXCLUSIONS) -> pd.DataFrame:
    """
    The averaged ERNA waveforms of stage 1 increment block files as one long table, for plots: one row per sample
    Input: paths: block files (refused files and other profiles' files are passed over); output: as merge_blocks;
        branch: "deartifacted" or "not_deartifacted"; conditions, channels, stims: None for all, or a name or a list
        of names (e.g. ["single", "burst_10"], ["lead1_c3-lead1_c2"], ["stim3"]); exclusions: as merge_blocks (her
        hand exclusions by default, () for none)
    Returns: WAVEFORM_COLUMNS: KEYS, target, stimulating, nave, time_ms (0 = the artifact peak, as the measures),
        value_mV. Rows follow the sorted paths, then each block file's own order
    The waveforms are read as merge_blocks reads them: her ERNA pairs (erna.select_erna_signals) of the segments
    whose branch finished, without a shorter lead's NaN tail, her hand exclusions dropped. A partial block gives the
    segments it has. Two differences from the measure table: the branch asked for is given whenever it finished, also
    one the profile doesn't measure (measure_branches), and a channel with no finite sample (left out) has no rows
    here, where the measure table keeps its row with the reason
    No z units here. merge_blocks z-scores a waveform as (value - zero) / ruler with the zero and ruler of its row of
    the baselines table (the row with the same study_id, stage, branch, block, stim_contact and channel), all three
    in the same units: merge_blocks' baselines are in volts (so value_mV / 1000), the release's baselines_mV.csv in mV
    One block file is read at a time, and its rows are picked before their samples are spread out into the table.
    All the waveforms of one block together are millions of rows: pick what is needed
    Raises ValueError for a block given twice, as merge_blocks. Every file's labels are read first (block_summary),
        so a file that isn't a block file raises too
    """
    exclusions = tuple(exclusions)
    wanted = {column: ([names] if isinstance(names, str) else list(names))
              for column, names in (("condition", conditions), ("channel", channels), ("stim_contact", stims))
              if names is not None}
    summaries = [s for s in (block_summary(p, output) for p in sorted(map(str, paths)))
                 if s["status"] in ("done", "partial") and s["profile"] == PROFILE]
    _each_block_once(summaries, "give")
    parts = [_block_waveforms(s["path"], output, branch, wanted, exclusions) for s in summaries]
    parts = [part for part in parts if part is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=WAVEFORM_COLUMNS)
