"""
Stage 2 tables (UH BrainVision recordings from externalized leads): what preprocess_dbs's "stage2" profile wrote, as
tables to analyze. One segment per run (stim<contact>), DBS bipolar (her 12 pairs, her sign: lead1_c2-lead1_c3 is
c2 - c3) and common average, two branches: "not_deartifacted" (her PAR averages) and "deartifacted" (her DEA output;
a pair's de-artifacted waveform is its test pulse's response, the conditioning pulse's removed).

Measures (stage2_measures; Garrett, 2026-12-15: "same as stage 1"): her stage 2 peak script crashes, so the stage 1
measures are used. Each de-artifacted DBS bipolar waveform of her 7 ERNA pairs (erna.STAGE2_ERNA_PAIRS: her stage 1
pairs, named as stage 2 names them) on each lead recorded gets erna.erna_measures (3-20 ms, 600 Hz low-pass, up to 8
peaks) and the coastline index, raw and in z units. As stage 1, the lead not stimulated is kept, with stimulating
False. Rest isn't measured (no pulse at time 0); the sham singles
(single_zero) are, as a no-stimulation control.
- z baseline: per recording and stim contact (one segment) and recording lead, as stage 1's is per recording lead,
  from the segment's stimulated single pulses: each channel's zero is the mean of its last 5 ms, the ruler the SD
  pooled over that lead's channels in the segment (erna.zscore_baselines with no pre window: the epochs start at -1
  ms, so stage 1's -2 to -1 ms has no samples). A segment with no single pulse has no z values (the reason says so)
- coastline end: per subject, branch and condition, the latest time with a sample across the subject's stage 2
  waveforms of that condition (stage 1's rule, merge.py), so the files are read twice
The settings come from each file's profile, and every file must have been run with one set (as merge.merge_blocks):
files run before the stage 2 measures were chosen are listed in skipped, not measured. A subject's files must agree
on its targets. Partial files are measured and their reasons listed (the runs or conditions they lack).

Time 0 is the epoch's own pulse (her TTL, 1 ms after the epoch start), in both branches: her export axis is fixed
there. In the de-artifacted branch the template was moved by her +-1 sample shift before it was subtracted, so the
template's own TTL can sit one sample either side of 0. Rest has no pulse: its time runs from its first kept sample.

Units: the block files hold volts; the tables are in mV.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dbs import erna
from analyze_dbs.blocks import read_block
from analyze_dbs.merge import COASTLINE_NOISE_MS, MERGE_SETTINGS, _without_nan_tail, retake_of
from analyze_dbs.release import FLOAT_FORMAT, _volt_columns

PROFILE = "stage2"
INDEX_COLUMNS = ["study_id", "block", "stim_lead", "stim", "output", "branch", "branch_status", "condition", "nave",
                 "n_samples", "fs", "channels", "left_out"]
SKIPPED_COLUMNS = ["path", "study_id", "block", "reason"]
MEASURE_KEYS = ["study_id", "block", "retake", "stim", "stim_lead", "lead", "target", "stimulating", "branch",
                "condition", "channel"]
MEASURE_SKIPPED_COLUMNS = ["path", "study_id", "block", "stim", "branch", "reason"]
BASELINE_COLUMNS = ["study_id", "block", "stim", "lead", "channel", "zero", "ruler"]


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


def _measure_settings(block, path="") -> tuple:
    #the file's profile settings the measures read, or (None, why) for a file run before they were chosen. A chosen
    #window erna_measures can't measure raises, as merge.merge_blocks does
    s = block["provenance"]["settings"] or {}
    values = {name: s.get(name) for name in MERGE_SETTINGS}
    missing = [n for n, v in values.items() if v is None or v == "REQUIRED"]
    if missing:
        return None, f"its profile hasn't chosen {', '.join(missing)}: run it again with a preprocess_dbs that has"
    #erna_measures' RMS and peaks use their own fixed 3-20 ms window
    if [float(v) for v in values["measure_window_ms"]] != [3.0, 20.0]:
        raise ValueError(f"{path}: measure window {values['measure_window_ms']} ms; erna.erna_measures measures 3 to "
                         "20 ms only")
    return values, ""


def _erna_rows(block, settings, skipped=None, path="") -> pd.DataFrame:
    #one row per ERNA waveform of the file's measured branches: labels, nave, fs, signal (NaN tail off), times in ms.
    #Branches the profile doesn't measure or that didn't finish go to skipped when a list is given
    labels = block["block"]
    where = {"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", "")}
    rows = []
    for stim, seg in block["segments"].items():
        branches = seg["outputs"].get("dbs_bipolar")
        if branches is None:
            if skipped is not None:
                skipped.append({**where, "stim": stim, "branch": "", "reason": "no dbs_bipolar waveforms"})
            continue
        for branch, b in branches.items():
            if branch not in settings["measure_branches"] or b["status"] != "ok":
                if skipped is not None:
                    skipped.append({**where, "stim": stim, "branch": branch,
                                    "reason": "not a branch this profile measures"
                                    if branch not in settings["measure_branches"] else f"branch status: {b['status']}"})
                continue
            for condition, c in b["conditions"].items():
                if condition == "rest": #no pulse at time 0: nothing to measure from
                    continue
                times = np.asarray(c["times"], dtype=float) * 1000
                for channel, signal in zip(c["channels"], c["data"]):
                    signal, times_ms = _without_nan_tail(np.asarray(signal, dtype=float), times[:len(signal)])
                    rows.append({**{k: where[k] for k in ("study_id", "block")},
                                 "retake": retake_of(where["block"]), "stim": stim,
                                 "stim_lead": labels.get("stim_lead", ""), "branch": branch, "condition": condition,
                                 "channel": channel, "nave": c["nave"], "fs": c["fs"], "_signal": signal,
                                 "_times_ms": times_ms})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    targets = pd.DataFrame([{"study_id": labels["study_id"], "target1": labels.get("target1", ""),
                             "target2": labels.get("target2", "")}])
    return erna.select_erna_signals(table, targets, pairs=erna.STAGE2_ERNA_PAIRS).reset_index(drop=True)


def _ends(rows: pd.DataFrame) -> dict:
    #coastline end per (study_id, branch, condition): the latest time with a sample, over rows with any sample
    ends = {}
    for r in rows.to_dict("records"):
        if (~np.isnan(r["_signal"])).any():
            key = (r["study_id"], r["branch"], r["condition"])
            ends[key] = max(float(r["_times_ms"][-1]), ends.get(key, -np.inf))
    return ends


def _measure(rows: pd.DataFrame, settings: dict, end_ms: dict, units: str) -> list:
    #erna_measures and the coastline index for each row; a row with "_why" set isn't measured (NaN, its reason)
    t1, t2 = settings["measure_window_ms"]
    out = []
    for r in rows.to_dict("records"):
        labels = {**{k: r[k] for k in MEASURE_KEYS}, "nave": r["nave"], "units": units}
        if r.get("_why"):
            m = erna.erna_measures(np.full(len(r["_signal"]), np.nan), r["_times_ms"], r["fs"],
                                   max_peaks=int(settings["max_peaks"]))
            m.update(coastline=np.nan, reason=r["_why"])
            out.append({**labels, **m})
            continue
        m = erna.erna_measures(r["_signal"], r["_times_ms"], r["fs"], max_peaks=int(settings["max_peaks"]))
        end = end_ms.get((r["study_id"], r["branch"], r["condition"]))
        if end is None: #no waveform of this condition has a sample, so nothing sets its end
            m["coastline"] = np.nan
            m["reason"] = m["reason"] or "coastline: no ERNA waveform of this condition has a sample to set its end"
        else:
            try:
                m["coastline"] = erna.coastline_index(r["_signal"], r["_times_ms"], t1=t1, t2=t2,
                                                      noise_ms=COASTLINE_NOISE_MS, end_ms=end)
            except erna.UnmeasurableWaveform as error:
                m["coastline"] = np.nan
                m["reason"] = m["reason"] or f"coastline: {error}"
        out.append({**labels, **m})
    return out


def _z_rows(part: pd.DataFrame, settings: dict) -> tuple:
    #one segment's rows of one lead in z units (their "_signal" replaced, "_why" set where there is no baseline) and
    #its baseline rows: each channel's zero from its own single pulses, one ruler pooled over the lead's channels
    part = part.copy()
    lengths = part["_signal"].map(len).to_numpy()
    long = part[["study_id", "block", "stim", "channel", "condition"]].loc[part.index.repeat(lengths)]
    long = long.reset_index(drop=True)
    #zscore_baselines' keys: its "depth" (the ruler's group) is the segment's lead, its stim_contact the stim
    long["depth"] = long["block"] + "/" + long["stim"] + "/" + part["lead"].iloc[0]
    long["stim_contact"] = long["stim"]
    long["time_ms"] = np.concatenate(part["_times_ms"].to_list())
    long["value"] = np.concatenate(part["_signal"].to_list())
    long["_row"] = np.repeat(np.arange(len(part)), lengths)
    baseline = settings["zscore_baseline_condition"]
    if not (long["condition"] == baseline).any():
        part["_why"] = f"z units: no {baseline} pulse in this recording's run on this stim contact"
        return part, pd.DataFrame(columns=BASELINE_COLUMNS)
    means, sds = erna.zscore_baselines(long, pre=tuple(settings["zscore_pre_ms"]), post_ms=settings["zscore_post_ms"],
                                       baseline_condition=baseline)
    z = erna.apply_zscore(long, (means, sds))
    by_row = z.groupby("_row", sort=True)
    part["_signal"] = [g["value_z"].to_numpy() for _, g in by_row]
    no_zero = by_row["zero"].first().isna().to_numpy()
    ruler = by_row["ruler"].first()
    no_ruler = (ruler.isna() | (ruler <= 0)).to_numpy()
    part["_why"] = np.where(no_zero, f"z units: no {baseline} baseline for this channel",
                            np.where(no_ruler, f"z units: no {baseline} ruler for this run", ""))
    table = means.rename("zero").reset_index().join(sds.rename("ruler"), on=["study_id", "depth"])
    table = table.rename(columns={"stim_contact": "stim"})
    table["block"], table["lead"] = part["block"].iloc[0], part["lead"].iloc[0]
    return part, table[BASELINE_COLUMNS]


def stage2_measures(paths) -> dict:
    """
    The ERNA measures of every stage 2 block file in paths, raw and in z units (the module docstring has the rules)
    Input: paths: block files, from one run of preprocess_dbs (one set of measure settings)
    Returns: {"measures": one row per ERNA waveform and units ("V", then "z"): MEASURE_KEYS, nave, units, then
                  erna.erna_measures' columns and coastline, sorted by MEASURE_KEYS and units,
              "baselines": each channel's zero and its run and lead's ruler (volts): BASELINE_COLUMNS,
              "end_ms": the coastline end used per study_id, branch and condition,
              "skipped": files, runs and branches not measured and why (MEASURE_SKIPPED_COLUMNS)}
    Raises ValueError for a recording given twice (as stage2_index), files run with different measure settings or a
        window erna_measures can't measure, a subject whose files disagree on its targets, or a file that changed
        between the two passes
    """
    skipped, chosen, end_ms, measured, targets = [], None, {}, {}, {}
    #pass 1: which files can be measured, and the coastline end times across every subject's waveforms. Refused files
    #and other profiles are listed; a partial file is measured, and its reason listed (runs or conditions it lacks)
    pass_one = []
    for path, block in _readable(paths, pass_one):
        settings, why = _measure_settings(block, path)
        labels = block["block"]
        if settings is None:
            skipped.append({"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", ""),
                            "stim": "", "branch": "", "reason": why})
            del block
            continue
        if chosen is not None and settings != chosen:
            raise ValueError(f"{path} was run with other measure settings than the files before it: measure one "
                             "run's block files at a time")
        chosen = settings
        #a subject's targets label every row: its files must agree (as merge.merge_blocks)
        key, value = labels.get("study_id", ""), (labels.get("target1", ""), labels.get("target2", ""))
        if targets.setdefault(key, value) != value:
            raise ValueError(f"{key}'s stage 2 files disagree on its targets ({targets[key]} and {value})")
        rows = _erna_rows(block, settings)
        for k, end in _ends(rows).items():
            end_ms[k] = max(end, end_ms.get(k, -np.inf))
        measured[path] = (block["status"], block["provenance"].get("config_hash"), labels.get("block", ""))
        del rows, block
    skipped += [{**s, "stim": "", "branch": ""} for s in pass_one]
    #pass 2: each file's waveforms measured raw, then z-scored by run and measured again
    measures, baselines = [], []
    for path, block in _readable(list(measured), []):
        labels = block["block"]
        if (block["status"], block["provenance"].get("config_hash"), labels.get("block", "")) != measured[path]:
            raise ValueError(f"{path} changed between the two passes: measure files no job is writing")
        rows = _erna_rows(block, chosen, skipped, path)
        del block
        if rows.empty:
            skipped.append({"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", ""),
                            "stim": "", "branch": "", "reason": "no ERNA pair among its measured waveforms"})
            continue
        measures += _measure(rows, chosen, end_ms, "V")
        for _, part in rows.groupby(["branch", "stim", "lead"], sort=True):
            z, base = _z_rows(part, chosen)
            measures += _measure(z, chosen, end_ms, "z")
            baselines.append(base)
    #an empty result keeps its label columns, so its CSV reads back
    table = pd.DataFrame(measures) if measures else pd.DataFrame(columns=MEASURE_KEYS + ["nave", "units"])
    if not table.empty:
        table = table.sort_values(MEASURE_KEYS + ["units"], kind="stable").reset_index(drop=True)
    base = [b for b in baselines if not b.empty]
    return {"measures": table,
            "baselines": (pd.concat(base, ignore_index=True).sort_values(BASELINE_COLUMNS[:5]).reset_index(drop=True)
                          if base else pd.DataFrame(columns=BASELINE_COLUMNS)),
            "end_ms": pd.DataFrame([{"study_id": k[0], "branch": k[1], "condition": k[2], "end_ms": v}
                                    for k, v in sorted(end_ms.items())],
                                   columns=["study_id", "branch", "condition", "end_ms"]),
            "skipped": pd.DataFrame(skipped, columns=MEASURE_SKIPPED_COLUMNS)}


def write_tables(paths, out_dir) -> dict:
    """
    stage2_index and stage2_measures written as CSV in out_dir: stage2_index.csv, stage2_skipped.csv, and
    stage2_erna_mV.csv (raw, amplitude-like columns in mV), stage2_erna_z.csv, stage2_baselines_mV.csv,
    stage2_end_ms.csv, stage2_measure_skipped.csv. Numbers in the measure tables use release.FLOAT_FORMAT
    Returns: stage2_index's dict plus "erna_mV", "erna_z", "baselines_mV", "end_ms", "measure_skipped"
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list(paths) #read by the index and twice by the measures: an iterator would be used up
    #every table is made before any is written, so a refusal leaves the folder as it was
    tables = stage2_index(paths)
    m = stage2_measures(paths)
    t = m["measures"]
    raw = t[t["units"] == "V"].drop(columns="units") if not t.empty else t
    z = t[t["units"] == "z"].drop(columns="units") if not t.empty else t
    raw = raw.copy()
    for column in _volt_columns(raw):
        raw[column] = raw[column] * 1000
    base = m["baselines"].copy()
    for column in ("zero", "ruler"):
        base[column] = base[column] * 1000
    tables.update(erna_mV=raw.reset_index(drop=True), erna_z=z.reset_index(drop=True), baselines_mV=base,
                  end_ms=m["end_ms"], measure_skipped=m["skipped"])
    tables["index"].to_csv(out_dir / "stage2_index.csv", index=False)
    tables["skipped"].to_csv(out_dir / "stage2_skipped.csv", index=False)
    for name in ("erna_mV", "erna_z", "baselines_mV", "end_ms", "measure_skipped"):
        tables[name].to_csv(out_dir / f"stage2_{name}.csv", index=False, float_format=FLOAT_FORMAT)
    return tables
