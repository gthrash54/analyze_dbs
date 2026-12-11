"""
Cortical-stimulation tables (MOTIF and DLPFC): the ERNA measures and waveforms of the block files preprocess_dbs's
"cortical" profile writes, one row per (run, output channel), in raw units only.

These runs stimulate the cortex (an ECoG strip) with theta-burst triplets and read the response on the STN lead. Each
block file holds one average per run: every triplet's third pulse ("group3_3"), time 0 at its artifact peak, from
-2 to +50 ms, not de-artifacted (preprocess_dbs.cortical; every choice there is Garrett's written MOTIF rule, marked
PROVISIONAL). The lead isn't stimulated, so every DBS bipolar pair is measured (21 on a 1-3-3-1 lead, whose layout
isn't confirmed for these leads); erna_pair marks her 7 ERNA pairs (erna.ERNA_PAIRS) among them.

Measures are erna.erna_measures (3 to 20 ms after time 0) and the coastline index over the same window, its noise
window the last 7 ms of the stored waveform (about 42.6 to 49.6 ms with the default crop), as crosstalk.py. The
coastline sums sample-to-sample steps, so a 10 kHz run's and a 50 kHz run's aren't on one scale: fs is in every row.
Time 0 is the probe's artifact peak on the lead; where that peak isn't clear, the audit's first artifact step (the
run's warning W601).

Labels: target is the run's DBS recording target (the case row's recording_target), on ECoG rows too. A channel
left out by post-processing keeps its row with NaN measures and the reason. An output or branch that didn't finish is
listed in "skipped" with its run, so a run with DBS rows but no ECoG rows says why.

No z-scores: there is no single pulse, and the baseline window is a choice still open (PROVISIONAL settings
zscore_* are REQUIRED in the cortical profile).

Units: the block files hold volts; cortical_measures returns volts (units "V"); write_tables writes mV, as the
increment release (release.final_tables) does.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dbs import erna
from analyze_dbs.blocks import read_block
from analyze_dbs.release import _volt_columns

PROFILE = "cortical"
KEYS = ["study_id", "block", "output", "condition", "channel"]
LABELS = ["study_id", "block", "stage", "stim_site", "target", "case_status", "output", "branch", "condition",
          "channel", "erna_pair", "nave", "fs"]
SKIPPED_COLUMNS = ["path", "study_id", "block", "output", "reason"]
COASTLINE_NOISE_MS = 7.0
ERNA_CHANNELS = {f"{lead}_c{a}-{lead}_c{b}" for lead in ("lead1", "lead2") for a, b in erna.ERNA_PAIRS}


def _rows(block: dict, outputs, missing=None) -> list:
    """
    One dict per stored waveform of the branches the profile measures: LABELS, "_signal" (V), "_times_ms",
    "_left_out" (why a channel is all NaN, "" when kept). missing: a list given the outputs or branches that didn't
    finish, as (output, reason)
    """
    labels = block["block"]
    measured = block["provenance"]["settings"].get("measure_branches", ["not_deartifacted"])
    rows = []
    for site, seg in block["segments"].items():
        for output in outputs:
            if output not in seg["outputs"]:
                if missing is not None:
                    missing.append((output, "not in the block file"))
                continue
            for branch, b in seg["outputs"][output].items():
                if branch not in measured:
                    continue
                if b["status"] != "ok":
                    if missing is not None:
                        missing.append((output, f"{branch}: {b['status']}"))
                    continue
                for condition, c in b["conditions"].items():
                    left = c.get("left_out", [""] * len(c["channels"]))
                    for channel, signal, why in zip(c["channels"], c["data"], left):
                        if not np.isfinite(signal).any():
                            why = why or "no finite sample"
                        rows.append({"study_id": labels.get("study_id", ""), "block": labels.get("block", ""),
                                     "stage": labels.get("stage", ""), "stim_site": labels.get("stim_site", site),
                                     "target": str(labels.get("target1", "")).lower(),
                                     "case_status": labels.get("case_status", ""), "output": output,
                                     "branch": branch, "condition": condition, "channel": channel,
                                     "erna_pair": channel in ERNA_CHANNELS, "nave": c["nave"], "fs": c["fs"],
                                     "_signal": np.asarray(signal, float), "_times_ms": c["times"] * 1000,
                                     "_left_out": why if not np.isfinite(signal).any() else ""})
    return rows


def _readable(paths, skipped: list):
    #yields (path, block, where) of each file, refusing a run given twice; other profiles and refused runs are added
    #to skipped. One file is read per step, so memory holds the run being read and what the caller still holds of the
    #one or two before it, never every file's
    seen = {}
    for path in sorted(map(str, paths)):
        block = None #this function's hold on the file before goes before the next file is read
        block = read_block(path)
        labels = block["block"]
        where = {"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", "")}
        if block["status"] == "refused":
            skipped.append({**where, "output": "", "reason": f"refused {block['code']}: {block['reason']}"})
            continue
        if block["provenance"]["profile"] != PROFILE:
            skipped.append({**where, "output": "", "reason": f"profile {block['provenance']['profile']!r}, not {PROFILE}"})
            continue
        key = (where["study_id"], where["block"])
        if key in seen:
            raise ValueError(f"{key} is in {seen[key]} and {path}: give each run once")
        seen[key] = path
        yield path, block, where


def cortical_measures(paths, outputs=("dbs_bipolar",)) -> dict:
    """
    The ERNA measures of every cortical-stimulation block file in paths
    Input: paths: block files (any order); outputs: the waveform outputs measured (DBS bipolar by default; the ECoG
        outputs are "ecog_bipolar" and "ecog_commonavg", the lead's common average "dbs_commonavg")
    Returns: {"measures": one row per (run, output, condition, channel): LABELS, units "V", erna_measures' columns,
                  coastline; sorted by KEYS. A left-out channel's row has NaN measures and says why,
              "skipped": one row per file not measured (another profile, refused) and per output or branch of a run
                  that didn't finish (output names it), with why}
    Raises ValueError for a run (study_id, block) in two cortical files that aren't refused (a refused copy is listed in
        skipped, whichever file name sorts first)
    """
    outputs = tuple(dict.fromkeys(outputs)) #each output once, and a generator read once for every run
    measures, passed_over, unfinished = [], [], []
    for path, block, where in _readable(paths, passed_over):
        missing = []
        rows = _rows(block, outputs, missing)
        unfinished += [{**where, "output": output, "reason": why} for output, why in missing]
        if block["status"] == "partial" and block["reason"]:
            unfinished.append({**where, "output": "", "reason": f"partial: {block['reason']}"})
        max_peaks = int(block["provenance"]["settings"]["max_peaks"])
        for r in rows:
            if r["_left_out"]:
                m = erna.erna_measures(np.full(len(r["_signal"]), np.nan), r["_times_ms"], r["fs"],
                                       max_peaks=max_peaks)
                m.update(coastline=np.nan, reason=f"left out: {r['_left_out']}")
                measures.append({**{k: r[k] for k in LABELS}, "units": "V", **m})
                continue
            m = erna.erna_measures(r["_signal"], r["_times_ms"], r["fs"], max_peaks=max_peaks)
            try:
                m["coastline"] = erna.coastline_index(r["_signal"], r["_times_ms"], noise_ms=COASTLINE_NOISE_MS)
            except erna.UnmeasurableWaveform as error:
                m["coastline"] = np.nan
                m["reason"] = m["reason"] or f"coastline: {error}"
            measures.append({**{k: r[k] for k in LABELS}, "units": "V", **m})
    table = pd.DataFrame(measures, columns=None if measures else LABELS + ["units"])
    if not table.empty:
        table = table.sort_values(KEYS, kind="stable").reset_index(drop=True)
    #the files passed over first, then what didn't finish in the runs read (the order of the skipped table)
    return {"measures": table, "skipped": pd.DataFrame(passed_over + unfinished, columns=SKIPPED_COLUMNS)}


def cortical_waveforms(paths, outputs=("dbs_bipolar",), channels=None) -> pd.DataFrame:
    """
    The averaged waveforms of cortical-stimulation block files as one long table, for plots: one row per sample
    Input: paths: block files (other profiles and refused runs are passed over); outputs: as cortical_measures;
        channels: None for every channel, or a list of channel names
    Returns: LABELS, time_ms (0 = the probe's artifact peak), value_mV. A channel left out (all NaN) has no rows
    One block file is read at a time
    Raises ValueError for a run given twice, as cortical_measures
    """
    parts = []
    outputs = tuple(dict.fromkeys(outputs))
    for _, block, _ in _readable(paths, []):
        for r in _rows(block, outputs):
            if r["_left_out"] or (channels is not None and r["channel"] not in channels):
                continue
            n = len(r["_signal"])
            parts.append(pd.DataFrame({**{k: [r[k]] * n for k in LABELS}, "time_ms": r["_times_ms"],
                                       "value_mV": r["_signal"] * 1000}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LABELS + ["time_ms", "value_mV"])


def write_tables(paths, out_dir, outputs=("dbs_bipolar",)) -> dict:
    """
    cortical_measures written as CSV in out_dir: cortical_erna_mV.csv (volt columns x 1000, as release.final_tables)
    and cortical_skipped.csv. Returns cortical_measures' dict (volts)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = cortical_measures(paths, outputs)
    raw = tables["measures"].drop(columns="units").copy()
    for column in _volt_columns(raw):
        raw[column] = raw[column] * 1000
    raw.to_csv(out_dir / "cortical_erna_mV.csv", index=False)
    tables["skipped"].to_csv(out_dir / "cortical_skipped.csv", index=False)
    return tables
