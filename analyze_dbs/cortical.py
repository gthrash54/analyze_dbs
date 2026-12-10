"""
Cortical-stimulation tables (MOTIF and DLPFC): the ERNA measures and waveforms of the block files preprocess_dbs's
"cortical" profile writes, one row per (run, output channel), in raw units only.

These runs stimulate the cortex (an ECoG strip) with theta-burst triplets and read the response on the STN lead. Each
block file holds one average per run: every triplet's third pulse ("group3_3"), time 0 at its artifact peak, from
-2 to +50 ms, not de-artifacted (preprocess_dbs.cortical; every choice there is Garrett's written MOTIF rule, marked
PROVISIONAL). The lead isn't stimulated, so every DBS bipolar pair is measured (21 on a 1-3-3-1 lead, whose layout
isn't confirmed for these leads); erna_pair marks her 7 ERNA pairs (erna.ERNA_PAIRS) among them.

Measures are erna.erna_measures (3 to 20 ms after time 0) and the coastline index over the same window, its noise
window the last 7 ms of the waveform (42 to 50 ms after the probe), as crosstalk.py.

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
          "channel", "erna_pair", "nave"]
SKIPPED_COLUMNS = ["path", "study_id", "block", "reason"]
COASTLINE_NOISE_MS = 7.0
ERNA_CHANNELS = {f"{lead}_c{a}-{lead}_c{b}" for lead in ("lead1", "lead2") for a, b in erna.ERNA_PAIRS}


def _rows(block: dict, outputs) -> list:
    #one dict per finished waveform: LABELS, "fs", "_signal" (V), "_times_ms"; an all-NaN channel (left out) isn't one
    labels = block["block"]
    rows = []
    for site, seg in block["segments"].items():
        for output in outputs:
            for branch, b in seg["outputs"].get(output, {}).items():
                if b["status"] != "ok":
                    continue
                for condition, c in b["conditions"].items():
                    for channel, signal in zip(c["channels"], c["data"]):
                        if not np.isfinite(signal).any():
                            continue
                        rows.append({"study_id": labels.get("study_id", ""), "block": labels.get("block", ""),
                                     "stage": labels.get("stage", ""), "stim_site": labels.get("stim_site", site),
                                     "target": str(labels.get("target1", "")).lower(),
                                     "case_status": labels.get("case_status", ""), "output": output,
                                     "branch": branch, "condition": condition, "channel": channel,
                                     "erna_pair": channel in ERNA_CHANNELS, "nave": c["nave"], "fs": c["fs"],
                                     "_signal": np.asarray(signal, float), "_times_ms": c["times"] * 1000})
    return rows


def _readable(paths):
    #(path, block, where) of each file, refusing a run given twice; other profiles and refused runs come back skipped
    seen, out, skipped = {}, [], []
    for path in sorted(map(str, paths)):
        block = read_block(path)
        labels = block["block"]
        where = {"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", "")}
        if block["provenance"]["profile"] != PROFILE:
            skipped.append({**where, "reason": f"profile {block['provenance']['profile']!r}, not {PROFILE}"})
            continue
        if block["status"] == "refused":
            skipped.append({**where, "reason": f"refused {block['code']}: {block['reason']}"})
            continue
        key = (where["study_id"], where["block"])
        if key in seen:
            raise ValueError(f"{key} is in {seen[key]} and {path}: give each run once")
        seen[key] = path
        out.append((path, block, where))
    return out, skipped


def cortical_measures(paths, outputs=("dbs_bipolar",)) -> dict:
    """
    The ERNA measures of every cortical-stimulation block file in paths
    Input: paths: block files (any order); outputs: the waveform outputs measured (DBS bipolar by default; the ECoG
        outputs are "ecog_bipolar" and "ecog_commonavg", the lead's common average "dbs_commonavg")
    Returns: {"measures": one row per (run, output, condition, channel): LABELS, units "V", erna_measures' columns,
                  coastline; sorted by KEYS,
              "skipped": one row per file not measured (another profile, refused, or no finished waveform), with why}
    Raises ValueError for a run (study_id, block) given twice
    """
    measures = []
    readable, skipped = _readable(paths)
    for path, block, where in readable:
        rows = _rows(block, outputs)
        if not rows:
            skipped.append({**where, "reason": f"no finished waveform in {', '.join(outputs)}"})
            continue
        max_peaks = int(block["provenance"]["settings"]["max_peaks"])
        for r in rows:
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
    return {"measures": table, "skipped": pd.DataFrame(skipped, columns=SKIPPED_COLUMNS)}


def cortical_waveforms(paths, outputs=("dbs_bipolar",), channels=None) -> pd.DataFrame:
    """
    The averaged waveforms of cortical-stimulation block files as one long table, for plots: one row per sample
    Input: paths: block files (other profiles and refused runs are passed over); outputs: as cortical_measures;
        channels: None for every channel, or a list of channel names
    Returns: LABELS, time_ms (0 = the probe's artifact peak), value_mV. A channel left out (all NaN) has no rows
    Raises ValueError for a run given twice
    """
    parts = []
    for _, block, _ in _readable(paths)[0]:
        for r in _rows(block, outputs):
            if channels is not None and r["channel"] not in channels:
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
