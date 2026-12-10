"""
Crosstalk measure table: the ERNA measures of UH stage 1 crosstalk block files (preprocess_dbs profile "crosstalk"),
one row per (block, condition, ERNA pair), in the block files' units (volts).

The increment merge (merge.py) doesn't fit these blocks: its "stimulating" comes from one stimulated lead per block and
its z-score baseline from the "single" condition. In a crosstalk block both leads are stimulated, voice A on lead 1 and
B on lead 2, and which one fires depends on the condition, so each row says whether its own lead's voice fires
(lead_fires: anywhere in the condition, so both leads in bursthf_3 though each of its waveforms is cut at the
artifact of one voice's pulse). No z-scores: which single pulse (single_1, single_2 or single_5) would give the baseline isn't chosen
(PROVISIONAL, notes_for_walker.md).

Conditions are the lab's names (preprocess_dbs.crosstalk): single_1/2/5, ppN_1..5, and burst pulses as
burst<hf|lf>_<v>_<k>, split here into condition (bursthf_3) and pulse (k; blank for singles and pairs). The suffix v
says which voices fire: 1 A, 2 B, 3 A then B, 4 B then A, 5 both together.

Measures are erna.erna_measures (3 to 20 ms after time 0, the artifact peak of the first pulse) and the coastline
index over the same window, its noise window the last 7 ms of each waveform (her end-time rule across a subject's
signals is an increment-table rule, not used here).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dbs import erna
from analyze_dbs.blocks import read_block

#which leads' voices fire, by the condition's suffix (voice A = lead 1, B = lead 2)
LEADS_FIRING = {1: ("lead1",), 2: ("lead2",), 3: ("lead1", "lead2"), 4: ("lead1", "lead2"), 5: ("lead1", "lead2")}
#which voices fire, in their order, by the suffix
VOICES = {1: "A", 2: "B", 3: "A-B", 4: "B-A", 5: "AB"}
KEYS = ["study_id", "block", "condition", "pulse", "channel"]
SKIPPED_COLUMNS = ["path", "study_id", "block", "reason"]
COASTLINE_NOISE_MS = 7.0


def split_condition(name: str) -> tuple:
    """(condition, pulse) of a crosstalk waveform's name: bursthf_3_7 -> ("bursthf_3", 7); pp17_3 -> ("pp17_3", None)"""
    parts = name.split("_")
    if parts[0].startswith("burst") and len(parts) == 3:
        return f"{parts[0]}_{parts[1]}", int(parts[2])
    return name, None


def crosstalk_measures(paths, output: str = "dbs_bipolar") -> dict:
    """
    The ERNA measures of every crosstalk block file in paths
    Input: paths: block files (any order); output: the waveform output measured (DBS bipolar, where her ERNA pairs
        are)
    Returns: {"measures": one row per (block, condition, pulse, ERNA pair): study_id, block, condition, pulse,
                  channel, lead, target, voices, lead_fires, nave, units ("V"), erna_measures' columns, coastline;
                  sorted by KEYS,
              "skipped": one row per file not measured (another profile, refused, or no finished waveform), with why}
    Only her ERNA pairs (erna.ERNA_PAIRS) that survive are measured: with contacts 2-4 of both leads left out, 6_5,
    7_6, 5_7 and 8_567 on each lead
    """
    rows, skipped = [], []
    for path in sorted(map(str, paths)):
        block = read_block(path)
        labels = block["block"]
        where = {"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", "")}
        if block["provenance"]["profile"] != "crosstalk":
            skipped.append({**where, "reason": f"profile {block['provenance']['profile']!r}, not crosstalk"})
            continue
        if block["status"] == "refused":
            skipped.append({**where, "reason": f"refused {block['code']}: {block['reason']}"})
            continue
        targets = {"lead1": str(labels.get("target1", "")).lower(), "lead2": str(labels.get("target2", "")).lower()}
        wanted = {f"{lead}_c{a}-{lead}_c{b}" for lead in ("lead1", "lead2") for a, b in erna.ERNA_PAIRS}
        max_peaks = int(block["provenance"]["settings"]["max_peaks"])
        found = False
        for seg in block["segments"].values():
            b = seg["outputs"].get(output, {}).get("not_deartifacted")
            if b is None or b["status"] != "ok":
                continue
            for name, c in b["conditions"].items():
                condition, pulse = split_condition(name)
                variant = int(condition.split("_")[1])
                times_ms = c["times"] * 1000
                for channel, signal in zip(c["channels"], c["data"]):
                    if channel not in wanted or not np.isfinite(signal).any(): #a left-out pair is a NaN row
                        continue
                    found = True
                    lead = channel.split("_")[0]
                    m = erna.erna_measures(signal, times_ms, c["fs"], max_peaks=max_peaks)
                    try:
                        m["coastline"] = erna.coastline_index(signal, times_ms, noise_ms=COASTLINE_NOISE_MS)
                    except erna.UnmeasurableWaveform as error:
                        m["coastline"] = np.nan
                        m["reason"] = m["reason"] or f"coastline: {error}"
                    rows.append({**{k: where[k] for k in ("study_id", "block")}, "condition": condition,
                                 "pulse": pulse, "channel": channel, "lead": lead, "target": targets[lead],
                                 "voices": VOICES[variant], "lead_fires": lead in LEADS_FIRING[variant],
                                 "nave": c["nave"], "units": "V", **m})
        if not found:
            skipped.append({**where, "reason": f"no finished not-de-artifacted {output} waveform of an ERNA pair"})
    measures = pd.DataFrame(rows)
    if not measures.empty:
        measures = measures.sort_values(KEYS, na_position="first", kind="stable").reset_index(drop=True)
    return {"measures": measures, "skipped": pd.DataFrame(skipped, columns=SKIPPED_COLUMNS)}


def write_tables(paths, out_dir, output: str = "dbs_bipolar") -> dict:
    """
    crosstalk_measures written as CSV: <out_dir>/crosstalk_measures.csv and crosstalk_skipped.csv (volts, as the block
    files). Returns crosstalk_measures' dict
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = crosstalk_measures(paths, output)
    tables["measures"].to_csv(out_dir / "crosstalk_measures.csv", index=False)
    tables["skipped"].to_csv(out_dir / "crosstalk_skipped.csv", index=False)
    return tables
