"""
Crosstalk tables: the ERNA measures and waveforms of UH stage 1 crosstalk block files (preprocess_dbs profile
"crosstalk"), one row per (block, condition, burst pulse, ERNA pair).

The increment merge (merge.py) doesn't fit these blocks: its "stimulating" comes from one stimulated lead per block and
its z-score baseline from the "single" condition. In a crosstalk block both leads are stimulated, voice A on lead 1 and
B on lead 2, and which one fires depends on the condition, so each row says which voices fire (voices) and whether its
own lead's voice fires anywhere in the condition (lead_fires: both leads in bursthf_3, though each of its waveforms is
cut at the artifact of one voice's pulse).

Conditions are the lab's names (preprocess_dbs.crosstalk): single_1/2/5, ppN_1..5, and burst pulses as
burst<hf|lf>_<v>_<k>, split here into condition (bursthf_3) and pulse (k; blank for singles and pairs). The suffix v
says which voices fire: 1 A, 2 B, 3 A then B, 4 B then A, 5 both together.

Measures are erna.erna_measures (3 to 20 ms after time 0, the artifact peak of the first pulse) and the coastline
index over the same window, its noise window the last 7 ms of each waveform (her end-time rule across a subject's
signals is an increment-table rule, not used here).

What time 0 is, and what a waveform holds (read before comparing conditions):
- a single: its own pulse's artifact peak
- a pair (ppN_v): the first pulse's. The second pulse stays in the waveform (no single subtracted), PAIR_GAPS_MS
  after the first, and its artifact is in the 3-20 ms measure window for most pairs. pp16 to pp23 (3.85 to 15.38 ms)
  put the artifact's peak inside it. pp14 (2.88 ms) peaks just before the window, and most of that artifact is
  inside. pp1 to pp10 (0.25 to 1.92 ms) peak before 3 ms and can leave a tail inside. By the gaps alone, the window
  that follows the second pulse (from 3 ms after it) starts 3.25 to 18.38 ms in, inside the measure window for every
  pair. That is arithmetic on the gaps, not a measured onset of a response
- a burst pulse (burst<hf|lf>_v, pulse k): pulse k's own; in an interleaved burst (_3, _4) that pulse is one voice's
  (burstlf_3 pulse 2 is B's), though voices and lead_fires describe the whole burst
Burst pulses whose epoch ends before 20 ms keep their row with no measures and the reason (HF _1/_2/_5 pulses 1-9, LF
_3/_4 pulses 1-19). HF _3/_4 pulses 1-19 have no row at all: preprocess_dbs doesn't average them (their 3.85 ms
epochs end before stage 1's 2-4 ms average baseline), so those conditions hold pulse 20 only.

z-scores (PROVISIONAL, Garrett's choice still open: notes_for_walker.md): only when a baseline is named. Each lead of
each block is one baseline group, as one recording lead of one increment is in merge.py: each ERNA pair's zero is its
own mean in the baseline single's no-response windows (pre -2 to -1 ms, the last 5 ms: her windows), and the group's
ruler is the pooled SD of those windows (erna.zscore_baselines, Q4 option B). baseline names the single:
    "single_1", "single_2" or "single_5": that single for both leads
    "own_voice": single_1 for lead 1, single_2 for lead 2 (the single of the voice on that lead)
Every condition of a pair then uses that zero and ruler, so z values compare across conditions.

Units: the block files hold volts. crosstalk_measures returns volts (units "V") and z rows (units "z"); write_tables
writes mV and z tables, as the increment release (release.final_tables) does.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dbs import erna
from analyze_dbs.blocks import read_block
from analyze_dbs.merge import _without_nan_tail
from analyze_dbs.release import _volt_columns

#which leads' voices fire, by the condition's suffix (voice A = lead 1, B = lead 2)
LEADS_FIRING = {1: ("lead1",), 2: ("lead2",), 3: ("lead1", "lead2"), 4: ("lead1", "lead2"), 5: ("lead1", "lead2")}
#which voices fire, in their order, by the suffix
VOICES = {1: "A", 2: "B", 3: "A-B", 4: "B-A", 5: "AB"}
#the single each lead's baseline comes from, per baseline choice
BASELINES = {"single_1": {"lead1": "single_1", "lead2": "single_1"},
             "single_2": {"lead1": "single_2", "lead2": "single_2"},
             "single_5": {"lead1": "single_5", "lead2": "single_5"},
             "own_voice": {"lead1": "single_1", "lead2": "single_2"}}
ZSCORE_PRE_MS = (-2, -1) #her pre window (M:346-370), both ends left out
ZSCORE_POST_MS = 5 #her post window: the last 5 ms
KEYS = ["study_id", "block", "condition", "pulse", "channel"]
LABELS = ["study_id", "block", "condition", "pulse", "channel", "lead", "target", "voices", "lead_fires", "nave"]
SKIPPED_COLUMNS = ["path", "study_id", "block", "reason"]
BASELINE_COLUMNS = ["study_id", "block", "lead", "channel", "single", "zero", "ruler"]
COASTLINE_NOISE_MS = 7.0
CLOCK_COLUMNS = ["study_id", "block", "condition", "pulse", "channel", "lead", "clock_sample", "fs"]
#ppN: the programmed gap between a pair's two pulses, in ms (preprocess_dbs.crosstalk.PAIR_GAPS_MS: a test holds the
#two equal). The pulse times logged in the 8 standard blocks put the gaps within 0.03 ms of these (preprocess_dbs).
#That is the stimulation log, not where the second artifact peaks in an averaged waveform
PAIR_GAPS_MS = {1: 0.25, 5: 0.96, 10: 1.92, 14: 2.88, 16: 3.85, 17: 4.81, 18: 5.77, 19: 6.73, 20: 7.69, 23: 15.38}
#pulses per voice in a burst (preprocess_dbs.crosstalk.BURST_PULSES): a burst's pulses are numbered 1 to 10, or 1 to
#20 where the leads take turns (_3, _4)
BURST_PULSES = 10
#the programmed time between one voice's pulses in a burst, in ms (130 Hz and 43 Hz), and in a burst that takes turns
#(_3, _4) how long after a pulse the other voice fires (preprocess_dbs.crosstalk.BURST_PERIODS_MS, BURST_DELAYS_MS)
BURST_PERIODS_MS = {"hf": 7.69, "lf": 23.07}
BURST_DELAYS_MS = {"hf": 3.85, "lf": 11.54}


def split_condition(name: str) -> tuple:
    """(condition, pulse) of a crosstalk waveform's name: bursthf_3_7 -> ("bursthf_3", 7); pp17_3 -> ("pp17_3", None)"""
    parts = name.split("_")
    if parts[0].startswith("burst") and len(parts) == 3:
        return f"{parts[0]}_{parts[1]}", int(parts[2])
    return name, None


def pair_gap_ms(condition: str):
    """
    The programmed gap in ms between the two pulses of a pair condition: pp17_3 -> 4.81. None for a single or a burst
    Raises ValueError for a pair whose gap isn't in PAIR_GAPS_MS (another protocol)
    """
    kind = condition.split("_")[0]
    if not kind.startswith("pp"):
        return None
    if not kind[2:].isdigit() or str(int(kind[2:])) != kind[2:] or int(kind[2:]) not in PAIR_GAPS_MS: #pp01 isn't pp1
        raise ValueError(f"{condition!r} isn't a pair of this protocol (pp{', pp'.join(map(str, PAIR_GAPS_MS))})")
    return PAIR_GAPS_MS[int(kind[2:])]


def _rows(block: dict, output: str, every_channel: bool = False) -> list:
    """
    One dict per waveform of a finished crosstalk block: LABELS, "fs", "_signal" (volts), "_times_ms". Only her ERNA
    pairs (erna.ERNA_PAIRS) on both leads unless every_channel. A channel that is all NaN (left out by
    post-processing) is not a row. A lead that ends earlier than the other (each lead is trimmed on its own) loses its
    NaN tail, so it is measured over its own samples, as stage 1 (merge)
    """
    labels = block["block"]
    targets = {"lead1": str(labels.get("target1", "")).lower(), "lead2": str(labels.get("target2", "")).lower()}
    wanted = {f"{lead}_c{a}-{lead}_c{b}" for lead in ("lead1", "lead2") for a, b in erna.ERNA_PAIRS}
    rows = []
    for seg in block["segments"].values():
        b = seg["outputs"].get(output, {}).get("not_deartifacted")
        if b is None or b["status"] != "ok":
            continue
        for name, c in b["conditions"].items():
            condition, pulse = split_condition(name)
            variant = int(condition.split("_")[1])
            #the sample each channel was lined up on. Without one peak per channel nothing says whose is whose, so
            #no channel has a clock, and every waveform is still a row
            peaks = c.get("peaks")
            if peaks is None or len(peaks) != len(c["channels"]):
                peaks = np.full(len(c["channels"]), np.nan)
            for channel, signal, peak in zip(c["channels"], c["data"], peaks):
                if (not every_channel and channel not in wanted) or not np.isfinite(signal).any():
                    continue
                lead = channel.split("_")[0]
                signal, times_ms = _without_nan_tail(np.asarray(signal, float), c["times"] * 1000)
                rows.append({"study_id": labels.get("study_id", ""), "block": labels.get("block", ""),
                             "condition": condition, "pulse": pulse, "channel": channel, "lead": lead,
                             "target": targets.get(lead, ""), "voices": VOICES[variant],
                             "lead_fires": lead in LEADS_FIRING[variant], "nave": c["nave"], "fs": c["fs"],
                             "_signal": signal, "_times_ms": times_ms, "_peak": float(peak)})
    return rows


def _measure(row: dict, signal, units: str, max_peaks: int, why: str = "") -> dict:
    #erna_measures and the coastline index of one waveform; why set: not measured (NaN measures, that reason)
    if why:
        m = erna.erna_measures(np.full(len(signal), np.nan), row["_times_ms"], row["fs"], max_peaks=max_peaks)
        m.update(coastline=np.nan, reason=why)
    else:
        m = erna.erna_measures(signal, row["_times_ms"], row["fs"], max_peaks=max_peaks)
        try:
            m["coastline"] = erna.coastline_index(signal, row["_times_ms"], noise_ms=COASTLINE_NOISE_MS)
        except erna.UnmeasurableWaveform as error:
            m["coastline"] = np.nan
            m["reason"] = m["reason"] or f"coastline: {error}"
    return {**{k: row[k] for k in LABELS}, "units": units, **m}


def _baselines(rows: list, baseline: str, pre, post_ms) -> tuple:
    """
    The z-score zero of each ERNA pair and the ruler of each lead of one block (erna.zscore_baselines), from the
    single BASELINES[baseline] names for that lead. Returns ({channel: zero}, {lead: ruler}, {lead: why missing})
    """
    zeros, rulers, missing = {}, {}, {}
    for lead, single in BASELINES[baseline].items():
        mine = [r for r in rows if r["lead"] == lead and r["condition"] == single]
        if not mine:
            missing[lead] = f"z units: no {single} waveform on {lead} for the baseline"
            continue
        n = [len(r["_signal"]) for r in mine]
        long = pd.DataFrame({"study_id": np.repeat([r["study_id"] for r in mine], n), "depth": lead,
                             "stim_contact": "crosstalk", "channel": np.repeat([r["channel"] for r in mine], n),
                             "condition": single, "time_ms": np.concatenate([r["_times_ms"] for r in mine]),
                             "value": np.concatenate([r["_signal"] for r in mine])})
        means, sds = erna.zscore_baselines(long, pre=tuple(pre), post_ms=post_ms, baseline_condition=single)
        zeros.update({key[3]: float(value) for key, value in means.items()})
        rulers[lead] = float(sds.iloc[0]) if len(sds) else np.nan
    return zeros, rulers, missing


def _readable(paths, skipped: list):
    #yields (path, block, where) of each crosstalk file, refusing a block given twice; other profiles and refused
    #blocks are added to skipped. Only files that will be read enter the check, as cortical and stage2
    #(merge.merge_blocks skips refused files the same way): a refused copy reads nothing, so it can't double a block,
    #and the answer doesn't depend on which file name sorts first
    #One file is read per step, so memory holds the block being read and what the caller still holds of the one or
    #two before it, never every file's. A second fault (an unreadable file, a duplicate) later in the list is met
    #only when its turn comes
    seen = {}
    for path in sorted(map(str, paths)):
        block = None #this function's hold on the file before goes before the next file is read
        block = read_block(path)
        labels = block["block"]
        where = {"path": path, "study_id": labels.get("study_id", ""), "block": labels.get("block", "")}
        if block["status"] == "refused":
            skipped.append({**where, "reason": f"refused {block['code']}: {block['reason']}"})
            continue
        if block["provenance"]["profile"] != "crosstalk":
            skipped.append({**where, "reason": f"profile {block['provenance']['profile']!r}, not crosstalk"})
            continue
        key = (where["study_id"], where["block"])
        if key in seen:
            raise ValueError(f"{key} is in {seen[key]} and {path}: give each block once")
        seen[key] = path
        yield path, block, where


def crosstalk_measures(paths, output: str = "dbs_bipolar", baseline=None, pre=ZSCORE_PRE_MS,
                       post_ms=ZSCORE_POST_MS) -> dict:
    """
    The ERNA measures of every crosstalk block file in paths
    Input: paths: block files (any order); output: the waveform output measured (DBS bipolar, where her ERNA pairs
        are); baseline: None (no z rows) or a key of BASELINES (the module docstring); pre, post_ms: the z-score
        windows (her values)
    Returns: {"measures": one row per (block, condition, pulse, ERNA pair, units): LABELS, units ("V", and "z" when
                  a baseline is named), erna_measures' columns, coastline; sorted by KEYS and units,
              "baselines": with a baseline, one row per ERNA pair (BASELINE_COLUMNS, zero and ruler in volts); else
                  empty,
              "skipped": one row per file not measured (another profile, refused, or no finished waveform), with why}
    Only her ERNA pairs (erna.ERNA_PAIRS) that survive are measured: with contacts 2-4 of both leads left out, 6_5,
    7_6, 5_7 and 8_567 on each lead. A z row whose pair or lead has no baseline has NaN measures and says why
    Raises ValueError for an unknown baseline, or a block (study_id, block) in two crosstalk files that aren't
        refused (a refused copy is listed in skipped, whichever file name sorts first)
    """
    if baseline is not None and baseline not in BASELINES:
        raise ValueError(f"baseline must be None or one of {sorted(BASELINES)}, not {baseline!r}")
    measures, baselines, skipped = [], [], []
    for path, block, where in _readable(paths, skipped): #one block once: given twice, its rows would double
        rows = _rows(block, output)
        if not rows:
            skipped.append({**where, "reason": f"no finished not-de-artifacted {output} waveform of an ERNA pair"})
            continue
        max_peaks = int(block["provenance"]["settings"]["max_peaks"])
        measures += [_measure(r, r["_signal"], "V", max_peaks) for r in rows]
        if baseline is None:
            continue
        zeros, rulers, missing = _baselines(rows, baseline, pre, post_ms)
        baselines += [{"study_id": where["study_id"], "block": where["block"], "lead": channel.split("_")[0],
                       "channel": channel, "single": BASELINES[baseline][channel.split("_")[0]], "zero": zero,
                       "ruler": rulers[channel.split("_")[0]]} for channel, zero in sorted(zeros.items())]
        for r in rows:
            zero, ruler = zeros.get(r["channel"], np.nan), rulers.get(r["lead"], np.nan)
            why = missing.get(r["lead"], "")
            if not why and not np.isfinite(zero):
                why = "z units: no baseline for this channel"
            elif not why and not (np.isfinite(ruler) and ruler > 0):
                why = "z units: no ruler for this lead"
            z = (r["_signal"] - zero) / ruler if not why else r["_signal"]
            measures.append(_measure(r, z, "z", max_peaks, why))
    table = pd.DataFrame(measures, columns=None if measures else LABELS + ["units"])
    if not table.empty:
        table = table.sort_values(KEYS + ["units"], na_position="first", kind="stable").reset_index(drop=True)
    skipped = sorted(skipped, key=lambda row: row["path"]) #one row per file, in file order as before
    return {"measures": table, "baselines": pd.DataFrame(baselines, columns=BASELINE_COLUMNS),
            "skipped": pd.DataFrame(skipped, columns=SKIPPED_COLUMNS)}


def crosstalk_waveforms(paths, output: str = "dbs_bipolar", conditions=None, channels=None) -> pd.DataFrame:
    """
    The averaged waveforms of crosstalk block files as one long table, for plots: one row per sample
    Input: paths: block files (other profiles and refused blocks are passed over); output: as crosstalk_measures;
        conditions: condition names to keep (e.g. ["single_1", "pp17_3"]; a burst's name keeps all its pulses), None
        for all; channels: None for her ERNA pairs, "all" for every channel of the output, or a list of channel names
    Returns: LABELS, time_ms (0 as in the module docstring), value_mV. A channel left out (all NaN) has no rows
    One block file is read at a time. All the waveforms of one block together are millions of rows: pick what is
    needed
    Raises ValueError for a block given twice, as crosstalk_measures
    """
    parts = []
    for _, block, _ in _readable(paths, []):
        for r in _rows(block, output, every_channel=channels is not None):
            if conditions is not None and r["condition"] not in conditions:
                continue
            if channels not in (None, "all") and r["channel"] not in channels:
                continue
            n = len(r["_signal"])
            parts.append(pd.DataFrame({**{k: [r[k]] * n for k in LABELS}, "time_ms": r["_times_ms"],
                                       "value_mV": r["_signal"] * 1000}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LABELS + ["time_ms", "value_mV"])


def crosstalk_clocks(paths, output: str = "dbs_bipolar", conditions=None, channels=None) -> pd.DataFrame:
    """
    The sample each crosstalk waveform was lined up on, one row per waveform: what is needed to lay two waveforms of
    one channel over each other when they start with different voices
    Input: as crosstalk_waveforms
    Returns: study_id, block, condition, pulse, channel, lead, clock_sample, fs. clock_sample is where the
        waveform's time 0 was put: the block file's peaks value for that waveform and channel, rounded to a whole
        sample as the trim was. It counts from the start of the window preprocess_dbs looks for the artifact in (one
        sample before the stimulation event), not from the start of the epoch, so only the difference between two
        clock_samples of one channel means anything. NaN when the block holds no peak for the channel
    Each channel has its own clock. preprocess_dbs puts a waveform's time 0 on that channel's artifact peak in the
    single of the voice that fires first (its trim_reference, and for an even pulse of a burst that takes turns the
    other voice's single). So in one channel, waveforms that start with the same voice share a clock, and ones that
    start with different voices can sit a few samples apart: on the 8 standard blocks up to 5 samples (0.2 ms) on
    her ERNA pairs and 6 on another bipolar channel.
    A waveform X drawn over a waveform Y of the same channel belongs at
        its own time + (clock_sample of X - clock_sample of Y) / fs * 1000 ms
    and a second pulse fired gap ms after Y's first lands on Y's clock at gap plus that shift, with X the second
    voice's single
    Raises ValueError for a block given twice, as crosstalk_measures
    """
    rows = []
    for _, block, _ in _readable(paths, []):
        for r in _rows(block, output, every_channel=channels is not None):
            if conditions is not None and r["condition"] not in conditions:
                continue
            if channels not in (None, "all") and r["channel"] not in channels:
                continue
            rows.append({**{k: r[k] for k in CLOCK_COLUMNS[:6]}, "clock_sample": float(np.round(r["_peak"])),
                         "fs": r["fs"]})
    return pd.DataFrame(rows, columns=CLOCK_COLUMNS)


def write_tables(paths, out_dir, output: str = "dbs_bipolar", baseline=None) -> dict:
    """
    crosstalk_measures written as CSV in out_dir: crosstalk_erna_mV.csv (volt columns x 1000, as
    release.final_tables), crosstalk_skipped.csv, and with a baseline crosstalk_erna_z_<baseline>.csv and
    crosstalk_baselines_<baseline>_mV.csv. Returns crosstalk_measures' dict (volts)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = crosstalk_measures(paths, output, baseline)
    m = tables["measures"]
    raw = m[m["units"] == "V"].drop(columns="units").copy()
    for column in _volt_columns(raw):
        raw[column] = raw[column] * 1000
    raw.to_csv(out_dir / "crosstalk_erna_mV.csv", index=False)
    tables["skipped"].to_csv(out_dir / "crosstalk_skipped.csv", index=False)
    if baseline is not None:
        m[m["units"] == "z"].drop(columns="units").to_csv(out_dir / f"crosstalk_erna_z_{baseline}.csv", index=False)
        b = tables["baselines"].copy()
        b[["zero", "ruler"]] = b[["zero", "ruler"]] * 1000
        b.to_csv(out_dir / f"crosstalk_baselines_{baseline}_mV.csv", index=False)
    return tables
