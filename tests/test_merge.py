import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analyze_dbs import erna
from analyze_dbs.merge import (
    KEYS,
    WAVEFORM_COLUMNS,
    block_summary,
    increment_waveforms,
    merge_blocks,
)

block_file = pytest.importorskip("preprocess_dbs.block_file") #the block files are written by preprocess_dbs

FS = 48828.125
T0 = 98 #the sample at time 0 (2 ms in)
SETTINGS = {"measure_branches": ["deartifacted", "not_deartifacted"], "max_peaks": 8, "measure_window_ms": [3.0, 20.0],
            "zscore_pre_ms": [-2, -1], "zscore_post_ms": 5, "zscore_baseline_condition": "single"}
ERNA_A, ERNA_B, OTHER = "lead1_c3-lead1_c2", "lead1_c4-lead1_c3", "lead1_c2-lead1_c1"


def _signal(n, level, noise, amplitude, seed):
    #a level, white noise everywhere, and a damped 1 kHz ERNA from 3 ms
    rng = np.random.default_rng(seed)
    t = (np.arange(n) - T0) / FS * 1000
    erna_wave = amplitude * np.exp(-(t - 3) / 6) * np.sin(2 * np.pi * (t - 3) / 1.0) * (t >= 3)
    return level + noise * rng.standard_normal(n) + erna_wave


LEAD2 = "lead2_c3-lead2_c2"


def _evoked(n, levels, seed, amplitude=50e-6, lead2_noise=None):
    names = [ERNA_A, ERNA_B, OTHER]
    data = [_signal(n, level, 2e-6, amplitude, seed + i) for i, level in enumerate(levels)]
    if lead2_noise is not None: #a second lead's ERNA pair, with its own noise level
        names.append(LEAD2)
        data.append(_signal(n, 0.0, lead2_noise, amplitude, seed + 7))
    return SimpleNamespace(ch_names=names, data=np.vstack(data), tmin=-T0 / FS, info={"sfreq": FS}, nave=20)


def _result(block, increment, single_n=2500, seed=0, settings=SETTINGS, status="done", branch_status="ok",
            lead2_noise=None, other_n=None):
    conditions = {"single": _evoked(single_n, (10e-6, -5e-6, 0.0), seed, lead2_noise=lead2_noise),
                  "pp1.8": _evoked(2300, (10e-6, -5e-6, 0.0), seed + 10, amplitude=30e-6, lead2_noise=lead2_noise)}
    other = {"single": _evoked(other_n or single_n, (10e-6, -5e-6, 0.0), seed + 20, lead2_noise=lead2_noise)}
    cleaned = {"deartifacted": conditions, "not_deartifacted": other,
               "status": {"deartifacted": "ok", "not_deartifacted": branch_status}}
    depth = block.split("_")[1]
    return {"status": status, "code": None if status == "done" else "E107", "reason": "",
            "block": {"study_id": "uh9001", "block": block, "stage": "stage1", "depth": depth, "increment": increment,
                      "stim_lead": f"lead{increment}", "lead_model": "boston_cartesia_8", "target1": "STN",
                      "target2": "GPi"},
            "segments": {"stim2": {"counts": {}, "saturated": {}, "cleaned": {"dbs_bipolar": cleaned}}},
            "run": {"profile": "stage1", "crop_ms": None, "input_file": f"{block}.h5", "input_clean_version": 7,
                    "settings": json.dumps(settings)}}


def _write(tmp_path, *results):
    return [block_file.write_block(r, tmp_path / f"{r['block']['block']}.h5") for r in results]


@pytest.fixture
def paths(tmp_path):
    return _write(tmp_path, _result("increment1_depth1", 1, seed=0), _result("increment1_depth2", 1, single_n=2700,
                                                                                 seed=100))


def test_rows_labels_and_units(paths):
    merged = merge_blocks(paths)
    m = merged["measures"]
    #2 blocks: deartifacted single + pp1.8, not_deartifacted single, 2 ERNA channels each (the third isn't ERNA), V and z
    assert len(m) == 2 * 3 * 2 * 2 and set(m["channel"]) == {ERNA_A, ERNA_B}
    assert set(m["units"]) == {"V", "z"} and (m["target"] == "stn").all() and m["stimulating"].all()
    assert list(m[KEYS + ["units"]].itertuples(index=False)) == sorted(m[KEYS + ["units"]].itertuples(index=False))
    assert merged["skipped"].empty


def test_the_ruler_is_the_pooled_single_pulse_sd_and_z_measures_scale_with_it(paths):
    merged = merge_blocks(paths)
    #by hand, for increment1 depth1, deartifacted: each ERNA channel's pre window (-2, -1) ms and post window (the
    #subject's last 5 ms of single pulses), sample variances pooled by degrees of freedom
    end = (2700 - 1 - T0) / FS * 1000 #the subject's longest single (depth2) sets the post window's end
    data = block_file.read_block(paths[0])["segments"]["stim2"]["outputs"]["dbs_bipolar"]["deartifacted"]
    single = data["conditions"]["single"]
    t = single["times"] * 1000
    ss = df = 0.0
    for row in single["data"][:2]:
        for window in ((t > -2) & (t < -1), (t > end - 5) & (t <= end)):
            x = row[window]
            if len(x) > 1:
                ss += x.var(ddof=1) * (len(x) - 1)
                df += len(x) - 1
    ruler = np.sqrt(ss / df)
    b = merged["baselines"]
    got = b[(b["depth"] == "increment1_depth1_lead1") & (b["branch"] == "deartifacted")]["ruler"].unique()
    assert got == pytest.approx([ruler])
    #the coastline index and the peak amplitudes don't depend on the zero: in z units they are the raw ones / ruler
    m = merged["measures"]
    keys = (m["block"] == "increment1_depth1") & (m["branch"] == "deartifacted") & (m["condition"] == "pp1.8")
    raw, z = m[keys & (m["units"] == "V")], m[keys & (m["units"] == "z")]
    np.testing.assert_allclose(z["coastline"].to_numpy(), raw["coastline"].to_numpy() / ruler, rtol=1e-9)
    np.testing.assert_allclose(z["amplitudes_1"].to_numpy(), raw["amplitudes_1"].to_numpy() / ruler, rtol=1e-9)
    np.testing.assert_allclose(z["latencies_1"].to_numpy(), raw["latencies_1"].to_numpy())


def test_coastline_end_is_the_subjects_latest_time_per_condition(paths):
    merged = merge_blocks(paths)
    e = merged["end_ms"].set_index(["branch", "condition"])["end_ms"]
    assert e[("deartifacted", "single")] == pytest.approx((2700 - 1 - T0) / FS * 1000)
    assert e[("deartifacted", "pp1.8")] == pytest.approx((2300 - 1 - T0) / FS * 1000)
    #the shorter block's single is measured with the noise window ending at the longer one's end
    block = block_file.read_block(paths[0])["segments"]["stim2"]["outputs"]["dbs_bipolar"]["deartifacted"]
    single = block["conditions"]["single"]
    expected = erna.coastline_index(single["data"][0], single["times"] * 1000, end_ms=e[("deartifacted", "single")])
    m = merged["measures"]
    row = m[(m["block"] == "increment1_depth1") & (m["branch"] == "deartifacted") & (m["condition"] == "single")
            & (m["channel"] == ERNA_A) & (m["units"] == "V")]
    assert row["coastline"].iloc[0] == pytest.approx(expected)


def test_the_order_of_the_paths_does_not_matter(paths):
    a, b = merge_blocks(paths), merge_blocks(list(reversed(paths)))
    for name in ("measures", "baselines", "end_ms"):
        pd.testing.assert_frame_equal(a[name], b[name])


def test_each_lead_in_each_increment_is_its_own_baseline_table(tmp_path):
    #her z-score tables are one per target and stimulating status: one recording lead in one increment
    paths = _write(tmp_path, _result("increment1_depth1", 1, seed=0),
                   _result("increment2_depth1", 2, seed=50, single_n=2900, lead2_noise=20e-6))
    merged = merge_blocks(paths)
    b = merged["baselines"][merged["baselines"]["branch"] == "deartifacted"]
    assert set(b["depth"]) == {"increment1_depth1_lead1", "increment2_depth1_lead1", "increment2_depth1_lead2"}
    rulers = b.groupby("depth")["ruler"].first()
    #lead2's pair is ten times noisier: pooled with lead1 its ruler would sit between the two
    assert rulers["increment2_depth1_lead2"] > 5 * rulers["increment2_depth1_lead1"]
    #increment1's post window ends at its own latest single (2500 samples), not increment2's (2900): by hand
    single = block_file.read_block(paths[0])["segments"]["stim2"]["outputs"]["dbs_bipolar"]["deartifacted"]
    single = single["conditions"]["single"]
    t, end = single["times"] * 1000, (2500 - 1 - T0) / FS * 1000
    ss = df = 0.0
    for row in single["data"][:2]:
        for window in ((t > -2) & (t < -1), (t > end - 5) & (t <= end)):
            ss += row[window].var(ddof=1) * (window.sum() - 1)
            df += window.sum() - 1
    assert rulers["increment1_depth1_lead1"] == pytest.approx(np.sqrt(ss / df))
    m = merged["measures"]
    #increment2 stimulates lead2: its lead2 rows are the stimulating lead, its lead1 rows aren't
    inc2 = m[m["increment"] == 2]
    assert inc2[inc2["lead"] == "lead2"]["stimulating"].all() and not inc2[inc2["lead"] == "lead1"]["stimulating"].any()


def test_what_is_not_merged_is_listed(tmp_path):
    refused = _result("increment1_depth3", 1, status="refused")
    #a failed branch whose waveforms are longer than every measured one
    unfinished = _result("increment1_depth1", 1, branch_status="[E501] no refractory pair", other_n=4000)
    no_output = _result("increment1_depth2", 1)
    no_output["segments"]["stim3"] = {"counts": {}, "saturated": {}, "cleaned": {}}
    merged = merge_blocks(_write(tmp_path, refused, unfinished, no_output))
    reasons = list(merged["skipped"]["reason"])
    assert any(r.startswith("refused E107") for r in reasons)
    assert "branch status: [E501] no refractory pair" in reasons
    assert "no dbs_bipolar waveforms in this segment" in reasons
    #the finished branch is still merged, and the failed one sets no coastline end time
    assert set(merged["measures"]["branch"]) == {"deartifacted", "not_deartifacted"}
    e = merged["end_ms"]
    assert e[(e["branch"] == "not_deartifacted")]["end_ms"].max() == pytest.approx((2500 - 1 - T0) / FS * 1000)


def test_a_branch_the_profile_does_not_measure_is_listed(tmp_path):
    one = dict(SETTINGS, measure_branches=["deartifacted"])
    merged = merge_blocks(_write(tmp_path, _result("increment1_depth1", 1, settings=one)))
    assert set(merged["measures"]["branch"]) == {"deartifacted"}
    assert list(merged["skipped"]["reason"]) == ["not a branch this profile measures"]


def test_a_channel_with_no_baseline_says_so(tmp_path):
    #lead2's pair appears in pp1.8 only: no single pulse, so no zero for it
    result = _result("increment2_depth1", 2)
    result["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"]["pp1.8"] = _evoked(
        2300, (10e-6, -5e-6, 0.0), 5, lead2_noise=2e-6)
    m = merge_blocks(_write(tmp_path, result))["measures"]
    z = m[(m["channel"] == LEAD2) & (m["units"] == "z")]
    assert len(z) == 1 and z["reason"].iloc[0] == "z units: no single-pulse baseline for this lead and increment"


def test_settings_must_be_chosen_and_agree(tmp_path):
    other = dict(SETTINGS, max_peaks=4)
    mixed = _write(tmp_path, _result("increment1_depth1", 1), _result("increment1_depth2", 1, settings=other))
    with pytest.raises(ValueError, match="different measure settings"):
        merge_blocks(mixed)
    unchosen = _write(tmp_path, _result("increment1_depth4", 1, settings=dict(SETTINGS, zscore_post_ms="REQUIRED")))
    with pytest.raises(ValueError, match="hasn't chosen zscore_post_ms"):
        merge_blocks(unchosen)
    window = _write(tmp_path, _result("increment1_depth5", 1, settings=dict(SETTINGS, measure_window_ms=[3, 15])))
    with pytest.raises(ValueError, match="3 to 20 ms only"):
        merge_blocks(window)


def test_block_summary_reads_no_waveforms(paths):
    s = block_summary(paths[0])
    assert s["status"] == "done" and s["block"]["increment"] == 1
    assert s["branches"] == {("stim2", "deartifacted"): "ok", ("stim2", "not_deartifacted"): "ok"}
    assert "end_ms" not in s #the coastline end comes from the ERNA rows themselves (merge_blocks)


#--- F2 accuracy review (2026-12-10) ---

def test_coastline_end_counts_only_erna_samples(tmp_path):
    #a lead trimmed shorter than the other ends in a NaN tail, and a left-out row is NaN throughout: neither is a
    #sample in her tables, so the end is ERNA_A's last real sample (the non-ERNA row runs to the end and doesn't count)
    r = _result("increment1_depth1", 1)
    pair = r["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"]["pp1.8"]
    pair.data[0, -30:] = np.nan
    pair.data[1] = np.nan
    merged = merge_blocks(_write(tmp_path, r))
    e = merged["end_ms"].set_index(["branch", "condition"])["end_ms"]
    assert e[("deartifacted", "pp1.8")] == pytest.approx((2300 - 30 - 1 - T0) / FS * 1000)
    m = merged["measures"]
    a = m[(m["branch"] == "deartifacted") & (m["condition"] == "pp1.8") & (m["channel"] == ERNA_A)]
    assert np.isfinite(a["coastline"]).all() and (a["reason"] == "").all() #measured over its own samples
    #by hand: ERNA_A cut at its last sample, with that end
    t = (np.arange(2300 - 30) - T0) / FS * 1000
    expected = erna.coastline_index(pair.data[0, :2270], t, end_ms=t[-1])
    assert a[a["units"] == "V"]["coastline"].iloc[0] == pytest.approx(expected)


def test_her_hand_exclusions_go_after_the_zscore(tmp_path):
    #uh3004 depth4's stimulating STN rows are dropped (FASTER.m:339-342), listed, and out of the baselines. Hers
    #z-scores first, so depth1's baselines and z measures are the same with and without the drop; her coastline end
    #comes after the drop, so depth4's longer single no longer sets it
    gone = _result("increment1_depth4", 1, single_n=2800, seed=5)
    kept = _result("increment1_depth1", 1)
    for r in (gone, kept):
        r["block"]["study_id"] = "uh3004"
    paths = _write(tmp_path, gone, kept)
    merged, everything = merge_blocks(paths), merge_blocks(paths, exclusions=())
    assert set(merged["measures"]["block"]) == {"increment1_depth1"}
    assert set(everything["measures"]["block"]) == {"increment1_depth1", "increment1_depth4"}
    hand = merged["skipped"][merged["skipped"]["reason"].str.startswith("hand exclusion")]
    assert set(zip(hand["block"], hand["branch"])) == {("increment1_depth4", "deartifacted"),
                                                       ("increment1_depth4", "not_deartifacted")}
    assert set(merged["baselines"]["block"]) == {"increment1_depth1"}
    depth1 = everything["measures"][everything["measures"]["block"] == "increment1_depth1"].reset_index(drop=True)
    pd.testing.assert_frame_equal(merged["measures"].drop(columns="coastline").reset_index(drop=True),
                                  depth1.drop(columns="coastline"))
    ends = {name: m["end_ms"].set_index(["branch", "condition"])["end_ms"] for name, m in (("merged", merged),
                                                                                         ("all", everything))}
    assert ends["merged"][("deartifacted", "single")] == pytest.approx((2500 - 1 - T0) / FS * 1000)
    assert ends["all"][("deartifacted", "single")] == pytest.approx((2800 - 1 - T0) / FS * 1000)
    #its single pulses ran longer, so they set the post window's end for depth1 too, as in hers
    assert merged["baselines"].equals(everything["baselines"][everything["baselines"]["block"] == "increment1_depth1"]
                                      .reset_index(drop=True))


def test_a_refused_file_does_not_block_its_done_file(tmp_path):
    refused = _result("increment1_depth1", 1, status="refused")
    done = _result("increment1_depth1", 1)
    first = block_file.write_block(refused, tmp_path / "a_refused.h5")
    second = block_file.write_block(done, tmp_path / "b_done.h5")
    for order in ([first, second], [second, first]):
        merged = merge_blocks(order)
        assert set(merged["measures"]["block"]) == {"increment1_depth1"}


def test_each_retake_keeps_its_own_zero(tmp_path):
    #a retake at the same depth, identical but 40 uV higher: each block's channel has its own zero (40 uV apart), and
    #the ruler is the one-recording ruler (the level difference isn't noise)
    first = _result("increment1_depth1", 1)
    retake = _result("increment1_depth1_v2", 1)
    for condition in ("single", "pp1.8"):
        retake["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"][condition].data += 40e-6
    both = merge_blocks(_write(tmp_path, first, retake))
    (tmp_path / "alone").mkdir()
    alone = merge_blocks(_write(tmp_path / "alone", first))
    b = both["baselines"]
    b = b[b["branch"] == "deartifacted"].set_index(["block", "channel"])
    for channel in (ERNA_A, ERNA_B):
        assert b.loc[("increment1_depth1_v2", channel), "zero"] - b.loc[("increment1_depth1", channel), "zero"] == \
            pytest.approx(40e-6)
    a = alone["baselines"]
    assert b["ruler"].unique() == pytest.approx(a[a["branch"] == "deartifacted"]["ruler"].unique())
    #z measures: the retake's equal the first's
    m = both["measures"]
    z = m[(m["units"] == "z") & (m["branch"] == "deartifacted")]
    cols = ["rms", "coastline", "amplitudes_1"]
    np.testing.assert_allclose(z[z["block"] == "increment1_depth1_v2"][cols].to_numpy(),
                               z[z["block"] == "increment1_depth1"][cols].to_numpy(), rtol=1e-9)


def test_a_condition_with_no_erna_sample_is_measured_without_an_end(tmp_path):
    #every ERNA row of pp1.8 is NaN (only the non-ERNA pair has samples) and no other block has it: nothing sets its
    #coastline end, so its coastline is NaN with a reason; the rest of the block is still merged
    r = _result("increment1_depth1", 1)
    r["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"]["pp1.8"].data[:2] = np.nan
    merged = merge_blocks(_write(tmp_path, r))
    m = merged["measures"]
    pair = m[(m["branch"] == "deartifacted") & (m["condition"] == "pp1.8")]
    assert pair["coastline"].isna().all() and pair["reason"].str.len().gt(0).all()
    assert np.isfinite(m[m["condition"] == "single"]["coastline"]).all()
    assert ("deartifacted", "pp1.8") not in set(zip(merged["end_ms"]["branch"], merged["end_ms"]["condition"]))


def test_an_infinite_last_sample_is_not_taken_for_padding(tmp_path):
    #only NaN is padding: an infinite value at the end stays and the z baseline refuses it
    r = _result("increment1_depth1", 1)
    r["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"]["single"].data[0, -1] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        merge_blocks(_write(tmp_path, r))


def test_an_empty_merge_still_has_its_end_columns(tmp_path):
    only = _result("increment1_depth4", 1)
    only["block"]["study_id"] = "uh3004"
    merged = merge_blocks(_write(tmp_path, only))
    assert merged["measures"].empty
    assert list(merged["end_ms"].columns) == ["study_id", "stage", "branch", "condition", "end_ms"]


def test_a_zero_ruler_says_so(tmp_path, monkeypatch):
    #every baseline sample equal gives a ruler of 0, not NaN: the z rows say there's no ruler (they said "NaN or
    #infinite values" after dividing by it, Carbon r7#7)
    real = erna.zscore_baselines
    monkeypatch.setattr(erna, "zscore_baselines", lambda *a, **k: (real(*a, **k)[0], real(*a, **k)[1] * 0))
    m = merge_blocks(_write(tmp_path, _result("increment1_depth1", 1)))["measures"]
    z = m[m["units"] == "z"]
    assert len(z) and (z["reason"] == "z units: no single-pulse ruler at this depth").all()


def test_no_baseline_sample_at_all_is_not_a_crash(tmp_path, monkeypatch):
    #zscore_baselines finds nothing in either window (an axis starting after the pre window, NaN after it): no baseline
    #rows, and the z rows say why (it crashed on the empty table, Carbon r7#7)
    real = erna.zscore_baselines
    monkeypatch.setattr(erna, "zscore_baselines",
                        lambda table, **k: real(table[table["time_ms"] > -1].assign(value=np.nan), **k))
    out = merge_blocks(_write(tmp_path, _result("increment1_depth1", 1)))
    z = out["measures"][out["measures"]["units"] == "z"]
    assert out["baselines"].empty and len(z)
    assert (z["reason"] == "z units: no single-pulse baseline for this channel").all()


def test_waveforms_are_the_block_signals_in_mV(paths):
    w = increment_waveforms(paths)
    assert list(w.columns) == WAVEFORM_COLUMNS
    #de-artifacted by default: single (2500, then 2700 samples) and pp1.8 (2300) on the 2 ERNA pairs of each block
    assert len(w) == 2 * (2500 + 2300) + 2 * (2700 + 2300)
    assert set(w["channel"]) == {ERNA_A, ERNA_B} and set(w["branch"]) == {"deartifacted"}
    assert list(w["block"].drop_duplicates()) == ["increment1_depth1", "increment1_depth2"] #the sorted paths' order
    pd.testing.assert_frame_equal(increment_waveforms(paths[::-1]), w) #whatever order they are given in
    #one waveform per measured row: both branches' keys are the raw measure table's
    both = pd.concat([w, increment_waveforms(paths, branch="not_deartifacted")])
    measured = merge_blocks(paths)["measures"]
    measured = measured[measured["units"] == "V"]
    assert set(both[KEYS].itertuples(index=False, name=None)) == set(measured[KEYS].itertuples(index=False, name=None))
    one = w[(w["block"] == "increment1_depth1") & (w["condition"] == "single") & (w["channel"] == ERNA_A)]
    #the fixture's own signal (level 10 uV, seed 0), in mV, on the block file's time axis
    np.testing.assert_allclose(one["value_mV"], _signal(2500, 10e-6, 2e-6, 50e-6, 0) * 1000, rtol=1e-12)
    np.testing.assert_allclose(one["time_ms"], (np.arange(2500) - T0) / FS * 1000, rtol=1e-9, atol=1e-9)
    labels = one.iloc[0]
    assert (labels["study_id"], labels["stage"], labels["increment"], labels["depth"], labels["stim_contact"],
            labels["lead"], labels["target"], bool(labels["stimulating"]), labels["nave"]) == \
        ("uh9001", "stage1", 1, "depth1", "stim2", "lead1", "stn", True, 20)


def test_waveforms_are_picked_by_condition_channel_stim_and_branch(paths):
    single = increment_waveforms(paths, conditions=["single"], channels=[ERNA_B])
    assert set(single["condition"]) == {"single"} and set(single["channel"]) == {ERNA_B}
    assert len(single) == 2500 + 2700
    #a bare name is one name, not its letters
    pd.testing.assert_frame_equal(increment_waveforms(paths, conditions="single", channels=ERNA_B), single)
    other = increment_waveforms(paths, branch="not_deartifacted")
    assert set(other["condition"]) == {"single"} and set(other["branch"]) == {"not_deartifacted"}
    nothing = increment_waveforms(paths, stims=["stim3"])
    assert nothing.empty and list(nothing.columns) == WAVEFORM_COLUMNS


def test_a_finished_branch_is_given_even_when_the_profile_does_not_measure_it(tmp_path):
    #the one difference in which rows: merge measures the profile's measure_branches, a plot can ask for any that
    #finished
    paths = _write(tmp_path, _result("increment1_depth1", 1, settings={**SETTINGS,
                                                                       "measure_branches": ["deartifacted"]}))
    assert set(merge_blocks(paths)["measures"]["branch"]) == {"deartifacted"}
    other = increment_waveforms(paths, branch="not_deartifacted")
    assert set(other["branch"]) == {"not_deartifacted"} and len(other) == 2 * 2500


def test_waveforms_leave_out_what_merge_does_not_read(tmp_path):
    #a left-out channel (all NaN) has no rows, and a lead's NaN tail is dropped, as in the measures
    cut = _result("increment1_depth1", 1)
    data = cut["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"]["single"].data
    data[1] = np.nan
    data[0, -100:] = np.nan
    #a branch that didn't finish gives nothing; a refused file and another profile's file are passed over
    unfinished = _result("increment1_depth2", 1, branch_status="[E501] no refractory pair")
    refused = _result("increment1_depth3", 1, status="refused")
    crosstalk = _result("increment1_depth9", 1) #a file of another profile, whatever its name
    crosstalk["run"]["profile"] = "crosstalk"
    paths = _write(tmp_path, cut, unfinished, refused, crosstalk)
    w = increment_waveforms(paths, conditions="single")
    assert set(w["block"]) == {"increment1_depth1", "increment1_depth2"}
    first = w[w["block"] == "increment1_depth1"]
    assert set(first["channel"]) == {ERNA_A} and len(first) == 2400 and first["value_mV"].notna().all()
    assert set(increment_waveforms(paths, branch="not_deartifacted")["block"]) == {"increment1_depth1"}
    #a block given twice is refused, as merge_blocks
    again = block_file.write_block(_result("increment1_depth1", 1), tmp_path / "copy.h5")
    with pytest.raises(ValueError, match="give each block once"):
        increment_waveforms(paths + [again])
    with pytest.raises(ValueError, match="merge each block once"):
        merge_blocks(paths[:1] + [again])


def test_waveforms_drop_her_hand_exclusions_like_the_measures(tmp_path):
    gone, kept = _result("increment1_depth4", 1, seed=5), _result("increment1_depth1", 1)
    for r in (gone, kept):
        r["block"]["study_id"] = "uh3004"
    paths = _write(tmp_path, gone, kept)
    assert set(increment_waveforms(paths)["block"]) == {"increment1_depth1"}
    assert set(increment_waveforms(paths, exclusions=())["block"]) == {"increment1_depth1", "increment1_depth4"}
    assert set(increment_waveforms(paths)["block"]) == set(merge_blocks(paths)["measures"]["block"])


def test_a_z_waveform_comes_from_the_baselines_table(paths):
    #the docstring's recipe: (value - zero) / ruler with the channel's baseline row gives the waveform the z measures
    #were taken from
    merged = merge_blocks(paths)
    key = {"block": "increment1_depth1", "stim_contact": "stim2", "branch": "deartifacted", "channel": ERNA_A}

    def row(table, **more):
        mask = np.logical_and.reduce([table[k] == v for k, v in {**key, **more}.items()])
        assert mask.sum() == 1
        return table[mask].iloc[0]
    base = row(merged["baselines"])
    w = increment_waveforms(paths[:1], conditions="pp1.8", channels=ERNA_A)
    z = (w["value_mV"].to_numpy() / 1000 - base["zero"]) / base["ruler"]
    mine = erna.erna_measures(z, w["time_ms"].to_numpy(), FS)
    theirs = row(merged["measures"], condition="pp1.8", units="z")
    assert mine["rms"] == pytest.approx(theirs["rms"], rel=1e-9)
    assert mine["latencies_1"] == pytest.approx(theirs["latencies_1"], rel=1e-9)
    #and for every waveform of both blocks and both branches, joined on the docstring's six columns: a wrong zero or
    #ruler (another block's, another channel's) would change the RMS
    join = ["study_id", "stage", "branch", "block", "stim_contact", "channel"]
    waves = pd.concat([increment_waveforms(paths, branch=b) for b in ("deartifacted", "not_deartifacted")])
    waves = waves.merge(merged["baselines"][join + ["zero", "ruler"]], on=join, how="left", validate="many_to_one")
    assert waves["zero"].notna().all() and waves["ruler"].notna().all()
    waves["z"] = (waves["value_mV"] / 1000 - waves["zero"]) / waves["ruler"]
    z_rows = merged["measures"][merged["measures"]["units"] == "z"].set_index(KEYS)["rms"]
    checked = 0
    for key, one in waves.groupby(KEYS, sort=False):
        mine = erna.erna_measures(one["z"].to_numpy(), one["time_ms"].to_numpy(), FS)["rms"]
        assert mine == pytest.approx(z_rows.loc[key], rel=1e-9)
        checked += 1
    assert checked == len(z_rows) == 12


def test_retake_of_reads_the_take_mark():
    from analyze_dbs.merge import retake_of
    assert [retake_of(b) for b in ("increment1_depth1", "increment1_depth1_v2", "increment2_depth1_2",
                                   "increment1depth1", "STN_dbs1_v4", "dbs1_2", "contact3", "stage2_lead2_v2",
                                   "Increment1depth2_2", "increment1_depth2_V2")] == \
        ["", "v2", "2", "", "v4", "", "", "v2", "2", "v2"]


def test_each_take_has_its_own_ruler(tmp_path):
    #a noisier retake of a depth: the retake column marks it, and each take's baseline and z measures are the ones it
    #has merged alone. Also with a name spelled the other way (no underscore before depth, capital V)
    for name in ("increment1_depth1_v2", "increment1depth1_V2"):
        first = _result("increment1_depth1", 1)
        retake = _result(name, 1)
        rng = np.random.default_rng(5)
        for condition in ("single", "pp1.8"):
            ev = retake["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"][condition]
            ev.data += 30e-6 * rng.standard_normal(ev.data.shape)
        folder = tmp_path / name
        for sub in ("both", "first", "retake"):
            (folder / sub).mkdir(parents=True)
        both = merge_blocks(_write(folder / "both", first, retake))
        alone = {"increment1_depth1": merge_blocks(_write(folder / "first", first)),
                 name: merge_blocks(_write(folder / "retake", retake))}
        b = both["baselines"]
        cols = ["rms", "coastline", "amplitudes_1", "latencies_1"]
        for block, own in alone.items():
            mine = b[b["block"] == block].drop(columns="depth").reset_index(drop=True)
            pd.testing.assert_frame_equal(mine, own["baselines"].drop(columns="depth").reset_index(drop=True))
            z = both["measures"][(both["measures"]["units"] == "z") & (both["measures"]["block"] == block)]
            z_own = own["measures"][own["measures"]["units"] == "z"]
            np.testing.assert_allclose(z[cols].to_numpy(), z_own[cols].to_numpy(), rtol=1e-9)
        assert b[b["block"] == name]["ruler"].iloc[0] > 2 * b[b["block"] == "increment1_depth1"]["ruler"].iloc[0]
        assert set(b[b["block"] == name]["depth"]) == {f"{name}_lead1"}
        m = both["measures"]
        assert set(zip(m["block"], m["retake"])) == {("increment1_depth1", ""), (name, "v2")}
