"""The crosstalk measure table (analyze_dbs.crosstalk) on a made-up crosstalk block run through preprocess_dbs"""
import shutil
import warnings

import pandas as pd
import pytest

from analyze_dbs import crosstalk

block_file = pytest.importorskip("preprocess_dbs.block_file") #the block files are written by preprocess_dbs
pp_crosstalk = pytest.importorskip("preprocess_dbs.crosstalk")
from preprocess_dbs.pipeline import run_block  # noqa: E402
from preprocess_dbs.testing import ERNA, make_crosstalk_block  # noqa: E402

CONDITIONS = ["single_1", "single_2", "single_5", "pp17_3", "bursthf_1"]


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("xt")
    cases = folder / "cases"
    cases.mkdir()
    pd.DataFrame([{"study_id": "synthetic", "block": "crosstalk", "stage": "stage1", "target": "STN+GPi",
                   "leads_in_place": "2", "stim_contacts": pp_crosstalk.STIM_CONTACTS, "status": "match"}]
                 ).to_csv(cases / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": "synthetic", "target1": "STN", "target2": "GPi",
                   "lead_model": "medtronic_directional_8"}]).to_csv(cases / "cases.csv", index=False)
    make_crosstalk_block(folder / "crosstalk.h5", CONDITIONS, repeats=2)
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp.setattr(pp_crosstalk, "SEQUENCE", CONDITIONS * 2)
        result = run_block(folder / "crosstalk.h5", cases, profile="crosstalk")
    assert result["status"] == "done"
    path = block_file.write_block(result, folder / "out" / "crosstalk.h5")
    refused = dict(result, status="refused", code="E119", reason="made up", segments={})
    other = block_file.write_block(refused, folder / "out" / "refused.h5")
    return crosstalk.write_tables([path, other], folder / "tables"), folder


def test_one_row_per_condition_pulse_and_pair(tables):
    t, _ = tables
    m = t["measures"]
    pairs = {f"lead{lead}_c{a}-lead{lead}_c{b}" for lead in (1, 2) for a, b in ((6, 5), (7, 6), (5, 7), (8, 567))}
    assert set(m["channel"]) == pairs
    assert set(m["condition"]) == {"single_1", "single_2", "single_5", "pp17_3", "bursthf_1"}
    #a burst's 10 pulses, each its own waveform; singles and pairs have no pulse number
    assert sorted(m.loc[m["condition"] == "bursthf_1", "pulse"].dropna().unique()) == list(range(1, 11))
    assert m.loc[m["condition"] == "pp17_3", "pulse"].isna().all()
    assert len(m) == len(pairs) * (4 + 10) and not m.duplicated(crosstalk.KEYS).any()
    assert (m["units"] == "V").all() and set(m["target"]) == {"stn", "gpi"}


def test_lead_fires_and_voices(tables):
    m = tables[0]["measures"]
    s1 = m[m["condition"] == "single_1"]
    assert (s1["lead_fires"] == (s1["lead"] == "lead1")).all() and set(s1["voices"]) == {"A"}
    assert m.loc[m["condition"] == "pp17_3", "lead_fires"].all()
    assert set(m.loc[m["condition"] == "pp17_3", "voices"]) == {"A-B"}


def test_the_made_up_erna_is_measured(tables):
    m = tables[0]["measures"]
    for condition, channel in (("single_1", "lead1_c7-lead1_c6"), ("single_2", "lead2_c7-lead2_c6")):
        row = m[(m["condition"] == condition) & (m["channel"] == channel)]
        assert len(row) == 1 and row["freq"].iloc[0] == pytest.approx(ERNA["freq_hz"], rel=0.1)


def test_files_written_and_refused_blocks_skipped(tables):
    t, folder = tables
    assert list(t["skipped"]["reason"].str[:12]) == ["refused E119"]
    back = pd.read_csv(folder / "tables" / "crosstalk_erna_mV.csv")
    assert len(back) == len(t["measures"]) and "units" not in back
    v = t["measures"].reset_index(drop=True)
    assert back["rms"].to_numpy() == pytest.approx(v["rms"].to_numpy() * 1000, nan_ok=True)
    assert not (folder / "tables" / "crosstalk_erna_z_own_voice.csv").exists()


def test_split_condition():
    assert crosstalk.split_condition("bursthf_3_17") == ("bursthf_3", 17)
    assert crosstalk.split_condition("pp1_5") == ("pp1_5", None)
    assert crosstalk.split_condition("single_2") == ("single_2", None)


def test_a_left_out_pair_is_not_a_row(monkeypatch):
    #postprocessing puts a pair whose contact is left out back as a NaN row: it isn't measured
    import numpy as np
    times = np.arange(-2, 40, 1000 / 24414.0625) / 1000
    good = np.sin(2 * np.pi * 250 * times) * 1e-4
    block = {"block": {"study_id": "synthetic", "block": "crosstalk", "target1": "STN", "target2": "GPi"},
             "provenance": {"profile": "crosstalk", "settings": {"max_peaks": 8}}, "status": "done",
             "segments": {"crosstalk": {"outputs": {"dbs_bipolar": {"not_deartifacted": {"status": "ok", "conditions": {
                 "single_1": {"times": times, "fs": 24414.0625, "nave": 15,
                              "channels": ["lead1_c6-lead1_c5", "lead1_c7-lead1_c6"],
                              "data": np.vstack([good, np.full_like(good, np.nan)])}}}}}}}}
    monkeypatch.setattr(crosstalk, "read_block", lambda path: block)
    m = crosstalk.crosstalk_measures(["x.h5"])["measures"]
    assert list(m["channel"]) == ["lead1_c6-lead1_c5"]


def test_a_lead_that_ends_earlier_is_measured_over_its_own_samples(monkeypatch):
    #preprocess_dbs trims each lead on its own, so a lead that ends earlier has a NaN tail in the block file: it is
    #measured (coastline's noise window, the z post window) as if the tail weren't there, and has no NaN sample rows
    import numpy as np
    fs = 24414.0625
    times = np.arange(-round(0.002 * fs), round(0.040 * fs)) / fs
    wave = np.sin(2 * np.pi * 250 * times) * 1e-4 * np.exp(-times / 0.02) + 1e-6 * np.cos(2 * np.pi * 900 * times)
    short = round(0.030 * fs) #lead 2 ends 10 ms earlier
    tailed = wave.copy()
    tailed[short:] = np.nan

    def block(data2, times2):
        conditions = {"single_2": {"times": times2, "fs": fs, "nave": 15, "channels": ["lead2_c6-lead2_c5"],
                                   "data": data2[None, :]}}
        return {"block": {"study_id": "synthetic", "block": "crosstalk", "target1": "STN", "target2": "GPi"},
                "provenance": {"profile": "crosstalk", "settings": {"max_peaks": 8}}, "status": "done",
                "segments": {"crosstalk": {"outputs": {"dbs_bipolar": {"not_deartifacted": {
                    "status": "ok", "conditions": conditions}}}}}}
    monkeypatch.setattr(crosstalk, "read_block", lambda path: block(tailed, times))
    with_tail = crosstalk.crosstalk_measures(["x.h5"], baseline="own_voice")
    waves = crosstalk.crosstalk_waveforms(["x.h5"])
    monkeypatch.setattr(crosstalk, "read_block", lambda path: block(wave[:short], times[:short]))
    cut = crosstalk.crosstalk_measures(["x.h5"], baseline="own_voice")
    pd.testing.assert_frame_equal(with_tail["measures"], cut["measures"])
    pd.testing.assert_frame_equal(with_tail["baselines"], cut["baselines"])
    assert with_tail["measures"]["reason"].eq("").all() and np.isfinite(with_tail["measures"]["coastline"]).all()
    assert len(waves) == short and waves["value_mV"].notna().all()


@pytest.fixture(scope="module")
def zscored(tables):
    _, folder = tables
    paths = sorted((folder / "out").glob("*.h5"))
    return crosstalk.write_tables(paths, folder / "z", baseline="own_voice"), folder


def test_z_rows_are_the_volt_rows_over_their_ruler(zscored):
    t, folder = zscored
    m, b = t["measures"], t["baselines"]
    assert set(m["units"]) == {"V", "z"} and (m["units"] == "V").sum() == (m["units"] == "z").sum()
    assert len(b) == 8 and (b["ruler"] > 0).all()
    assert set(b.loc[b["lead"] == "lead1", "single"]) == {"single_1"}
    assert set(b.loc[b["lead"] == "lead2", "single"]) == {"single_2"}
    #a peak-to-trough amplitude doesn't move with the zero, so in z it is the volt amplitude over the lead's ruler
    v = m[m["units"] == "V"].set_index(crosstalk.KEYS)
    z = m[m["units"] == "z"].set_index(crosstalk.KEYS)
    ruler = v["lead"].map(b.groupby("lead")["ruler"].first())
    assert z["amplitudes_1"].to_numpy() == pytest.approx((v["amplitudes_1"] / ruler).to_numpy(), rel=1e-6,
                                                         nan_ok=True)
    assert (z["latencies_1"].fillna(-1) == v["latencies_1"].fillna(-1)).all()
    for name in ("crosstalk_erna_z_own_voice.csv", "crosstalk_baselines_own_voice_mV.csv"):
        assert (folder / "z" / name).exists()


def test_a_baseline_single_that_is_missing_says_so(monkeypatch):
    import numpy as np
    times = np.arange(-2, 40, 1000 / 24414.0625) / 1000
    good = np.sin(2 * np.pi * 250 * times) * 1e-4
    block = {"block": {"study_id": "synthetic", "block": "crosstalk", "target1": "STN", "target2": "GPi"},
             "provenance": {"profile": "crosstalk", "settings": {"max_peaks": 8}}, "status": "done",
             "segments": {"crosstalk": {"outputs": {"dbs_bipolar": {"not_deartifacted": {"status": "ok", "conditions": {
                 "single_1": {"times": times, "fs": 24414.0625, "nave": 15, "channels": ["lead1_c6-lead1_c5"],
                              "data": good[None]}}}}}}}}
    monkeypatch.setattr(crosstalk, "read_block", lambda path: block)
    m = crosstalk.crosstalk_measures(["x.h5"], baseline="single_2")["measures"]
    z = m[m["units"] == "z"]
    assert len(z) == 1 and z["reason"].iloc[0] == "z units: no single_2 waveform on lead1 for the baseline"
    assert z["rms"].isna().all()
    with pytest.raises(ValueError, match="baseline must be"):
        crosstalk.crosstalk_measures([], baseline="single")


def test_waveforms_are_the_block_signals_in_mV(tables):
    t, folder = tables
    paths = sorted((folder / "out").glob("*.h5"))
    w = crosstalk.crosstalk_waveforms(paths, conditions=["single_1", "bursthf_1"])
    assert set(w["condition"]) == {"single_1", "bursthf_1"}
    assert set(w["channel"]) == set(t["measures"]["channel"])
    assert w.groupby(["condition", "pulse"], dropna=False).ngroups == 11
    one = crosstalk.crosstalk_waveforms(paths, conditions=["single_1"], channels=["lead1_c7-lead1_c6"])
    block = block_file.read_block(paths[0])
    c = block["segments"]["crosstalk"]["outputs"]["dbs_bipolar"]["not_deartifacted"]["conditions"]["single_1"]
    assert one["value_mV"].to_numpy() == pytest.approx(c["data"][c["channels"].index("lead1_c7-lead1_c6")] * 1000)
    assert one["time_ms"].to_numpy() == pytest.approx(c["times"] * 1000)


def test_the_ruler_and_zero_by_hand(zscored):
    #the lead 1 ruler pooled by hand from single_1's windows (pre -2 < t < -1 ms, the last 5 ms), and the zero used:
    #a z row's RMS is the RMS of (signal - zero) / ruler, which the zero moves (the 600 Hz filter keeps the mean)
    import numpy as np
    from analyze_dbs import erna
    t, folder = zscored
    paths = sorted((folder / "out").glob("*.h5"))
    w = crosstalk.crosstalk_waveforms(paths, conditions=["single_1"])
    w = w[w["lead"] == "lead1"]
    end = w["time_ms"].max()
    ss = df = 0.0
    zeros = {}
    for channel, g in w.groupby("channel"):
        pre = g.loc[(g["time_ms"] > -2) & (g["time_ms"] < -1), "value_mV"]
        post = g.loc[(g["time_ms"] > end - 5) & (g["time_ms"] <= end), "value_mV"]
        zeros[channel] = (pre.mean() + post.mean()) / 2
        for x in (pre, post):
            ss += x.var(ddof=1) * (len(x) - 1)
            df += len(x) - 1
    b = t["baselines"].set_index("channel")
    lead1 = b[b["lead"] == "lead1"]
    assert lead1["ruler"].iloc[0] * 1000 == pytest.approx(np.sqrt(ss / df), rel=1e-9)
    assert (lead1["zero"] * 1000).to_dict() == pytest.approx(zeros, rel=1e-9)
    channel = "lead1_c7-lead1_c6"
    g = w[w["channel"] == channel]
    z = (g["value_mV"].to_numpy() - zeros[channel]) / np.sqrt(ss / df)
    m = t["measures"]
    row = m[(m["condition"] == "single_1") & (m["channel"] == channel) & (m["units"] == "z")]
    assert row["rms"].iloc[0] == pytest.approx(erna.erna_rms(z, g["time_ms"].to_numpy(), 24414.0625), rel=1e-6)


def test_each_lead_keeps_its_target(tables):
    m = tables[0]["measures"]
    assert set(m.loc[m["lead"] == "lead1", "target"]) == {"stn"}
    assert set(m.loc[m["lead"] == "lead2", "target"]) == {"gpi"}


def test_no_block_and_a_block_twice(tables, tmp_path):
    _, folder = tables
    t = crosstalk.write_tables([], tmp_path / "none", baseline="own_voice")
    assert t["measures"].empty and (tmp_path / "none" / "crosstalk_erna_z_own_voice.csv").exists()
    path = sorted((folder / "out").glob("*.h5"))
    done = [p for p in path if crosstalk.read_block(p)["status"] != "refused"][0]
    with pytest.raises(ValueError, match="give each block once"):
        crosstalk.crosstalk_measures([done, done])
    with pytest.raises(ValueError, match="give each block once"):
        crosstalk.crosstalk_waveforms([done, done])


def test_a_refused_copy_gives_the_same_tables_whichever_name_sorts_first(tables, tmp_path):
    #the fixture's refused copy (refused.h5) sorts after its finished block (crosstalk.h5); here one sorts before
    _, folder = tables
    done, after = folder / "out" / "crosstalk.h5", folder / "out" / "refused.h5"
    before = tmp_path / "a_refused.h5"
    shutil.copy(after, before)
    first = crosstalk.crosstalk_measures([done, before], baseline="own_voice")
    second = crosstalk.crosstalk_measures([done, after], baseline="own_voice")
    pd.testing.assert_frame_equal(first["measures"], second["measures"])
    pd.testing.assert_frame_equal(first["baselines"], second["baselines"])
    assert len(first["skipped"]) == 1 and first["skipped"]["reason"].iloc[0].startswith("refused E119")
    assert len(crosstalk.crosstalk_waveforms([done, before])) == len(crosstalk.crosstalk_waveforms([done]))


def test_pair_gaps_are_the_protocols():
    #the plots mark a pair's second pulse from this table: it has to be the one the blocks were labelled with
    assert crosstalk.PAIR_GAPS_MS == pp_crosstalk.PAIR_GAPS_MS
    assert crosstalk.BURST_PULSES == pp_crosstalk.BURST_PULSES
    assert crosstalk.BURST_PERIODS_MS == pp_crosstalk.BURST_PERIODS_MS == {"hf": 7.69, "lf": 23.07}
    assert crosstalk.BURST_DELAYS_MS == pp_crosstalk.BURST_DELAYS_MS == {"hf": 3.85, "lf": 11.54}
    assert crosstalk.pair_gap_ms("pp17_3") == 4.81 and crosstalk.pair_gap_ms("pp23_1") == 15.38
    assert crosstalk.pair_gap_ms("single_1") is None and crosstalk.pair_gap_ms("bursthf_3") is None
    for wrong in ("pp50_1", "pp01_1", "ppx_1"): #a name the protocol doesn't have, however close
        with pytest.raises(ValueError, match=wrong):
            crosstalk.pair_gap_ms(wrong)


def test_clocks_are_the_peaks_each_waveform_was_trimmed_on(tables, monkeypatch):
    import numpy as np
    t, folder = tables
    paths = sorted((folder / "out").glob("*.h5"))
    clocks = crosstalk.crosstalk_clocks(paths)
    assert list(clocks.columns) == crosstalk.CLOCK_COLUMNS
    #one row per waveform: the same waveforms as the measure table
    volts = t["measures"][t["measures"]["units"] == "V"]
    assert len(clocks) == len(volts)
    def names(table): #(condition, pulse or 0, channel) of every row
        return sorted(zip(table["condition"], pd.to_numeric(table["pulse"]).fillna(0).astype(int), table["channel"]))

    assert names(clocks) == names(volts) and len(set(names(clocks))) == len(clocks)
    #a waveform's clock is the block file's peaks value for its channel, rounded to a sample
    block = block_file.read_block(paths[0])
    conditions = block["segments"]["crosstalk"]["outputs"]["dbs_bipolar"]["not_deartifacted"]["conditions"]
    by_name = {(r.condition, r.pulse if r.pulse == r.pulse else None, r.channel): r for r in clocks.itertuples()}
    for name, c in conditions.items():
        condition, pulse = crosstalk.split_condition(name)
        for channel, peak in zip(c["channels"], c["peaks"]):
            if (condition, pulse, channel) in by_name:
                row = by_name[condition, pulse, channel]
                assert row.clock_sample == np.round(peak) and row.fs == c["fs"]
                #and that is its trim reference single's: the single of the voice that fires first
                single = conditions[pp_crosstalk.trim_reference(name)]
                assert row.clock_sample == np.round(single["peaks"][single["channels"].index(channel)])
    some = crosstalk.crosstalk_clocks(paths, conditions=["pp17_3"], channels=["lead2_c7-lead2_c6"])
    assert list(some["condition"]) == ["pp17_3"] and list(some["channel"]) == ["lead2_c7-lead2_c6"]
    #worked by hand: peaks 35.53 and 38.4 are samples 36 and 38. A channel left out (all NaN) is not a row, and a
    #block with no peaks has no clock
    times = np.arange(-2, 40, 1000 / 24414.0625) / 1000
    good = np.sin(2 * np.pi * 250 * times) * 1e-4
    single = {"times": times, "fs": 24414.0625, "nave": 15, "peaks": np.array([35.53, 38.4, 40.0]),
              "channels": ["lead1_c6-lead1_c5", "lead2_c7-lead2_c6", "lead1_c7-lead1_c6"],
              "data": np.vstack([good, good, np.full_like(good, np.nan)])}
    made = {"block": {"study_id": "synthetic", "block": "crosstalk", "target1": "STN", "target2": "GPi"},
            "provenance": {"profile": "crosstalk", "settings": {"max_peaks": 8}}, "status": "done",
            "segments": {"crosstalk": {"outputs": {"dbs_bipolar": {"not_deartifacted": {
                "status": "ok", "conditions": {"single_1": single}}}}}}}
    monkeypatch.setattr(crosstalk, "read_block", lambda path: made)
    by_hand = crosstalk.crosstalk_clocks(["x.h5"])
    assert by_hand.to_dict("list") == {
        "study_id": ["synthetic"] * 2, "block": ["crosstalk"] * 2, "condition": ["single_1"] * 2,
        "pulse": [None, None], "channel": ["lead1_c6-lead1_c5", "lead2_c7-lead2_c6"], "lead": ["lead1", "lead2"],
        "clock_sample": [36.0, 38.0], "fs": [24414.0625] * 2}
    #peaks that aren't one per channel can't be told apart: no channel has a clock, and no waveform is lost. The
    #same for a block built without them (a file always has them: read_block needs the dataset)
    waveforms = crosstalk.crosstalk_waveforms(["x.h5"])
    for peaks in (np.array([35.53, 38.4]), None):
        if peaks is None:
            del single["peaks"]
        else:
            single["peaks"] = peaks
        unknown = crosstalk.crosstalk_clocks(["x.h5"])
        assert list(unknown["channel"]) == ["lead1_c6-lead1_c5", "lead2_c7-lead2_c6"]
        assert unknown["clock_sample"].isna().all()
        pd.testing.assert_frame_equal(crosstalk.crosstalk_waveforms(["x.h5"]), waveforms)
        assert len(crosstalk.crosstalk_measures(["x.h5"])["measures"]) == 2
