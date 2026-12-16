"""The stage 2 tables (analyze_dbs.stage2) on a made-up UH stage 2 recording put through preprocess_dbs"""
import warnings

import pandas as pd
import pytest

from analyze_dbs import stage2

block_file = pytest.importorskip("preprocess_dbs.block_file") #the block files are written by preprocess_dbs
from preprocess_dbs.pipeline import run_block  # noqa: E402
from preprocess_dbs.testing import make_stage2_block  # noqa: E402


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stage2")
    cases = folder / "cases"
    cases.mkdir()
    pd.DataFrame([{"study_id": "SYN2", "block": "contact2", "stage": "stage2", "target": "STN", "leads_in_place": "1",
                   "stim_contacts": "2", "status": "match"}]).to_csv(cases / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": "SYN2", "target1": "STN", "target2": "",
                   "lead_model": "medtronic_directional_8"}]).to_csv(cases / "cases.csv", index=False)
    pd.DataFrame(columns=["study_id", "stage", "block", "channel"]).to_csv(cases / "dnu_channels.csv", index=False)
    make_stage2_block(folder / "contact2.h5", reps=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(folder / "contact2.h5", cases, "stage2")
    assert result["status"] == "done"
    from preprocess_dbs.run import WRITTEN_OUTPUTS
    path = block_file.write_block(result, folder / "out" / "contact2.h5", outputs=WRITTEN_OUTPUTS["stage2"])
    refused = dict(result, status="refused", code="E108", reason="made up", segments={})
    other = block_file.write_block(refused, folder / "out" / "refused.h5")
    return result, path, other, folder


def test_the_index_has_every_average_of_both_branches(made):
    result, path, other, folder = made
    t = stage2.write_tables([path, other], folder / "tables")
    ix = t["index"]
    assert set(ix["output"]) == {"dbs_bipolar", "dbs_commonavg"} and set(ix["stim"]) == {"stim2"}
    bip = ix[ix["output"] == "dbs_bipolar"]
    nd = bip[bip["branch"] == "not_deartifacted"]
    de = bip[bip["branch"] == "deartifacted"]
    assert len(nd) == 69 and len(de) == 67 #the 20 and 25 ms pairs aren't de-artifacted (hers)
    assert nd.set_index("condition").loc["single", "nave"] == 2
    assert nd.set_index("condition").loc["single", "n_samples"] == 2551
    assert list(t["skipped"]["reason"].str[:12]) == ["refused E108"]
    back = pd.read_csv(folder / "tables" / "stage2_index.csv")
    assert len(back) == len(ix)


def test_waveforms_in_mV_match_the_block_file(made):
    result, path, _, _ = made
    w = stage2.stage2_waveforms([path], branch="not_deartifacted", conditions=["single"],
                                channels=["lead1_c3-lead1_c4"])
    ev = result["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]["single"]
    assert w["value_mV"].to_numpy() == pytest.approx(ev.data[ev.ch_names.index("lead1_c3-lead1_c4")] * 1000)
    assert w["time_ms"].to_numpy() == pytest.approx(ev.times * 1000)
    assert w["time_ms"].iloc[0] == pytest.approx(-1.0) and (w["stim_lead"] == "lead1").all()
    assert stage2.stage2_waveforms([path], conditions=["nothing"]).empty


def test_a_recording_twice_is_refused(made):
    _, path, _, _ = made
    with pytest.raises(ValueError, match="give each recording once"):
        stage2.stage2_index([path, path])
    assert stage2.stage2_index([])["index"].empty



def test_the_measures_are_stage_1s_on_her_7_pairs(made):
    #her 7 pairs as stage 2 names them, on the stimulated lead, the de-artifacted branch, raw and z, rest left out
    import numpy as np
    from analyze_dbs import erna
    result, path, other, folder = made
    m = stage2.stage2_measures([path, other])
    t = m["measures"]
    assert set(t["channel"]) == {"lead1_c3-lead1_c4", "lead1_c5-lead1_c6", "lead1_c6-lead1_c7", "lead1_c7-lead1_c5",
                                 "lead1_c8-lead1_c567"} #2-3 and 4-2 hold the stim contact, c2
    assert set(t["branch"]) == {"deartifacted"} and set(t["units"]) == {"V", "z"} and "rest" not in set(t["condition"])
    assert (t["target"] == "stn").all() and (t["lead"] == "lead1").all() and t["stimulating"].all()
    ev = result["segments"]["stim2"]["cleaned"]["dbs_bipolar"]["deartifacted"]["single"]
    k = ev.ch_names.index("lead1_c3-lead1_c4")
    want = erna.erna_measures(ev.data[k], ev.times * 1000, ev.info["sfreq"], max_peaks=8)
    pick = (t["condition"] == "single") & (t["channel"] == "lead1_c3-lead1_c4")
    raw, z = t[pick & (t["units"] == "V")].iloc[0], t[pick & (t["units"] == "z")].iloc[0]
    assert raw["rms"] == pytest.approx(want["rms"]) and raw["latencies_1"] == pytest.approx(want["latencies_1"])
    #the z baseline: each channel's zero is its single's last 5 ms mean, one ruler pooled over the run's channels.
    #Read from the block file: its float times decide which sample sits on the window's edge
    from analyze_dbs.blocks import read_block
    single = read_block(path)["segments"]["stim2"]["outputs"]["dbs_bipolar"]["deartifacted"]["conditions"]["single"]
    data, names = np.asarray(single["data"]), list(single["channels"])
    b = m["baselines"].set_index("channel")
    times = np.round(np.asarray(single["times"]) * 1000, 6) #the edge at 45 ms is out by the rule, not by float noise
    post = times > times[-1] - 5
    assert post.sum() == 250 #5 ms at 50 kHz
    assert b.loc["lead1_c3-lead1_c4", "zero"] == pytest.approx(data[names.index("lead1_c3-lead1_c4")][post].mean())
    windows = [data[names.index(c)][post] for c in b.index]
    pooled = np.sqrt(sum(((w - w.mean()) ** 2).sum() for w in windows) / sum(len(w) - 1 for w in windows))
    assert (b["ruler"] == b["ruler"].iloc[0]).all() and b["ruler"].iloc[0] == pytest.approx(pooled)
    assert z["amplitudes_1"] == pytest.approx(raw["amplitudes_1"] / pooled)
    assert z["latencies_1"] == pytest.approx(raw["latencies_1"])
    #the refused file and the branch the profile doesn't measure are listed
    reasons = list(m["skipped"]["reason"])
    assert any(r.startswith("refused E108") for r in reasons) and "not a branch this profile measures" in reasons


def test_a_file_run_before_the_measures_were_chosen_is_listed_not_measured(made, tmp_path):
    import json
    result, path, _, _ = made
    settings = dict(json.loads(result["run"]["settings"]), measure_window_ms="REQUIRED")
    old = dict(result, block=dict(result["block"], block="contact2_old"),
               run=dict(result["run"], settings=json.dumps(settings)))
    from preprocess_dbs.run import WRITTEN_OUTPUTS
    old_path = block_file.write_block(old, tmp_path / "old.h5", outputs=WRITTEN_OUTPUTS["stage2"])
    m = stage2.stage2_measures([path, old_path])
    assert set(m["measures"]["block"]) == {"contact2"}
    assert m["skipped"].set_index("block").loc["contact2_old", "reason"].startswith("its profile hasn't chosen")


def test_a_run_with_no_single_pulse_has_no_z_values():
    import numpy as np
    part = pd.DataFrame({"study_id": "s", "block": "b", "stim": "stim3", "lead": "lead1", "channel": ["x", "y"],
                         "condition": "pair_isi2", "_signal": [np.ones(1300), np.zeros(1300)],
                         "_times_ms": [-1 + np.arange(1300) * 0.02] * 2}) #50 kHz, -1 to 25 ms
    settings = {"zscore_baseline_condition": "single", "zscore_pre_ms": [], "zscore_post_ms": 5}
    z, base = stage2._z_rows(part, settings)
    assert z["_why"].str.contains("no single pulse").all() and base.empty
    #and those rows are measured as NaN with that reason, not as the raw signal
    labels = {"retake": "", "stim_lead": "lead1", "target": "stn", "stimulating": True, "branch": "deartifacted", "nave": 2,
              "fs": 50000.0}
    out = stage2._measure(z.assign(**labels), {"measure_window_ms": [3.0, 20.0], "max_peaks": 8}, {}, "z")
    assert all(np.isnan(r["rms"]) and r["reason"].startswith("z units: no single pulse") for r in out)


def test_the_measure_tables_are_written_in_mV(made):
    result, path, other, folder = made
    t = stage2.write_tables([path, other], folder / "tables2")
    back = pd.read_csv(folder / "tables2" / "stage2_erna_mV.csv")
    m = stage2.stage2_measures([path])["measures"]
    raw = m[m["units"] == "V"].reset_index(drop=True)
    assert len(back) == len(raw)
    for column in ("rms", "coastline", "amplitudes_1"): #volts to mV
        assert back[column].to_numpy() == pytest.approx(raw[column].to_numpy() * 1000, nan_ok=True)
    assert back["latencies_1"].to_numpy() == pytest.approx(raw["latencies_1"].to_numpy(), nan_ok=True) #ms stay ms
    base = pd.read_csv(folder / "tables2" / "stage2_baselines_mV.csv")
    volts = stage2.stage2_measures([path])["baselines"]
    assert base[["zero", "ruler"]].to_numpy() == pytest.approx(volts[["zero", "ruler"]].to_numpy() * 1000)
    for name in ("erna_z", "baselines_mV", "end_ms", "measure_skipped"):
        assert (folder / "tables2" / f"stage2_{name}.csv").exists() and name in t


def test_each_recording_lead_has_its_own_ruler(tmp_path):
    #two leads in (a UH study: only UH studies are analysed with two leads): as stage 1, each lead's channels get their own ruler, and the lead not stimulated is kept as such
    cases = tmp_path / "cases"
    cases.mkdir()
    pd.DataFrame([{"study_id": "uh9002", "block": "dbs1_3", "stage": "stage2", "target": "STN", "leads_in_place": "2",
                   "stim_contacts": "3", "status": "match"}]).to_csv(cases / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": "uh9002", "target1": "STN", "target2": "GPi",
                   "lead_model": "medtronic_directional_8"}]).to_csv(cases / "cases.csv", index=False)
    pd.DataFrame(columns=["study_id", "stage", "block", "channel"]).to_csv(cases / "dnu_channels.csv", index=False)
    make_stage2_block(tmp_path / "dbs1_3.h5", reps=2, block="dbs1_3", leads=2, subject="uh9002")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(tmp_path / "dbs1_3.h5", cases, "stage2")
    from preprocess_dbs.run import WRITTEN_OUTPUTS
    path = block_file.write_block(result, tmp_path / "out" / "dbs1_3.h5", outputs=WRITTEN_OUTPUTS["stage2"])
    m = stage2.stage2_measures([path])
    b, t = m["baselines"], m["measures"]
    assert set(b["lead"]) == {"lead1", "lead2"} and (b.groupby("lead")["ruler"].nunique() == 1).all()
    #each lead's ruler is pooled over its own channels' single-pulse windows only
    import numpy as np
    from analyze_dbs.blocks import read_block
    single = read_block(path)["segments"]["stim3"]["outputs"]["dbs_bipolar"]["deartifacted"]["conditions"]["single"]
    data, names = np.asarray(single["data"]), list(single["channels"])
    times = np.round(np.asarray(single["times"]) * 1000, 6)
    post = times > times[-1] - 5
    for lead, part in b.groupby("lead"):
        windows = [data[names.index(c)][post] for c in part["channel"]]
        pooled = np.sqrt(sum(((w - w.mean()) ** 2).sum() for w in windows) / sum(len(w) - 1 for w in windows))
        assert part["ruler"].iloc[0] == pytest.approx(pooled)
    assert (b[b["lead"] == "lead2"]["channel"].str.startswith("lead2_")).all()
    other = t[t["lead"] == "lead2"]
    assert set(other["stimulating"]) == {False} and set(other["target"]) == {"gpi"}
    assert set(t[t["lead"] == "lead1"]["stimulating"]) == {True}


def _relabelled(result, tmp_path, name, **changes):
    #the made-up recording again under another block name, with its block labels or run settings changed
    import json
    from preprocess_dbs.run import WRITTEN_OUTPUTS
    settings = dict(json.loads(result["run"]["settings"]), **changes.pop("settings", {}))
    copy = dict(result, block=dict(result["block"], block=name, **changes),
                run=dict(result["run"], settings=json.dumps(settings)))
    return block_file.write_block(copy, tmp_path / f"{name}.h5", outputs=WRITTEN_OUTPUTS["stage2"])


def test_a_window_erna_measures_cant_measure_and_disagreeing_targets_are_refused(made, tmp_path):
    result, path, _, _ = made
    other_window = _relabelled(result, tmp_path, "w", settings={"measure_window_ms": [2.8, 20.0]})
    with pytest.raises(ValueError, match="3 to 20 ms only"):
        stage2.stage2_measures([other_window])
    other_target = _relabelled(result, tmp_path, "t", target1="GPi")
    with pytest.raises(ValueError, match="disagree on its targets"):
        stage2.stage2_measures([path, other_target])


def test_nothing_measured_still_writes_tables_that_read_back(made, tmp_path):
    result, _, other, _ = made
    old = _relabelled(result, tmp_path, "old", settings={"zscore_post_ms": "REQUIRED"})
    stage2.write_tables([old, other], tmp_path / "tables")
    for name in ("erna_mV", "erna_z", "baselines_mV", "measure_skipped"):
        back = pd.read_csv(tmp_path / "tables" / f"stage2_{name}.csv")
        assert list(back.columns) and (name == "measure_skipped") == (len(back) > 0)


def test_a_refusal_writes_nothing(made, tmp_path):
    result, path, _, _ = made
    peaks = _relabelled(result, tmp_path, "p", settings={"max_peaks": 4})
    with pytest.raises(ValueError, match="other measure settings"):
        stage2.write_tables([path, peaks], tmp_path / "tables")
    assert not list((tmp_path / "tables").glob("*.csv"))


def test_a_retake_is_marked(made, tmp_path):
    result, path, _, _ = made
    retake = _relabelled(result, tmp_path, "contact2_v2")
    t = stage2.stage2_measures([path, retake])["measures"]
    assert set(zip(t["block"], t["retake"])) == {("contact2", ""), ("contact2_v2", "v2")}
