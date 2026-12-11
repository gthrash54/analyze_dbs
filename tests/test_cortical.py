"""The cortical-stimulation tables (analyze_dbs.cortical) on a made-up MOTIF run put through preprocess_dbs"""
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest

from analyze_dbs import cortical

block_file = pytest.importorskip("preprocess_dbs.block_file") #the block files are written by preprocess_dbs
from preprocess_dbs.pipeline import run_block  # noqa: E402
from preprocess_dbs.testing import ERNA, make_cortical_block  # noqa: E402


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cortical")
    cases = folder / "cases"
    cases.mkdir()
    pd.DataFrame([{"study_id": "MOTIF1", "run_id": "run-synthetic", "disposition": "candidate stimulation"}]).to_csv(
        cases / "motif_runs.csv", index=False)
    pd.DataFrame([{"study_id": "MOTIF1", "run_id": "run-synthetic", "stage": "stage2", "site": "M1",
                   "recording_target": "STN"}]).to_csv(cases / "motif_run_table.csv", index=False)
    truth = make_cortical_block(folder / "run.h5")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_block(folder / "run.h5", cases, "cortical")
    assert result["status"] == "done"
    from preprocess_dbs.run import WRITTEN_OUTPUTS #every output, as erna run writes a cortical run
    path = block_file.write_block(result, folder / "out" / "run.h5", outputs=WRITTEN_OUTPUTS["cortical"])
    refused = dict(result, status="refused", code="E117", reason="made up", segments={})
    other = block_file.write_block(refused, folder / "out" / "refused.h5")
    return cortical.write_tables([path, other], folder / "tables"), folder, truth, result, path


def test_one_row_per_pair_with_her_seven_marked(tables):
    t, _, _, result, _ = tables
    m = t["measures"]
    assert len(m) == 21 and set(m["condition"]) == {"group3_3"} and (m["units"] == "V").all()
    assert m["erna_pair"].sum() == 7
    assert set(m.loc[m["erna_pair"], "channel"]) == {"lead1_c3-lead1_c2", "lead1_c4-lead1_c3", "lead1_c2-lead1_c4",
                                                     "lead1_c6-lead1_c5", "lead1_c7-lead1_c6", "lead1_c5-lead1_c7",
                                                     "lead1_c8-lead1_c567"}
    first = m.iloc[0]
    assert (first["study_id"], first["block"], first["stage"], first["stim_site"], first["target"]) == \
        ("MOTIF1", "run-synthetic", "stage2", "M1", "stn")
    assert (m["nave"] == 20).all()


def test_the_measures_are_preprocess_dbs_own(tables):
    #the same erna_measures on the same waveform: the table repeats run_cortical's rows
    t, _, _, result, _ = tables
    mine = t["measures"].set_index("channel")
    theirs = result["measures"].set_index("channel")
    for column in ("rms", "freq", "latencies_1", "amplitudes_1"):
        assert mine.loc[theirs.index, column].to_numpy() == pytest.approx(theirs[column].to_numpy(), nan_ok=True)


def test_the_made_up_erna_is_found(tables):
    m = tables[0]["measures"].set_index("channel")
    assert m.loc["lead1_c8-lead1_c1", "freq"] == pytest.approx(ERNA["freq_hz"], rel=0.05)
    assert np.isfinite(m.loc["lead1_c8-lead1_c1", "coastline"])


def test_files_in_mV_and_refused_runs_skipped(tables):
    t, folder, _, _, _ = tables
    assert list(t["skipped"]["reason"].str[:12]) == ["refused E117"]
    back = pd.read_csv(folder / "tables" / "cortical_erna_mV.csv")
    assert "units" not in back and len(back) == 21
    assert back["rms"].to_numpy() == pytest.approx(t["measures"]["rms"].to_numpy() * 1000)
    assert back["latencies_1"].to_numpy() == pytest.approx(t["measures"]["latencies_1"].to_numpy(), nan_ok=True)


def test_waveforms_and_ecog(tables):
    _, _, _, result, path = tables
    w = cortical.cortical_waveforms([path], channels=["lead1_c8-lead1_c1"])
    evoked = result["segments"]["M1"]["cleaned"]["dbs_bipolar"]["not_deartifacted"]["group3_3"]
    assert w["value_mV"].to_numpy() == pytest.approx(evoked.data[evoked.ch_names.index("lead1_c8-lead1_c1")] * 1000)
    assert w["time_ms"].to_numpy() == pytest.approx(evoked.times * 1000)
    e = cortical.cortical_measures([path], outputs=("ecog_bipolar",))["measures"]
    assert len(e) > 0 and set(e["output"]) == {"ecog_bipolar"} and not e["erna_pair"].any()


def test_no_run_and_a_run_twice(tables, tmp_path):
    _, _, _, _, path = tables
    t = cortical.write_tables([], tmp_path / "none")
    assert t["measures"].empty and (tmp_path / "none" / "cortical_erna_mV.csv").exists()
    with pytest.raises(ValueError, match="give each run once"):
        cortical.cortical_measures([path, path])


def test_a_refused_copy_gives_the_same_tables_whichever_name_sorts_first(tables, tmp_path):
    #the fixture's refused copy (refused.h5) sorts before its finished run (run.h5); here one sorts after
    _, _, _, _, path = tables
    before = path.parent / "refused.h5"
    after = tmp_path / "z_refused.h5"
    shutil.copy(before, after)
    first, second = cortical.cortical_measures([path, before]), cortical.cortical_measures([path, after])
    pd.testing.assert_frame_equal(first["measures"], second["measures"])
    assert len(second["skipped"]) == 1 and second["skipped"]["reason"].iloc[0].startswith("refused E117")


def _fake_block(left_out=""):
    times = np.arange(-2, 49.6, 1000 / 50000.0) / 1000
    good = np.sin(2 * np.pi * 250 * times) * 1e-4
    data = np.vstack([good, np.full_like(good, np.nan)])
    return {"block": {"study_id": "MOTIF1", "block": "run-1", "stage": "stage2", "stim_site": "M1",
                      "target1": "STN", "case_status": ""},
            "provenance": {"profile": "cortical", "settings": {"max_peaks": 8,
                                                               "measure_branches": ["not_deartifacted"]}},
            "status": "done", "code": "", "reason": "",
            "segments": {"M1": {"outputs": {"dbs_bipolar": {
                "deartifacted": {"status": "no template", "conditions": {}},
                "not_deartifacted": {"status": "ok", "conditions": {"group3_3": {
                    "times": times, "fs": 50000.0, "nave": 20, "channels": ["lead1_c6-lead1_c5", "lead1_c7-lead1_c6"],
                    "data": data, "left_out": ["", left_out]}}}}}}}}


def test_a_left_out_channel_keeps_its_row_and_a_missing_output_is_listed(monkeypatch):
    monkeypatch.setattr(cortical, "read_block", lambda path: _fake_block("contact 7 do-not-use"))
    t = cortical.cortical_measures(["x.h5"], outputs=("dbs_bipolar", "dbs_bipolar", "ecog_bipolar"))
    m = t["measures"].set_index("channel")
    assert len(m) == 2 #dbs_bipolar asked twice: measured once
    assert m.loc["lead1_c7-lead1_c6", "reason"] == "left out: contact 7 do-not-use"
    assert np.isnan(m.loc["lead1_c7-lead1_c6", "rms"]) and np.isfinite(m.loc["lead1_c6-lead1_c5", "rms"])
    assert m["fs"].eq(50000.0).all()
    s = t["skipped"]
    assert list(zip(s["output"], s["reason"])) == [("ecog_bipolar", "not in the block file")]
    w = cortical.cortical_waveforms(["x.h5"])
    assert set(w["channel"]) == {"lead1_c6-lead1_c5"}


def test_a_partial_run_says_why(monkeypatch):
    block = _fake_block()
    block["status"], block["reason"] = "partial", "no DBS bipolar probe average could be post-processed"
    block["segments"]["M1"]["outputs"]["dbs_bipolar"]["not_deartifacted"]["status"] = "too short"
    monkeypatch.setattr(cortical, "read_block", lambda path: block)
    t = cortical.cortical_measures(["x.h5"])
    assert t["measures"].empty
    assert set(t["skipped"]["reason"]) == {"not_deartifacted: too short",
                                           "partial: no DBS bipolar probe average could be post-processed"}
