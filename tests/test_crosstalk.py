"""The crosstalk measure table (analyze_dbs.crosstalk) on a made-up crosstalk block run through preprocess_dbs"""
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
    back = pd.read_csv(folder / "tables" / "crosstalk_measures.csv")
    assert len(back) == len(t["measures"])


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
