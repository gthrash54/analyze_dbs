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
