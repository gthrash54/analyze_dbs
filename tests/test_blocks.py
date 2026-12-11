from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from analyze_dbs.blocks import BLOCK_FILE_VERSION, read_block


def _same(a, b):
    #deep equality for the readers' nested dicts of numpy arrays, lists and numbers (NaN equal to NaN)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _fake_result():
    #a run_block-shaped result with two conditions of different lengths, a NaN row and a branch that didn't run
    def evoked(n, tmin=-98 / 48828.125):
        data = np.arange(2 * n, dtype=float).reshape(2, n) * 1e-6
        return SimpleNamespace(ch_names=["lead1_c3-lead1_c2", "lead1_c4-lead1_c3"], data=data, tmin=tmin,
                               info={"sfreq": 48828.125}, nave=10)
    single, burst = evoked(300), evoked(120)
    single.data[1] = np.nan
    cleaned = {"not_deartifacted": {"single": single, "burst_1": burst}, "deartifacted": None,
               "status": {"deartifacted": "[E501] no refractory pair", "not_deartifacted": "ok"},
               "peaks": {"not_deartifacted": {"single": np.array([20.5, np.nan]), "burst_1": np.array([21.0, 19.5])}},
               "detrend": {"not_deartifacted": {"single": ["linear", None], "burst_1": ["none", "quadratic"]}},
               "left_out": {"not_deartifacted": {"single": {"lead1_c4-lead1_c3": "flat"}}}}
    return {"status": "partial", "code": None, "reason": "stim2 deartifacted: no refractory pair",
            "block": {"study_id": "synthetic", "block": "increment1_depth1", "stage": "stage1", "depth": "depth1",
                      "increment": 1, "stim_lead": "lead1", "lead_model": "boston_cartesia_8"},
            "segments": {"stim2": {"counts": {"dbs_bipolar": {"single": (10, 10), "burst_1": (3, 3)}},
                                   "saturated": {"single": (2, ["lead1_c3"])},
                                   "cleaned": {"dbs_bipolar": cleaned}}},
            "run": {"profile": "stage1", "crop_ms": 45.0, "input_file": "block.h5", "input_clean_version": 7,
                    "settings": '{"t0_ms": -2.0}', "warnings": "W104; W201 x3"}}


def test_both_readers_agree_on_a_file_preprocess_dbs_wrote(tmp_path):
    #the contract test: preprocess_dbs writes, both readers read, the answers are the same
    block_file = pytest.importorskip("preprocess_dbs.block_file")
    path = block_file.write_block(_fake_result(), tmp_path / "b.h5")
    ours, theirs = read_block(path), block_file.read_block(path)
    assert _same(ours, theirs)
    assert BLOCK_FILE_VERSION == block_file.BLOCK_FILE_VERSION
    seg = ours["segments"]["stim2"]
    assert seg["saturated"] == {"single": (2, ["lead1_c3"])}
    assert seg["outputs"]["dbs_bipolar"]["deartifacted"] == {"status": "[E501] no refractory pair", "conditions": {}}
    single = seg["outputs"]["dbs_bipolar"]["not_deartifacted"]["conditions"]["single"]
    assert single["data"].shape == (2, 300) and np.isnan(single["data"][1]).all()
    assert single["left_out"] == ["", "flat"] and single["detrend"] == ["linear", ""]
    assert single["times"][98] == pytest.approx(0.0) and ours["provenance"]["crop_ms"] == 45.0
    assert ours["provenance"]["settings"] == {"t0_ms": -2.0} and ours["block"]["lead_model"] == "boston_cartesia_8"
    assert ours["provenance"]["warnings"] == "W104; W201 x3" #the run's coded warnings, kept in the file


def test_reader_refuses_another_version(tmp_path):
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f.attrs["block_file_version"] = BLOCK_FILE_VERSION + 1
    with pytest.raises(ValueError, match="knows 2 only"):
        read_block(tmp_path / "b.h5")
    with pytest.raises(FileNotFoundError):
        read_block(tmp_path / "missing.h5")
