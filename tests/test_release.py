import numpy as np
import pandas as pd
import pytest

from analyze_dbs.release import final_tables, provenance, write_release
from test_merge import _result, _write

block_file = pytest.importorskip("preprocess_dbs.block_file")


@pytest.fixture
def merged_and_paths(tmp_path):
    from analyze_dbs.merge import merge_blocks
    paths = _write(tmp_path, _result("increment1_depth1", 1, seed=0), _result("increment1_depth2", 1, seed=3))
    return merge_blocks(paths), paths


def test_volts_become_mv_and_z_stays(merged_and_paths):
    merged, _ = merged_and_paths
    tables = final_tables(merged)
    m = merged["measures"]
    raw, z = m[m["units"] == "V"].reset_index(drop=True), m[m["units"] == "z"].reset_index(drop=True)
    np.testing.assert_allclose(tables["erna_mV"]["rms"], raw["rms"] * 1000)
    np.testing.assert_allclose(tables["erna_mV"]["amplitudes_1"], raw["amplitudes_1"] * 1000)
    np.testing.assert_allclose(tables["erna_mV"]["coastline"], raw["coastline"] * 1000)
    #latencies stay in ms; z rows aren't scaled
    np.testing.assert_allclose(tables["erna_mV"]["latencies_1"], raw["latencies_1"])
    np.testing.assert_allclose(tables["erna_z"]["amplitudes_1"], z["amplitudes_1"])
    np.testing.assert_allclose(tables["baselines_mV"]["ruler"], merged["baselines"]["ruler"] * 1000)
    assert "units" not in tables["erna_mV"] and len(tables["erna_mV"]) == len(tables["erna_z"]) == len(m) // 2
    #no row is dropped for blank peak columns
    assert tables["erna_mV"]["latencies_8"].isna().any()
    with pytest.raises(ValueError, match="unknown units"):
        final_tables({**merged, "measures": m.assign(units="mV")})


def test_a_rebuild_is_byte_identical(merged_and_paths, tmp_path):
    merged, paths = merged_and_paths
    first = write_release(final_tables(merged), tmp_path / "one", provenance(paths))
    #the same numbers in another row order, from paths in another order
    shuffled = {k: (v.sample(frac=1, random_state=1) if isinstance(v, pd.DataFrame) else v) for k, v in merged.items()}
    second = write_release(final_tables(shuffled), tmp_path / "two", provenance(list(reversed(paths))))
    assert [p.name for p in first] == [p.name for p in second]
    for a, b in zip(first, second):
        assert a.read_bytes() == b.read_bytes(), a.name
    text = (tmp_path / "one" / "erna_mV.csv").read_text()
    assert ",nan" not in text.lower() and ",," in text #NaN is an empty cell
    info = provenance(paths)
    assert [b["block"] for b in info["blocks"]] == ["increment1_depth1", "increment1_depth2"]
    assert all("/" not in b["block_file"] for b in info["blocks"])


def test_a_release_names_no_folder_and_documents_its_columns(merged_and_paths, tmp_path):
    merged, paths = merged_and_paths
    tables = final_tables(merged)
    tables["skipped"] = pd.DataFrame([{"path": "/home/x/out/uh9001/stage1/b.h5", "study_id": "uh9001", "block": "b",
                                       "stim_contact": "", "branch": "",
                                       "reason": "refused E112: /home/x/in/b.h5 isn't a cleaned file"}])
    write_release(tables, tmp_path / "rel", provenance(paths))
    skipped = (tmp_path / "rel" / "skipped.csv").read_text()
    assert "/home" not in skipped and "b.h5" in skipped
    columns = pd.read_csv(tmp_path / "rel" / "columns.csv", keep_default_na=False)
    units = columns.set_index(["table", "column"])["units"]
    assert units[("erna_mV", "amplitudes_1")] == "mV" and units[("erna_z", "amplitudes_1")] == "z"
    assert units[("erna_mV", "latencies_3")] == "ms" and units[("baselines_mV", "ruler")] == "mV"
    meaning = columns.set_index(["table", "column"])["meaning"]
    assert meaning[("erna_mV", "retake")].startswith("the take's mark") and meaning[("erna_z", "retake")]
    info = provenance(paths)
    assert info["release_format"] == 3 and info["merge"]["output"] == "dbs_bipolar"
    assert all(len(b["sha256"]) == 64 and b["settings"]["max_peaks"] == 8 for b in info["blocks"])
    assert set(info["analysis"]) == {"version", "commit", "dirty"}


def test_a_merge_with_nothing_merged_still_releases_its_skipped_list(tmp_path):
    from analyze_dbs.merge import merge_blocks
    merged = merge_blocks(_write(tmp_path, _result("increment1_depth1", 1, status="refused")))
    tables = final_tables(merged)
    assert tables["erna_mV"].empty and len(tables["skipped"]) == 1
    write_release(tables, tmp_path / "rel", {"release_format": 1})


def test_a_block_given_twice_is_refused(merged_and_paths):
    from analyze_dbs.merge import merge_blocks
    _, paths = merged_and_paths
    with pytest.raises(ValueError, match="merge each block once"):
        merge_blocks([paths[0], paths[0]])


def test_analysis_version_falls_back_to_the_checkout(monkeypatch):
    #not installed (the lab machines run the checkout): the version comes from pyproject.toml
    import importlib.metadata as metadata
    import re
    from pathlib import Path
    from analyze_dbs import release

    def missing(name):
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(metadata, "version", missing)
    text = (Path(release.__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert release._analysis_code()["version"] == re.search(r'^version = "([^"]+)"', text, re.M).group(1)


@pytest.mark.parametrize("no_tomllib", [False, True])
def test_checkout_version_reads_only_its_own_project(tmp_path, monkeypatch, no_tomllib):
    #the checkout wins over installed metadata (an old install must not mask a bump); another project's file, a
    #missing file or unreadable bytes give None; the Python 3.10 regex path reads the same answers
    import sys
    from importlib import metadata
    from analyze_dbs import release as module
    if no_tomllib:
        monkeypatch.setitem(sys.modules, "tomllib", None)
    toml = tmp_path / "pyproject.toml"
    toml.write_text("[build-system]\nrequires = ['x']\n\n[project]  # here\nname = 'analyze_dbs'\nversion = '3.4.5'\n"
                    "\n  [tool.other]\nversion = \"9.9.9\"\n")
    assert module._checkout_version(toml) == "3.4.5"
    toml.write_text("[project]\nname = \"other\"\nversion = \"1.0\"\n")
    assert module._checkout_version(toml) is None
    assert module._checkout_version(tmp_path / "missing.toml") is None
    toml.write_bytes(b"\xff\xfe[project]")
    assert module._checkout_version(toml) is None
    monkeypatch.setattr(metadata, "version", lambda name: "0.0.1") #a stale install
    assert module._analysis_code()["version"] != "0.0.1"
