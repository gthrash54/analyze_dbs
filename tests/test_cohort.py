from pathlib import Path

import pandas as pd
import pytest

from analyze_dbs.cohort import count_summary, make_manifest, write_manifest


def _table():
    return pd.DataFrame([
        ("uh3001", "increment1_depth1", "stage1", "match"),
        ("uh3001", "increment2_depth3", "stage1", "conflict"), #run: the check, not the manifest, judges the status
        ("uh3001", "increment1_depth1_v2", "stage1", "match"), #a retake is its own block
        ("uh3001", "mer1_depth1", "stage1", "match"),
        ("uh3001", "stage2_lead1", "stage2", ""),
        ("uh3001", "increment1_depth2", "stage1", "match"), #no cleaned file
        ("uh3001", "increment1_depth1", "stage1", "match"), #listed twice
        ("ug3001", "increment1_depth1", "stage1", "match"),
        ("uh3002", "increment1_depth1", "", "match"),
        ("uh3002", "Increment1depth2", "stage1", "match"), #any case, no underscore: an increment block
        ("uh3002", "increment10_depth1", "stage1", "match"), #not increment 1 or 2
        ("uh3002", "increment1_backup", "stage1", "match"), #no depth
    ], columns=["study_id", "block", "stage", "status"])


def _clean(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return root


_FILES = ("uh3001/stage1/increment1_depth1.h5", "uh3001/stage1/increment2_depth3.h5",
          "uh3001/stage1/increment1_depth1_v2.h5", "uh3001/stage1/mer1_depth1.h5", "uh3001/stage2/stage2_lead1.h5",
          "ug3001/stage1/increment1_depth1.h5", "uh3002/stage1/Increment1depth2.h5",
          "uh3002/stage1/increment10_depth1.h5", "_reports/manifest_old.h5", "DLPFC100/_visit/1/run_a.h5",
          "uh3009/stage1/increment1_depth1.h5", "uh3009/stage2/LFP_POST.h5")


@pytest.fixture
def clean(tmp_path):
    return _clean(tmp_path / "clean", *_FILES)


def test_every_row_and_file_gets_a_disposition(clean):
    ledger = make_manifest(_table(), clean)
    table = ledger.iloc[:len(_table())]
    assert list(table["disposition"]) == ["run", "run", "run", "out of scope", "run", "no cleaned file",
                                          "duplicate row", "out of scope", "out of scope", "run", "out of scope",
                                          "out of scope"]
    reasons = list(table["reason"])
    assert reasons[3] == "not an increment block (mer)" and reasons[7] == "another cohort (ug)"
    assert reasons[8] == "stage 'blank' isn't stage1 or stage2"
    assert reasons[10] == reasons[11] == "not an increment block (increment)"
    #a path whenever the cleaned file exists: the out-of-scope MER and UG rows have one, the uncleaned increment10 too
    #only because its file exists; the missing, duplicate and file-less rows have none
    has_path = list(table["path"] != "")
    assert has_path == [True, True, True, True, True, False, False, True, False, True, True, False]
    #the files the table doesn't list, in path order: the other cohort (even under a "_" session folder) is out of
    #scope, the UH ones in scope are run, stage 1 and stage 2 alike; the run's own _reports folder isn't scanned
    files = ledger.iloc[len(_table()):]
    assert list(files["study_id"]) == ["DLPFC100", "uh3009", "uh3009"]
    assert list(files["disposition"]) == ["out of scope", "run", "run"]
    assert list(files["reason"]) == ["another cohort (DLPFC)", "no block-table row", "no block-table row"]
    assert all(Path(p).is_absolute() for p in ledger.loc[ledger["path"] != "", "path"])


def test_the_manifest_has_the_run_rows_once_each_sorted(clean, tmp_path):
    ledger = make_manifest(_table(), clean)
    out = tmp_path / "manifest.csv"
    assert write_manifest(ledger, out) == 7
    manifest = pd.read_csv(out, dtype=str)
    assert list(manifest.columns) == ["path", "study_id", "stage", "block"] and manifest["path"].is_unique
    assert list(manifest["path"]) == sorted(manifest["path"])
    assert sorted(Path(p).relative_to(clean.resolve()).as_posix() for p in manifest["path"]) == sorted([
        "uh3001/stage1/increment1_depth1.h5", "uh3001/stage1/increment2_depth3.h5",
        "uh3001/stage1/increment1_depth1_v2.h5", "uh3001/stage2/stage2_lead1.h5", "uh3002/stage1/Increment1depth2.h5",
        "uh3009/stage1/increment1_depth1.h5", "uh3009/stage2/LFP_POST.h5"])
    #the same inputs give the same rows in the same order, so a task number always means the same block
    write_manifest(make_manifest(_table(), clean), tmp_path / "manifest_again.csv")
    assert out.read_text() == (tmp_path / "manifest_again.csv").read_text()
    #a name .gitignore doesn't block is refused
    with pytest.raises(ValueError, match="manifest"):
        write_manifest(ledger, tmp_path / "release.csv")


def test_the_table_is_read_from_a_file_and_checked(clean, tmp_path):
    _table().to_csv(tmp_path / "blocks.csv", index=False)
    assert len(make_manifest(tmp_path / "blocks.csv", clean)) == 15
    with pytest.raises(ValueError, match="status"):
        make_manifest(_table().drop(columns="status"), clean)


def test_count_summary(clean):
    counts = count_summary(make_manifest(_table(), clean))
    run = counts[counts["disposition"] == "run"].set_index(["stage", "kind"])["rows"]
    #increment1: uh3001 depth1 and its retake, uh3002 Increment1depth2, uh3009's unlisted file
    assert run[("stage1", "increment1")] == 4 and run[("stage1", "increment2")] == 1
    #stage 2 whatever the name: stage2_lead1 and uh3009's LFP_POST
    assert run[("stage2", "stage2")] == 2
    assert counts["rows"].sum() == 15
