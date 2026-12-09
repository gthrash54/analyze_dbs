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


def _block_file(path, status, code="", reason="", input_file=None):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs.update(status=status, code=code, reason=reason, input_file=input_file or path.name)
    return str(path)


def _report(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["input", "output", "status", "code", "reason", "seconds"]).to_csv(folder / name,
                                                                                                    index=False)


def test_collect_reports_gives_every_manifest_row_a_state(tmp_path):
    import os
    from analyze_dbs.cohort import _report_tag, collect_reports, write_retry_manifest
    out = tmp_path / "out"
    manifest = tmp_path / "manifest_run.csv"
    names = ["a", "b", "c", "d", "e"]
    pd.DataFrame({"path": [f"/in/{n}.h5" for n in names], "study_id": "uh9001", "stage": "stage1",
                  "block": names}).to_csv(manifest, index=False)
    tag = _report_tag(manifest)
    blocks = {n: out / "uh9001" / "stage1" / f"{n}.h5" for n in names}
    _block_file(blocks["a"], "done")
    _block_file(blocks["e"], "done", input_file="other.h5") #another input's file at e's output
    _block_file(blocks["b"], "refused", "E107", "case status conflict")
    _block_file(blocks["c"], "partial", "E501", "no refractory pair") #an earlier run's file, then a crash
    reports = out / "_reports"
    _report(reports, f"erna_manifest_run_{tag}_chunk1_task0.csv",
            [("/in/a.h5", str(blocks["a"]), "done", "", "", 1), ("/in/b.h5", str(blocks["b"]), "refused", "E107",
                                                                 "case status conflict", 1),
             ("/in/c.h5", str(blocks["c"]), "partial", "E501", "", 1), ("/in/d.h5", str(blocks["d"]), "done", "", "", 1)])
    later = reports / f"erna_manifest_run_{tag}_chunk1_task1.csv"
    _report(reports, later.name, [("/in/c.h5", str(blocks["c"]), "crashed", "KeyError", "period_ms (x.py:1)", 0)])
    os.utime(later, (later.stat().st_mtime + 10,) * 2) #the later attempt
    #a report of another manifest doesn't count
    _report(reports, "erna_manifest_run_00000000_chunk1_task0.csv", [("/in/e.h5", "", "crashed", "X", "", 0)])
    got = collect_reports(manifest, out)
    assert list(got["state"]) == ["done", "refused", "crashed", "no block file", "not run"]
    assert got.loc[1, "code"] == "E107" and got.loc[2, "reason"] == "period_ms (x.py:1)"
    assert got.loc[2, "report"] == later.name
    #the retry manifest holds c (crashed), d (no block file) and e (not run)
    retry = tmp_path / "manifest_retry.csv"
    assert write_retry_manifest(got, retry) == 3
    assert list(pd.read_csv(retry)["block"]) == ["c", "d", "e"]
    #the retry ran: c is done now, e wrote another input's file. Its report counts once the retry is passed in
    _block_file(blocks["c"], "done", input_file="c.h5")
    retry_report = reports / f"erna_manifest_retry_{_report_tag(retry)}_chunk1_task0.csv"
    _report(reports, retry_report.name, [("/in/c.h5", "uh9001/stage1/c.h5", "done", "", "", 1),
                                         ("/in/e.h5", str(blocks["e"]), "done", "", "", 1)])
    os.utime(retry_report, (later.stat().st_mtime + 20,) * 2)
    assert collect_reports(manifest, out).loc[2, "state"] == "crashed" #without the retry: its report isn't read
    again = collect_reports(manifest, out, retries=[retry])
    #c's relative output (an older report) is found under out; e's file was written from another input
    assert list(again["state"]) == ["done", "refused", "done", "no block file", "no block file"]
    assert "other.h5" in again.loc[4, "reason"]


def test_collisions_are_not_retried(tmp_path):
    from analyze_dbs.cohort import write_retry_manifest
    collected = pd.DataFrame({"path": ["/in/a.h5", "/in/a.h5", "/in/b.h5"], "study_id": "uh9001", "stage": "stage1",
                              "block": ["a", "a", "b"], "state": ["crashed", "crashed", "crashed"],
                              "code": ["KeyError", "KeyError", "OutputCollision"], "reason": "", "output": "",
                              "report": ""})
    assert write_retry_manifest(collected, tmp_path / "manifest_retry.csv") == 1


def test_qc_report_counts_what_the_block_file_flags(tmp_path):
    from analyze_dbs.cohort import qc_report
    from test_blocks import _fake_result
    block_file = pytest.importorskip("preprocess_dbs.block_file")
    result = _fake_result()
    result["segments"]["stim2"]["counts"]["dbs_bipolar"] = {"single": (10, 9), "burst_1": (3, 3)}
    done = block_file.write_block(result, tmp_path / "a.h5")
    refused = block_file.write_block({**_fake_result(), "status": "refused", "code": "E107"}, tmp_path / "b.h5")
    q = qc_report([refused, done])
    assert list(q["status"]) == ["partial", "partial", "refused"] #by file: a.h5 then b.h5
    rows = q[q["status"] == "partial"].set_index("branch")
    nd = rows.loc["not_deartifacted"]
    assert (nd["branch_status"], nd["conditions"], nd["segment_short_conditions"],
            nd["segment_epochs_saturated"]) == ("ok", 2, 1, 2)
    assert (nd["channels_left_out"], nd["detrend_linear"], nd["detrend_quadratic"], nd["detrend_none"]) == (1, 1, 1, 1)
    assert rows.loc["deartifacted", "branch_status"] == "[E501] no refractory pair"
    assert rows.loc["deartifacted", "conditions"] == 0
    assert q[q["status"] == "refused"]["stim_contact"].isna().all()
    assert list(q["block_file"]) == ["a.h5", "a.h5", "b.h5"]
