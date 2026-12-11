"""
Reads the block files preprocess_dbs writes, one per block (its block_file module holds the layout, version 2).

This is analyze_dbs's own copy of preprocess_dbs.block_file.read_block, so neither package imports the other for
files. tests/test_blocks.py checks that both readers give the same answer on a file preprocess_dbs wrote (the contract
test); a layout change bumps BLOCK_FILE_VERSION in both, and this reader refuses a version it doesn't know.
"""
import json
import math
from pathlib import Path

import h5py
import numpy as np

#the block file layout version this reader knows (preprocess_dbs.block_file.BLOCK_FILE_VERSION)
BLOCK_FILE_VERSION = 2


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _texts_back(dataset) -> list:
    return [_text(v) for v in dataset[:]]


def read_block(path) -> dict:
    """
    Reads a block file preprocess_dbs wrote (preprocess_dbs.block_file.write_block; layout in that module's docstring)
    Input: path: a block file
    Returns: {
        "version": 2, "status", "code" ("" when none), "reason",
        "provenance": {pipeline, pipeline_version, commit, release, config_hash, profile, settings (dict),
                       crop_ms (None = her current rule),
                       input_file, input_clean_version, warnings (the coded warnings of the run, e.g. "W104; W201 x3";
                       "" when none or for a file written before they were kept)},
        "block": {study_id, block, stage, depth, increment, stim_lead, lead_model} (the ones written),
        "segments": {stim: {"counts": {output: {condition: (labelled, averaged)}},
                            "saturated": {condition: (epochs, [channels])},
                            "outputs": {output: {branch: {"status": str,
                                                          "conditions": {condition: {"data", "channels", "times",
                                                                                     "tmin", "fs", "nave", "peaks",
                                                                                     "detrend", "left_out"}}}}}}}
    }
    "times" is tmin + sample / fs, in s. Every array is numpy; nothing needs MNE
    Raises FileNotFoundError for a missing file, ValueError for a file whose block_file_version isn't
        BLOCK_FILE_VERSION (or that has none: not a block file)
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no block file at {path}")
    with h5py.File(path, "r") as f:
        version = f.attrs.get("block_file_version")
        #exactly the integer this reader knows (1.9 isn't 1)
        if version is None or float(version) != BLOCK_FILE_VERSION:
            raise ValueError(f"{path.name} has block_file_version {version!r}; this reader knows "
                             f"{BLOCK_FILE_VERSION} only")
        a = f.attrs
        crop = float(a["crop_ms"])
        out = {"version": int(version), "status": _text(a["status"]), "code": _text(a["code"]),
               "reason": _text(a["reason"]),
               "provenance": {"pipeline": _text(a["pipeline"]), "pipeline_version": _text(a["pipeline_version"]),
                              "commit": _text(a["commit"]), "release": _text(a["release"]),
                              "config_hash": _text(a["config_hash"]),
                              "profile": _text(a["profile"]), "settings": json.loads(_text(a["settings"])),
                              "crop_ms": None if math.isnan(crop) else crop, "input_file": _text(a["input_file"]),
                              "input_clean_version": int(a["input_clean_version"]),
                              "warnings": _text(a.get("warnings", ""))},
               "block": {k: (int(v) if k == "increment" else _text(v)) for k, v in f["block"].attrs.items()},
               "segments": {}}
        for seg_name, g in f["segments"].items():
            seg = {"counts": {}, "saturated": {}, "outputs": {}}
            for output, c in g["counts"].items():
                seg["counts"][output] = {n: (int(lab), int(avg)) for n, lab, avg in
                                         zip(_texts_back(c["condition"]), c["labelled"][:], c["averaged"][:])}
            s = g["saturated"]
            seg["saturated"] = {n: (int(e), [x for x in ch.split(";") if x]) for n, e, ch in
                                zip(_texts_back(s["condition"]), s["epochs"][:], _texts_back(s["channels"]))}
            for output in g:
                if output in ("counts", "saturated"):
                    continue
                seg["outputs"][output] = {}
                for branch, b in g[output].items():
                    conditions = {}
                    for condition, cg in b.items():
                        data = cg["data"][:]
                        tmin, fs = float(cg.attrs["tmin"]), float(cg.attrs["fs"])
                        conditions[condition] = {
                            "data": data, "channels": _texts_back(cg["channels"]),
                            "times": tmin + np.arange(data.shape[1]) / fs, "tmin": tmin, "fs": fs,
                            "nave": int(cg.attrs["nave"]), "peaks": cg["peaks"][:],
                            "detrend": _texts_back(cg["detrend"]), "left_out": _texts_back(cg["left_out"])}
                    seg["outputs"][output][branch] = {"status": _text(b.attrs["status"]), "conditions": conditions}
            out["segments"][seg_name] = seg
    return out
