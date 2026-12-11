"""The table functions read one block file at a time: the stage 2 block files are several GB together."""
import gc
import weakref

import pytest

from analyze_dbs import cortical, crosstalk, stage2


class _Block(dict):
    """A block as read_block returns it, as a dict that can be watched (a plain dict takes no weak reference)"""


@pytest.mark.parametrize("module, profile, table", [
    (crosstalk, "crosstalk", crosstalk.crosstalk_waveforms), (crosstalk, "crosstalk", crosstalk.crosstalk_measures),
    (cortical, "cortical", cortical.cortical_waveforms), (cortical, "cortical", cortical.cortical_measures),
    (stage2, "stage2", stage2.stage2_waveforms), (stage2, "stage2", stage2.stage2_index)])
@pytest.mark.parametrize("kinds", ["aaaaa", "apara"]) #a: a file of this profile, p: another profile's, r: refused
def test_the_files_before_are_let_go(module, profile, table, kinds, monkeypatch):
    held_at_each_read, made = [], []

    def read(path):
        gc.collect()
        held_at_each_read.append(sum(ref() is not None for ref in made))
        kind = kinds[len(made)]
        block = _Block(status="refused" if kind == "r" else "done", code="E107" if kind == "r" else "", reason="",
                       block={"study_id": "uh9001", "block": str(path)}, segments={},
                       provenance={"profile": "another" if kind == "p" else profile, "settings": {"max_peaks": 8}})
        made.append(weakref.ref(block))
        return block
    monkeypatch.setattr(module, "read_block", read)
    table([f"{i}.h5" for i in range(len(kinds))])
    #while a file is read, at most the block the caller last got is still held, also after a file that was passed
    #over. Before, every file read so far was held (0, 1, 2, 3, 4)
    assert len(held_at_each_read) == len(kinds) and max(held_at_each_read) <= 1
