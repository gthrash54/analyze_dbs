# analyze_dbs

Measures and analyzes the Walker lab's intraoperative DBS evoked responses (ERNA). It starts from the post-processed
waveforms that [preprocess_dbs](https://github.com/gthrash54/preprocess_dbs) makes: time 0 at the artifact peak,
running by default to just before the next pulse (her current post-stimulus window; a 45 ms crop is an option).

Work in progress. It follows the lab's MATLAB code for the ERNA parameters (latencies, amplitudes, frequency, RMS,
coastline burst index, z-scoring), with the lab's known bugs fixed.

## Install

```
git clone https://github.com/gthrash54/analyze_dbs
cd analyze_dbs
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Crosstalk tables (UH stage 1)

From the block files `erna run` (preprocess_dbs) writes for the crosstalk blocks:

```python
from pathlib import Path
from analyze_dbs import crosstalk

paths = sorted(Path("out").rglob("*crosstalk*.h5"))
crosstalk.write_tables(paths, "tables/crosstalk")                         # crosstalk_erna_mV.csv, crosstalk_skipped.csv
crosstalk.write_tables(paths, "tables/crosstalk", baseline="own_voice")  # adds crosstalk_erna_z_own_voice.csv
waves = crosstalk.crosstalk_waveforms(paths, conditions=["single_1", "pp17_3"])  # one row per sample, in mV, for plots
```

One row per (block, condition, burst pulse, ERNA pair). `voices` says which voices fire (A = lead 1, B = lead 2) and
`lead_fires` whether the row's own lead's voice fires. z-scores need a `baseline`: `single_1`, `single_2`,
`single_5` or `own_voice` (single_1 for lead 1, single_2 for lead 2). Which one is a choice still open. The module
docstring (`analyze_dbs/crosstalk.py`) says what time 0 is for pairs and bursts, and which burst pulses have no
measures.

## Cortical-stimulation tables (MOTIF, DLPFC)

```python
from analyze_dbs import cortical

cortical.write_tables(paths, "tables/cortical")                                   # cortical_erna_mV.csv
cortical.cortical_measures(paths, outputs=("ecog_bipolar",))["measures"]          # the ECoG strip
waves = cortical.cortical_waveforms(paths, channels=["lead1_c8-lead1_c1"])        # mV, for plots
```

One row per (run, output, channel): the average of every triplet's third pulse, time 0 at its artifact peak. Every
DBS pair is measured (the lead isn't stimulated); `erna_pair` marks her 7. No z-scores: the baseline window isn't
chosen.
