# analyze_dbs

Measures and analyzes the Walker lab's intraoperative DBS evoked responses (ERNA). It starts from the post-processed
waveforms that [preprocess_dbs](https://github.com/gthrash54/preprocess_dbs) makes. For stage 1 (TDT), time 0 is at
the artifact peak and each waveform runs by default to just before the next pulse (her current post-stimulus window;
a 45 ms crop is an option). Stage 2 timing is described in its section below.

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

## Stage 2 tables (UH BrainVision)

```python
from pathlib import Path
from analyze_dbs import stage2

paths = sorted(Path("out").rglob("*.h5"))                 # block files of other profiles are skipped
stage2.write_tables(paths, "tables/stage2")             # stage2_index.csv, stage2_skipped.csv
waves = stage2.stage2_waveforms(paths, branch="deartifacted", conditions=["single"],
                                channels=["lead1_c3-lead1_c4"])  # mV, for plots
```

`stage2_index` has one row per stored average: study, block, stimulated lead, run (`stim`: `stim<contact>`, or
`stim<contact>_run<k>` when a contact repeats), output (DBS bipolar or common average), branch (`not_deartifacted` or
`deartifacted`) and its status, condition, number of epochs (`nave`), `n_samples`, `fs`, channels and the channels
left out. Time 0 is the pulse marker (her TTL), 1 ms after the epoch start; a pair's not-de-artifacted waveform is
timed from its first pulse, and its de-artifacted one is the test pulse's response after template alignment (the
module docstring has the details). Rest starts at 0 on its first kept sample. No measures or z-scores yet: the stage 2
measure window and z baseline aren't chosen.

## Waveform tables for plots

Each kind of recording has a function that gives its averaged waveforms as one long table, one row per sample, in mV:
`merge.increment_waveforms` (UH stage 1 increment blocks: her ERNA pairs, read as `merge_blocks` reads them),
`crosstalk.crosstalk_waveforms`, `cortical.cortical_waveforms` and `stage2.stage2_waveforms`.

```python
from analyze_dbs.merge import increment_waveforms

waves = increment_waveforms(paths, conditions=["single", "burst_10"], stims=["stim3"])  # de-artifacted by default
```

Pick what is needed in the call (each function's docstring lists what it can pick by: conditions, channels, stim
contacts, branch or outputs). All the waveforms of one increment block together are millions of rows, and a cohort
does not fit in memory as one table. The functions read one block file at a time. A stimulation waveform starts
before its pulse and holds what is left of the artifact, which can be far larger than the ERNA, so a plot needs its
own time window and y limits.

## Figures

`analyze_dbs.plots` draws the waveform tables with matplotlib. matplotlib is an optional extra, and nothing else in
the toolbox imports the module, so the cluster jobs run without it:

```
pip install -e ".[plots]"
```

```python
from pathlib import Path
from analyze_dbs import crosstalk, plots

paths = sorted(Path("out").rglob("*crosstalk*.h5"))
waves = crosstalk.crosstalk_waveforms(paths, conditions=["single_1", "single_2", "single_5"])
fig = plots.crosstalk_grid(waves[waves["study_id"] == "uh3021"])  # one block of one patient
fig.savefig("uh3021_singles.png", dpi=200)
```

`crosstalk_grid` has a row per recording lead and a column per condition, with the lead's ERNA pairs overlaid in each
panel. A column's title says who fires, a pair's gap, a burst's pulse, and how many pulses were averaged.
`draw_waveforms(ax, data, by=...)` draws one such panel on any axes: a line per channel, or per condition with
`by="condition"`.

- Limits. The y limits come from the measure window, 3 to 20 ms after a pulse, so an artifact's peak never sets
  them and the artifact runs off the panel. A tail that is still decaying 3 ms after its pulse is inside the
  window and can set them, as it can move the measures. By default a lead's panels share their limits, so sizes
  compare along a row. `sharey="none"` gives each panel its own, and `ylim=` sets them by hand.
  `plots.response_limit` is the number behind them.
- Pairs. Both pulses stay in a pair's waveform. `crosstalk_grid` marks the second at its programmed gap and
  leaves the samples from 1 ms before each pulse to 3 ms after it out of the y limits. `draw_waveforms` does
  that only for the pulses it is told about: pass `pulses_ms=(0, crosstalk.pair_gap_ms(condition))` for a pair,
  or the second artifact sets the limits.
- Bursts. A burst waveform is one pulse's, with time 0 at that pulse. Pick one pulse first. Where the leads take
  turns (`_3`, `_4`), the title says whose pulse it is.
- One line is one trace. Rows of two patients, conditions or burst pulses under one line are refused, not joined
  or averaged. Every column is read as a label of the trace, except the ones named `time...` or `value...`.
- Names are checked. A condition that isn't one of the protocol's is refused, not given a title.
- Nothing is changed for the figure: no baseline is subtracted, nothing is filtered, and the artifact stays in.

One patient's waveforms, one channel at a time (the look of the crosstalk atlas):

```python
path = Path("out/uh3012/stage1/crosstalk.h5")
waves = crosstalk.crosstalk_waveforms([path])   # every condition of one block: 1.8 million rows
clocks = crosstalk.crosstalk_clocks([path])     # the sample each waveform was lined up on
fig = plots.crosstalk_singles_page(waves)
fig = plots.crosstalk_pairs_page(waves, "c6-c5", clocks)
fig = plots.crosstalk_burst_lf_page(waves, "c6-c5", clocks)
fig = plots.crosstalk_burst_hf_page(waves, "c6-c5")
fig.savefig("uh3012_burst_hf_6-5.png", dpi=130)
```

`crosstalk_singles_page` has a row per channel and a column per single. The other three are one channel each, with
a row of panels per recording lead and a column per variant (who fires). `crosstalk_pairs_page` stacks the gaps
from shortest to longest under the single pulse. `crosstalk_burst_lf_page` stacks the 10 cycles of a 43 Hz burst,
with a strip under each panel for what follows the last pulse. `crosstalk_burst_hf_page` joins the pulses of a
130 Hz burst in the order they were given, with time 0 at the last pulse.

- Each trace is hidden from 1 ms before a pulse to 2.5 ms after it (`plots.hide_pulses`). The artifact is hidden,
  not removed, and nothing else is done to the data.
- On a pairs page blue is the pair and gray is the second voice's single pulse, alone, moved to where the second
  pulse lands. Nothing is subtracted. After the second pulse, blue still carries the tail of the first response.
- Each channel has its own clock. A waveform's time 0 is that channel's artifact peak in the single of the voice
  that fires first, so waveforms that start with different voices can sit a few samples apart in one channel (up
  to 0.2 ms on her ERNA pairs of the 8 standard blocks). `crosstalk.crosstalk_clocks` gives where each waveform was
  lined up, and the pairs page uses it to put the gray single and the tick on the second pulse. Only the
  difference between two clocks of one channel means anything.
- Stacked traces share one step per recording lead, 2.2 times the typical size of what the lead's five panels show
  in blue (`plots.typical_size`), with a scale bar. A trace may run into the rows next to it. It is cut only where
  it is more than two rows from its own zero line, and the small print then says how many traces were cut.
  `plots.draw_stack` draws one such panel from any rows.
- A page takes the table of one block of one patient. Other conditions and channels in it are passed over, and a
  second block anywhere in it is refused. A waveform the block doesn't have leaves its place empty, and a panel
  with nothing to draw says "no waveform".
- On a burst page gray is the single of the voice that fired the pulse, alone. Where the leads take turns, a cycle
  of a 43 Hz burst is one pulse of each voice, the second put on the first one's clock, and a row stops where the
  next cycle's waveform starts. A 130 Hz burst that takes turns shows its last pulse only: the block files hold no
  other, and the panel says so. Its gray marks are the earlier pulses at their programmed times.
- On the burst pages `hide_ms` has to fit between where a pulse's waveform starts (2 ms before the pulse) and
  where the next one's does. The limits of a strip or a 130 Hz panel are set by the blue traces only.

Measures across patients:

```python
import pandas as pd

m = pd.read_csv("out/_tables/crosstalk/crosstalk_erna_mV.csv")
singles = m[m["condition"].isin(["single_1", "single_2", "single_5"])]
fig = plots.crosstalk_measure_grid(singles, "rms", ylabel="RMS (mV)")
```

`crosstalk_measure_grid` has a row per recording lead and a column per ERNA pair. In each panel every patient's
value is joined by a line across the conditions, with the mean of the patients on top. `draw_patient_lines(ax,
data, x, y)` draws one such panel from any table with one row per patient and value of `x`.

- Nothing is combined. Each pair is its own panel, and two rows for one patient at one condition are refused
  (two tables stacked, or several pulses of a burst). Every patient counts once in a mean.
- A missing value is a gap, never a zero. The mean is then over the patients that have a value, and the panel
  says how many: the number is under the point, in a row named `n`. Where that count changes from one condition to
  the next, the mean's slope also carries the change in who is counted, and can point the other way from the
  patients that have both. Read the patients' lines there.
- A pair's measures are read 3 to 20 ms after the first pulse, where the second pulse's artifact sits for most
  gaps. A pair's value in this figure is not a response size.
- A burst is one pulse of it, and every row needs its pulse number: where the leads take turns the number says
  whose pulse it is.
- The leads are named by their targets only when every patient's agree. Otherwise they go by number.
- `colors={"uh3015": "red"}` picks one patient out and leaves the others gray.

Increment figures:

```python
from pathlib import Path

from analyze_dbs import merge

paths = sorted(Path("out/uh3021/stage1").glob("increment1_*.h5"))
waves = merge.increment_waveforms(paths, conditions="single")
fig = plots.increment_grid(waves[waves["lead"] == "lead1"])  # one patient, increment and recording lead

m = pd.read_csv("out/_tables/increment/erna_mV.csv", low_memory=False)
m = m[(m["condition"] == "single") & (m["branch"] == "deartifacted") & (m["increment"] == 1)]
m = m[(m["lead"] == "lead1") & (m["target"] == "stn")]  # one recording lead, and here one target
fig = plots.increment_measure_grid(m, "rms", ylabel="RMS (mV)")
```

`increment_grid` has a row per depth and a column per ERNA pair, with a line per stimulating contact.
`increment_measure_grid` has a row per stimulating contact and a column per pair, with the depths along x, a line
per patient and the mean of the patients on top.

- A figure draws one increment, one recording lead, one branch and one condition, and `increment_grid` one
  patient. A table that holds two is refused, and the message names what to pick from.
- On the lead that stimulates, a pair of the lower ring is recorded only while the contact that is not in it
  stimulates. Its column has one line, and in the measure grid its other panels say "no values".
- A depth is often spread over two blocks that hold different stimulating contacts. Both are drawn. In
  `increment_grid` the row says what a block's name adds to its depth: `depth 5 (v2)`, or `v2: contact 4` when
  only that contact comes from `increment2_depth5_v2`.
- Two blocks with the same contact at one depth are two takes of it. Both figures refuse them, and the message
  names the blocks: pick one first. The measure grid can only see this when the table has its `block` column.
- A depth's number is the label in the block's name and nothing more. It is not a count of stops, the tables do
  not say where a depth is, and depths are not matched across patients by anatomy.
- Time 0 is where preprocess_dbs lined the waveform up, at the artifact peak it found. In the de-artifacted branch
  every condition is cut at its single's peak, so a condition that was lined up on another feature of the artifact
  is not exactly at 0. preprocess_dbs warns of that in the block's file.
- A pair's waveform (`paired_<gap>_1`) has one pulse in it, at time 0. In both branches preprocess_dbs takes the
  single off the pair and moves the pair back by its gap, so the waveform is its estimate of what the second pulse
  did. The gap in the name is not a time in the waveform.
- A pair's panels share their y limits down the depths by default (`sharey="column"`). The limits are read 3 to 20
  ms after the pulse, so a tail of the artifact that is still decaying at 3 ms can set them.
- In the measure grid a stimulating contact's panels share their y axis. One patient with very large values
  flattens every other line. To look without that patient, cut the table down first and say so in the `title`.
- In the measure grid a small gray number under a point says how many patients have a value there, in a row that
  starts with `n`. A depth with no number has every patient of the figure.
- A title that is wider than its figure is broken into lines, so a figure of one pair still says what it shows.
  A title that would run into the legend beside the panels is centered on the room left of the legend, and its
  lines are shortened until the widest fits.

Stage 2 figures:

```python
from analyze_dbs import stage2

path = Path("out/uh3004/stage2/dbs1_3.h5")
waves = stage2.stage2_waveforms([path], conditions=["single"], stims=["stim3"])  # one run
fig = plots.stage2_lead_grid(waves[waves["channel"].str.startswith("lead1_")])   # on one lead

burst = [f"burstNoProbe_{k}" for k in range(1, 11)]
waves = stage2.stage2_waveforms([path], conditions=burst, stims=["stim3"])
fig = plots.stage2_lead_grid(waves[waves["channel"].str.startswith("lead2_")], xlim=(-1, 7.5))
```

`stage2_lead_grid` lays one lead's 12 stage 2 pairs out as the lead: contact 8 at the top, contact 1 at the
bottom, a panel per pair and a line per condition.

- The five rows are the groups of Sarah's stage 2 figures (`dbsrow` in her dashboard code): 8 and the dorsal
  ring, the dorsal ring's pairs, the pairs from one ring to the other, the ventral ring's pairs, 1 and the ventral
  ring. A pair is in the same spot in every figure.
- A figure draws one patient, block, run (`stim`), branch and one lead's channels. A table that holds two is
  refused, and the message names what to pick from.
- On the lead that stimulates, a pair with the stimulating contact in it has no waveform, and its place is empty:
  7 of the 12 pairs are left. The lead that does not stimulate has all 12.
- Two differences from her layout. Hers drops the row that is empty for the stimulating contact, so a pair moves
  from one contact's figure to the next. Here the five rows stay. And hers has no place for `c567-c234`, the pair
  of the two whole rings. Here it is at the end of the dorsal to ventral row, in a fourth column that is there
  only when the table holds that pair.
- By default the panels share one y limit, so sizes compare over the lead. `sharey="none"` gives each panel its
  own, so every shape shows and sizes do not compare.
- The limits come from each waveform's own response: from 3 ms after its first pulse to 20 ms after its last,
  over the part the figure shows, with its own pulses left out. Narrow `xlim` and the limits follow.
- A pulse of a burst is cut where the next pulse comes, at 7.7 ms, and its last samples already hold the start of
  that pulse. A waveform that stops inside the response window has its last 1 ms left out of the limits. Draw
  the burst to 7.5 ms, as her figures do, and the start of the next pulse is off the figure too.
- The window shown runs from 1 ms before the pulse to 25 ms after the last pulse marked.
- Time 0 is where preprocess_dbs has the waveform's own pulse. Not de-artifacted, a pair (`pair_isi<gap>`) starts
  at its conditioning pulse and holds both pulses: the test pulse is marked at the gap its name gives.
  De-artifacted, a pair's waveform is its test pulse's, with one pulse at time 0. Lining a waveform up with the
  artifact's template can have moved it by a sample or two (0.02 to 0.04 ms), so there time 0 is nominal.
- More than 8 conditions are drawn in one hue from light to dark, in the order they are named and numbered
  (`burstNoProbe_1` lightest). A long legend takes more columns, and the figure grows wider for them.
- `rest` has no pulse and goes in a figure of its own, over its whole length. Its title does not say that a
  contact stimulates, and its limits are from the largest value shown.
- Nothing is averaged or combined: every line is one waveform of the table.
- A protocol with no single pulse has no `single` to draw. preprocess_dbs makes its de-artifacted branch only
  where a stand-in for the single is set (uh3002 uses `probe_19`, as her code does). Without one, draw the other
  conditions from `branch="not_deartifacted"`.

Stage 2 heatmaps:

```python
waves = stage2.stage2_waveforms([path], stims=["stim3"])                # one run, every condition
lead2 = waves[waves["channel"].str.startswith("lead2_")]                # on one lead
fig = plots.stage2_lead_heatmap(lead2[lead2["condition"].str.startswith("probe_")])
fig = plots.stage2_lead_heatmap(lead2[lead2["condition"].str.startswith("pair_isi")])
```

`stage2_lead_heatmap` draws the same lead layout with a heatmap in every panel: a row of color per condition and
time along the panel. It is for conditions that come in an order: the 19 probes after a burst, the pulse gaps of
the pairs, the ten pulses of a burst. `draw_heatmap` draws one such panel on any axes. It is the plain
drawing step: it orders rows by name and number as the lead figure does, but it marks no test pulse and refuses
no condition by itself. Give a pair that still holds both pulses its test pulse in `row_pulses_ms`, or its second
artifact sets the color limits. The points below are the lead figure's.

- The rows go from the bottom up in the order the conditions are named and numbered: probe 1 at the bottom, the
  shortest pulse gap at the bottom. The title says which condition is at the bottom and which at the top. Rows of
  one numbered kind are named by their numbers (5 for `pair_isi5`), and at most 8 rows are named.
- The rows are evenly spaced whatever their numbers, as in her rasters. The pulse gaps are not evenly spaced, so a
  slope across the rows is not a rate.
- The colors are signed: blue under zero, red over it, white at zero. `cmap=` takes any other colormap.
- The values are mV as stored, with no filter and no z-score. Sarah's probe raster colors a z-score of the filtered
  waveform, taken over all the channels, probes and times of one stimulating contact, in two panels with a z
  each (early, and late shown to 40 ms). Her pair raster colors mV of the test pulse at the therapeutic amplitude,
  for the gaps over 0.4 ms, to 30 ms. Both smooth between the cells. Which z to
  use is not decided, so none is drawn here.
- The color limits are the same either side of zero and come from the responses, as the y limits of
  `stage2_lead_grid` do. The artifact is in the heatmap and is past the limits, so it has the color at the end of
  the scale. By default one scale and one color bar serve the figure, so sizes compare over the lead.
  `share="none"` gives each panel its own scale and color bar.
- Not de-artifacted, a pair holds both pulses. Its test pulse is marked on its own row at the gap in its name, so
  the marks step across the panel. De-artifacted, a pair's row is its test pulse's response, with time 0 at the
  test pulse.
- A cell is a sample. Nothing is resampled, smoothed or averaged. The rows share their columns, so the waveforms
  of a panel must be on one time grid, and a table where they are not is refused.
- Gray means no sample: past the end of a waveform, a condition the pair does not have, or a time in the window
  that no row reaches. A pulse of a burst
  stops at 7.7 ms, so drawn to 25 ms its row is gray from there on.
- `rest` is refused. It has no pulse and is one waveform a channel.

Stage 2 measures by pair gap:

```python
mv = pd.read_csv("_tables/stage2/stage2_erna_mV.csv")
pairs = mv[(mv["branch"] == "deartifacted") & mv["condition"].str.startswith("pair_isi")]
one = pairs[(pairs["stim_lead"] == "lead1") & (pairs["lead"] == "lead1")]
fig = plots.stage2_gap_measure_grid(one, "rms")
```

`stage2_gap_measure_grid` is `increment_measure_grid` with the pair gap where the depth was: a row per stimulating
contact, a column per recording channel, a line per patient across the gaps and the mean of the patients.

- The gaps are evenly spaced whatever their size, so a slope across them is not a rate. At most 7 are named. They
  are drawn shortest first, whatever order `gaps=` gives them in.
- A run made again (`stim2_run9`) is drawn as its contact. A patient with two runs or two blocks of one contact is
  refused, with the names, since which take to draw is a choice.
- The count of patients is written where it changes from the gap before and holds until the next number. With 27
  gaps there is no room for one under each. A count next to the one before is written a little higher.
- A de-artifacted pair is cut to the length of the single it was cleaned with. Where probe 19 stands in (about 25
  ms), the pairs from about the 5 ms gap up end before 20 ms and have no value (uh3002 contact 5 already at 5 ms:
  its signal ends at 19.98 ms).
- The 16 ms gap has two names: `pair_isi16` (uh3002) and `pair_isi16dot12` (the others). They are drawn as two
  gaps, as named.

A figure function returns the figure and saves nothing. In a notebook the figure shows by itself at the end of its
cell. Write `fig = plots.crosstalk_grid(...)`, since a bare call on a cell's last line shows it twice. In a script
that makes many figures, close each one after saving it (`matplotlib.pyplot.close(fig)`).

