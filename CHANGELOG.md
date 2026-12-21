# Changelog

## Unreleased

Figures (2026-12-17):
- New module `analyze_dbs.plots`, with matplotlib as the optional `plots` extra (`pip install -e ".[plots]"`).
  Nothing else imports it
- `plots.draw_waveforms(ax, data, by=...)`: one panel of waveforms, a line per channel (or per value of another
  column), with a zero line and a mark at every pulse. The whole trace is drawn and the limits cut it: a time window
  of -2 to 25 ms, and y limits 10% over `plots.response_limit`, the largest size 3 to 20 ms after the pulse. That
  keeps an artifact's peak out of the limits, not a tail still decaying at 3 ms. A pair needs its second pulse named
  (`pulses_ms`). A line that would hold more than one trace (two patients, conditions or burst pulses, or a time
  twice) is refused: every column is read as a label, whatever its type, except those named `time...` or `value...`
- `plots.crosstalk_grid(data, conditions)`: one patient's crosstalk waveforms, a row per recording lead and a column
  per condition, her ERNA pairs overlaid with one color per pair. A lead's panels share their y limits by default.
  A pair's second pulse is marked at its programmed gap and left out of the y limits, from 1 ms before it to 3 ms
  after it, and the time window grows by the gap. A burst column is one pulse, and where the leads take turns its
  title says whose. A name that isn't a crosstalk condition is refused, and a refused figure isn't left open
- `plots.draw_patient_lines(ax, data, x, y)`: one panel of a measure across patients, each patient's values joined
  by a line and the mean of the patients on top. A missing value is a gap, the mean is over the patients that have
  one, and the panel says how many where that isn't everyone. Two rows for one patient at one x are refused
- `plots.crosstalk_measure_grid(data, value, conditions)`: one crosstalk measure across patients, a row per
  recording lead and a column per ERNA pair, the conditions along x. A lead's panels share their y axis. Nothing is
  combined: a pair is a panel, and a patient counts once in a mean. The leads are named by their targets only when
  every patient's agree
- A burst's pulse number is checked wherever a figure reads it (`crosstalk_grid` too): every row of a burst needs
  one, a whole number from 1 to 10 (1 to 20 where the leads take turns). `crosstalk.BURST_PULSES`, as
  preprocess_dbs has it. `pair_gap_ms` no longer takes pp01 for pp1
- `plots.crosstalk_singles_page(data)` and `plots.crosstalk_pairs_page(data, pair, clocks)`: one patient's
  crosstalk waveforms in the look Garrett approved on 2026-12-17 (his crosstalk atlas notebook). One channel at a
  time, columns for who fired, rows for the lead that recorded, each trace hidden from 1 ms before a pulse to 2.5
  ms after it. Pairs are stacked by gap under the single, with the second voice's single behind in gray, moved to
  the second pulse. Nothing is subtracted. A stacked trace is cut only where it is more than two rows from its own
  zero line, and the page says how many were. `plots.draw_stack`, `plots.hide_pulses` and `plots.typical_size`
  are the pieces
- `plots.crosstalk_burst_lf_page(data, pair, clocks)` and `plots.crosstalk_burst_hf_page(data, pair)`: the two
  burst pages of the same atlas. A 43 Hz burst is stacked cycle by cycle (one pulse, or one of each voice where the
  leads take turns) with a strip for what follows the last pulse. A 130 Hz burst is its pulses joined in the order
  given, time 0 at the last. Gray is the single of the voice that fired, alone. `crosstalk.BURST_PERIODS_MS` and
  `BURST_DELAYS_MS`, as preprocess_dbs has them. Every page now refuses a table with a second block anywhere in it
- `plots.increment_grid(data, depths)`: one patient's increment waveforms depth by depth, a row per depth and a
  column per ERNA pair, a line per stimulating contact (`plots.STIM_COLORS`). One increment, recording lead, branch
  and condition to a figure. A pair's panels share their y limits down the depths by default. A depth spread over
  two blocks with different stimulating contacts is one row, and the row says what a block's name adds to its depth
  (`v2: contact 4`). Two blocks with the same contact at one depth are refused. A pair's waveform has one pulse in
  it, its second, at time 0
- `plots.increment_measure_grid(data, value, depths)`: one increment measure across patients, a row per
  stimulating contact and a column per ERNA pair, the depths along x by their numbers. Nothing is combined. A
  patient with two blocks at one depth and stimulating contact is refused
- The count under a point of a patient panel is now a bare number in a row named once by an "n". It was "n = 7"
  under every point, which ran into its neighbor at six or seven depths
- `plots.stage2_lead_grid(data, conditions)`: one stage 2 run on one lead, her 12 pairs laid out as the lead
  (contact 8 at the top, contact 1 at the bottom) with a line per condition. The rows are the groups of her stage
  2 figures. Unlike her layout the five rows always stay, so a pair is in the same spot in every figure, and
  `c567-c234` has a place (a fourth column, there only when the table holds that pair). One patient, block, run,
  branch and lead to a figure. Not de-artifacted, a pair's test pulse is marked at the gap in its name. The limits
  come from each waveform's own response over the part shown, its own pulses left out, and a waveform that stops
  inside the response window (a pulse of a burst, cut where the next pulse comes) has its last 1 ms left out.
  Rest is drawn alone, over its whole length
- `plots.stage2_gap_measure_grid(data, value)`: a stage 2 measure across patients by pair gap, a row per stimulating
  contact and a column per channel, a line per patient and the mean, as `increment_measure_grid` by depth. Gaps are
  evenly spaced, a rerun contact is its contact, two takes of one contact are refused, and the count is written
  where it changes
- `plots.stage2_lead_heatmap(data, conditions)` and `plots.draw_heatmap(ax, data)`: stage 2 conditions that come
  in an order (the probes, the pulse gaps of the pairs, the pulses of a burst) as heatmaps, a row of color per
  condition over time, in the lead layout of `stage2_lead_grid`. After her rasters, with these differences: the
  panels are laid out as the lead, the values are mV as stored (her probe raster colors a z-score of the filtered
  waveform, in an early and a late panel), the colors are signed with white at zero, the color limits come from
  the response window, and a cell is a sample with nothing smoothed. The waveforms of a panel must share one time
  grid, with no sample skipped. Gray is no sample, to the edges of the window. Not de-artifacted, a pair's test
  pulse is marked on its own row. `draw_heatmap` alone orders rows by number, leaves the cut end of a burst pulse
  out of its limits, and needs a pair's test pulse given
- A figure's title now stops before the legend beside the panels, and its lines are shortened until the widest
  fits. A long title ran under the legend, and a title of uneven letters could still run off the figure
- `crosstalk.crosstalk_clocks(paths)`: where each waveform was lined up (the block file's peaks, which count from
  the start of the window the artifact is looked for in, so only differences mean anything). Each channel has its
  own clock, so a single of one voice laid over a waveform that starts with the other has to be moved by the
  difference: on the 8 standard blocks up to 5 samples (0.2 ms) on her ERNA pairs, 6 on another bipolar channel
- `crosstalk.PAIR_GAPS_MS` and `crosstalk.pair_gap_ms`: the programmed gap of each ppN, as preprocess_dbs has it
- The `crosstalk` module docstring said a pair's second pulse falls inside the 3-20 ms window for "every pair but
  pp23". It is the other way round: pp23's gap is 15.38 ms, and the artifact's peak is inside the window from pp16
  (3.85 ms) up. pp14 (2.88 ms) peaks just before 3 ms with most of the artifact inside, and pp1 to pp10 peak
  earlier and can leave a tail

Retakes (G6, 2026-12-15; Garrett: keep both, mark the retake):
- Every stage 1 and stage 2 measure row has a retake column (`merge.retake_of`, any case: "v2", "v3", or "2" for
  increment2_depth1_2; blank for a first take; a stage 2 name like dbs1_2 isn't a retake)
- Each take of a depth has its own z baseline: its own ruler (the group key is the block name and the recording lead,
  increment1_depth1_v2_lead1, so two takes are never pooled however they are spelled) as well as its own zeros. Both
  takes shared one ruler before, as in her code
- Release format 3 (a retake column; each take its own ruler)

Stage 2 measures (G5, 2026-12-15; Garrett: "same as stage 1", z from the last 5 ms):
- `stage2.stage2_measures` and `write_tables`: her 7 ERNA pairs as stage 2 names them (`erna.STAGE2_ERNA_PAIRS`) on
  each lead recorded (the lead not stimulated kept, stimulating False, as stage 1), de-artifacted branch, measured as stage 1 (`erna.erna_measures`: 3-20 ms, 600 Hz low-pass, up
  to 8 peaks; the coastline index with stage 1's end rule), raw and in z units. New tables: stage2_erna_mV.csv,
  stage2_erna_z.csv, stage2_baselines_mV.csv, stage2_end_ms.csv, stage2_measure_skipped.csv. Rest isn't measured;
  the sham singles are
- z baseline per recording, stim contact and recording lead: each channel's zero from its single pulses' last 5 ms,
  one ruler pooled over that lead's channels. `erna.zscore_baselines(pre=())` takes the post window alone (stage 2
  epochs start at -1 ms, so stage 1's -2 to -1 ms has no samples). Its window edges are now compared on times
  rounded to 1e-6 ms, so a sample on an edge is in or out by the rule, not by float noise (no stage 1 sample sits on
  an edge)
- A subject's stage 2 files must agree on its targets; a chosen window other than 3-20 ms is refused; partial files'
  reasons are listed in stage2_measure_skipped.csv; nothing is written when a check refuses
- `erna.select_erna_signals(pairs=)` picks another pair list; the default is still her stage 1 pairs
- Files run before the stage 2 measures were chosen are listed as skipped, not measured

Waveform tables for plots (2026-12-11):
- `merge.increment_waveforms`: the stage 1 increment ERNA waveforms as one long table in mV, one row per sample, for
  plots, as crosstalk, cortical and stage 2 already had. Picked by branch, condition, channel and stim contact before
  the samples are spread out. The waveforms are read as `merge_blocks` reads them (her ERNA pairs, her hand
  exclusions dropped, no NaN tail), with two differences: any branch that finished can be asked for, also one the
  profile doesn't measure, and a left-out channel (no finite sample) has no rows. No z units: the docstring says how
  a z waveform comes from the baselines table
- `crosstalk`, `cortical`, `stage2`: the table and waveform functions read one block file at a time. They held every
  file's block until the end, which for the stage 2 files is several GB. The tables are the same. With two faults
  in one list (say a duplicate and a file with a setting missing), the one met first in path order is now the one
  raised; before, a duplicate was always found first
- `merge.block_summary` also returns the file's profile

Accuracy review (F2, 2026-12-10):
- `merge`: the coastline end is the latest time with a sample over the ERNA rows actually measured (it counted every
  row of the output, NaN rows and non-ERNA pairs too); a condition with no such sample gets a NaN coastline with a
  reason instead of a KeyError; a row's NaN tail (a lead trimmed shorter, preprocess_dbs) is dropped before measuring
- `merge`: her hand exclusions (`HAND_EXCLUSIONS`, FASTER.m:339-342; `exclusions=()` for none), in the z baselines as
  hers, then dropped before the coastline end and the measures, listed in skipped
- `merge`: retakes at one depth keep one zero per block's channel (baselines table: new `block` column); the duplicate
  check ignores refused files; an empty end table keeps its columns
- `erna.zscore_baselines`: the post window's end is the latest time with a value
- `release`: RELEASE_FORMAT 2; provenance records the exclusions
- `crosstalk`: the duplicate-block check ignores refused files and other profiles, as cortical and stage 2 (merge skips
  refused files the same way)
  (a refused copy whose name sorted first stopped the table); `crosstalk_waveforms` refuses a block given twice
- `crosstalk`: a lead that ends earlier than the other (preprocess_dbs now trims each crosstalk lead on its own) is
  measured over its own samples, as merge: its NaN tail is dropped before the measures, the z baselines and the
  waveform table
- Guards from Carbon r7 (no current block affected): `merge` gives z rows the no-ruler reason when the ruler is 0
  (every baseline sample equal) and no longer crashes when no single-pulse sample falls in either z window;
  `erna.select_erna_signals`' docstring said stage 2 shares stage 1's pair names (it doesn't: only 8-567 would
  match on a stage 2 table)

## 0.3.0 (crosstalk, cortical and stage 2 tables)

- `stage2`: stage 2 tables: `stage2_index` (one row per stored average, written as stage2_index.csv) and
  `stage2_waveforms` (long table in mV, filtered by condition, channel and run); no measures until the stage 2
  window is chosen. Coverage row: stage 2 built

- `crosstalk`: the measure table of UH stage 1 crosstalk block files (`crosstalk_measures`, `write_tables`), one row
  per (block, condition, burst pulse, ERNA pair) in volts, with `voices` and `lead_fires`; left-out pairs (NaN rows)
  are not measured; mV tables as the increment release (`crosstalk_erna_mV.csv`); z-scores when a `baseline` is
  named (single_1, single_2, single_5 or own_voice; PROVISIONAL, the choice is open), one baseline group per lead of
  each block; a block given twice is refused
- `crosstalk.crosstalk_waveforms`: the averaged waveforms as one long table in mV, for plots
- `cortical`: the MOTIF/DLPFC tables (`cortical_measures`, `cortical_waveforms`, `write_tables` ->
  `cortical_erna_mV.csv`), one row per (run, output, channel), every DBS pair with her 7 marked (`erna_pair`), the
  ECoG outputs on request; raw units only (no z-scores until a baseline window is chosen)
- `coverage`: a TDT crosstalk row

## 0.2.0 (stage 1 cohort tables)

- `cohort`: the manifest from the block table and the cleaned files (`make_manifest`, with a disposition per row),
  `collect_reports` and `write_retry_manifest` after a run, `qc_report` per stim contact and branch
- `coverage`: which recording families have a profile, as a table and as markdown for pull requests
- `merge.merge_blocks`: every block file's ERNA waveforms measured, with z-score baselines per (subject, stage,
  branch, increment, recording lead) from single pulses (option B, provisional) and one coastline end time per
  (subject, stage, branch, condition); every skip listed with its reason
- `release`: the release tables in mV and z (`final_tables`) and `write_release`, which rebuilds byte-identical, with
  a column dictionary and provenance (per block file checksum, commit, config hash, settings)
- The release records the checkout's version (pyproject.toml) before any installed one

Compared with the lab's uh3021 tables outside this repo: on her waveforms, the measures, the coastline index and
her z-score (replayed outside the toolbox; the toolbox uses the provisional single-pulse baseline) reproduce hers.

## 0.1.0

The ERNA measures (`erna_measures`, peaks, RMS, coastline, z-score baselines) on post-processed waveforms.
