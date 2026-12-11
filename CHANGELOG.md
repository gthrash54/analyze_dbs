# Changelog

## Unreleased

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
