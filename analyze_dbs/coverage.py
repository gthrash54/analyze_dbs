"""
The coverage table: for each family of recordings (how its stim is recorded), which cohorts belong to it, the profile
preprocess_dbs picks for it, what a run gives today, which real recordings have been run, and what is planned.

It is the record behind every pull request's "Cohorts" section (cohorts_markdown) and every checker brief, and it
states the code's behaviour, not the plan's: preprocess_dbs/tests/test_coverage.py holds each row's profile to what
check.choose_profile picks, and its code to whether that profile's path is written ("" when it is, E114 when not) or
there is none (E111).
The outcome is for a file whose streams pass check_block's stream check; one that fails it is refused first (E113).
Change a row when a unit changes what a family gets.

Outcome codes are preprocess_dbs's: E111 NoProfile (no profile for the cohort or run), E114 ProfileNotBuilt (a
profile fits, but its path isn't written yet).
"""
import pandas as pd

COLUMNS = ["family", "cohorts", "stage", "stim", "profile", "outcome", "code", "real_run", "planned"]

#one row per family; cohorts are the clean_dbs cohort codes (lower case). stage and motif_disposition say which
#files of the cohort the row covers, so the test can ask choose_profile about them
COVERAGE = [
    {"family": "TDT increments", "cohorts": ("uh",), "stage": "stage1",
     "stim": "a TDT store per pulse, with count and period, all confirmed",
     "profile": "stage1", "code": "",
     "outcome": "full path: done or partial, both artifact branches, block files; refused with a code where a case "
                "rule fails (stim contacts not given, case status not match, unknown lead model); a retake of some "
                "contacts runs under the contacts the block table lists; the switching headstage (uh3002, uh3003) "
                "takes its contacts from the ChnA store and reads the lead and ECoG streams together; uh3001 and "
                "uh3006 have their pairs and bursts found at twice the logged period",
     "real_run": "the 200 UH increment blocks of 21 studies copied from Box (2026-12-14); uh3001 increment1 depth1 "
                 "and uh3003 increment1 depth1 again after the changes (2026-12-15)",
     "planned": "uh3020 once its lead model is in cases.csv; the 3 blocks whose case-table status isn't match (E107) "
                "once settled"},
    {"family": "TDT crosstalk", "cohorts": ("uh",), "stage": "stage1", "block": "crosstalk",
     "stim": "a TDT store per pulse per voice (A on lead 1, B on lead 2), with count; the lab's uh3_crosstalk_noSwitch "
             "sequence (63 conditions x 15)",
     "profile": "crosstalk", "code": "",
     "outcome": "crosstalk path (PROVISIONAL, Sarah has no finished method): events named from the sequence, stage 1 "
                "epochs and averages with contacts 2-4 of both leads left out, not-de-artifacted post-processing, "
                "measures on every surviving ERNA pair with lead_fires; refused E119 when the table doesn't fit the "
                "sequence; version 6 files read with the do-not-use table",
     "real_run": "XT4: uh3008, uh3009, uh3012, uh3013, uh3015, uh3017, uh3021, uh3024 crosstalk done (63 conditions "
                 "each); uh3001 crosstalk1/2, uh3004 dbs_crosstalk, uh3005 ppBurstAssay and _v2 refused E119",
     "planned": "uh3001 (both voices logged at every moment) and the uh3004/uh3005 burst-assay protocol stay refused "
                "until they get their own rules"},
    {"family": "Stage 2 externalized leads", "cohorts": ("uh",), "stage": "stage2",
     "stim": "BrainVision, one marker per pulse (R15 or S15), count and period unknown; uh3005's 4 are TDT",
     "profile": "stage2", "code": "",
     "outcome": "stage 2 path (Sarah's REF, PAR and DEA, stage2.py): runs labelled by her rules (bv.label_bv), each "
                "usable run averaged and de-artifacted per stim contact; partial with no de-artifacted branch where "
                "a run has no single pulse (the 2376-pulse protocol: Garrett's question); a run blocks.csv gives "
                "no stim contact for (17 files it doesn't list) takes the contact that reads flat, or is left out; "
                "E202 where no run is the protocol (uh3003 reversal, rest files). Measures as stage 1 on her 7 "
                "pairs (analyze_dbs.stage2.stage2_measures), z from each run's single pulses, last 5 ms only",
     "real_run": "E4, all 73 UH stage 2 copies (version 6): 41 done, 7 partial (6 with no single pulse, 1 with no "
                 "artifact peak over her 1500 uV), 17 refused E106 (files of several runs with no blocks.csv row), 3 "
                 "E108 (uh3003 reversal, an extra run, a lead the name doesn't give), 5 E202 (no pulses, uh3005's TDT "
                 "runs); stage2_index.csv holds 48 runs",
     "planned": "uh3005's 4 TDT stage 2 runs (another protocol); the unlisted files and the measures in the next "
                "full run"},
    {"family": "Cortical stimulation runs", "cohorts": ("motif", "dlpfc"), "stage": "",
     "motif_disposition": "candidate stimulation",
     "stim": "BrainVision, one marker per pulse, all unconfirmed; theta-burst triplets, 30-pulse trains, pairs",
     "profile": "cortical", "code": "",
     "outcome": "probe path (PROVISIONAL, Garrett's MOTIF rule): each triplet's third pulse averaged around the "
                "artifact peak, not-de-artifacted post-processing, measures on every DBS pair; refused E117 when the "
                "pulse audit fails (a marker with no artifact or an artifact with no marker)",
     "real_run": "M7, all 60 stimulation runs end to end: 52 done (48 at 50 kHz, 4 at 10 kHz), 8 refused E117; the "
                 "cortical tables (analyze_dbs.cortical) hold all 52, 21 DBS pairs and the ECoG per run",
     "planned": "z-scores once a baseline window is chosen; case_rows.csv (M4) to say which values are documented"},
    {"family": "Cortical runs without stimulation", "cohorts": ("motif", "dlpfc"), "stage": "",
     "motif_disposition": "candidate baseline",
     "stim": "none, or withheld or unlisted in motif_runs.csv",
     "profile": None, "code": "E111",
     "outcome": "refused: E111, no profile for the run",
     "real_run": "checked only: 33 runs reach E111",
     "planned": "stay refused (rest and baseline recordings have nothing to epoch)"},
    {"family": "BrainVision singles, pairs, bursts, probes", "cohorts": ("ug", "bpp", "pp", "tm", "pr", "burst"),
     "stage": "stage2",
     "stim": "BrainVision, one marker per pulse, count and period unknown; confirmed by a rule mainly in uh and ug",
     "profile": None, "code": "E111",
     "outcome": "refused: E111, no profile for the cohort",
     "real_run": "none",
     "planned": "the stage 2 path where the stim audit passes and the groups can be named, otherwise a named status"},
    {"family": "Single pulses by condition", "cohorts": ("mc", "chr", "sep", "ecog", "pns", "sensory", "sdc"),
     "stage": "",
     "stim": "isolated pulses; the condition is in a column or in the marker width",
     "profile": None, "code": "E111",
     "outcome": "refused: E111, no profile for the cohort",
     "real_run": "none",
     "planned": "a named protocol_not_supported status, with the profile fields written down"},
    {"family": "No pulses, ramps, tasks", "cohorts": ("bv", "orbv", "or", "dys", "bi", "bb", "joy", "lfp"),
     "stage": "",
     "stim": "nothing to epoch on",
     "profile": None, "code": "E111",
     "outcome": "refused: E111, no profile for the cohort",
     "real_run": "none",
     "planned": "a named no_pulses or not_an_evoked_protocol status"},
]


def coverage_table() -> pd.DataFrame:
    """The coverage table (COVERAGE) as a DataFrame, cohorts joined by ", " """
    table = pd.DataFrame(COVERAGE)
    table["cohorts"] = table["cohorts"].map(", ".join)
    return table[COLUMNS]


def cohorts_markdown() -> str:
    """The table as Markdown, for a pull request's "Cohorts" section: family, cohorts, outcome today, real recordings"""
    lines = ["| Family | Cohorts | Today | Real recordings run |", "|---|---|---|---|"]
    for row in COVERAGE:
        lines.append(f"| {row['family']} | {', '.join(row['cohorts'])} | {row['outcome']} | {row['real_run']} |")
    return "\n".join(lines)
