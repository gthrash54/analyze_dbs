"""
Figures of the ERNA waveforms, drawn with matplotlib. matplotlib comes with the optional "plots" extra
(pip install -e ".[plots]"). Nothing else in the toolbox imports this module, so the cluster jobs run without it.

How the module is laid out:
- a draw_... function draws one kind of panel on the axes it is given and returns what it drew: draw_waveforms
  (traces over time), draw_patient_lines (a measure across patients)
- a figure function (crosstalk_grid, crosstalk_measure_grid) takes a table already cut down to what the figure
  shows, lays the panels out and returns the Figure. It reads no file and saves none: the caller picks the rows
  and saves the figure
- a page function (crosstalk_singles_page, crosstalk_pairs_page) is a figure function in the look Garrett approved
  for one patient's crosstalk waveforms: one channel at a time, columns for who fired, rows for the lead that
  recorded, each trace hidden around its pulses (hide_pulses), pairs stacked by gap (draw_stack) with the single
  pulse behind in gray. It draws under PAGE_STYLE
- STYLE is the one place the look is set. A figure function draws under it and leaves the caller's settings alone

The data are the waveform tables (crosstalk.crosstalk_waveforms, merge.increment_waveforms,
stage2.stage2_waveforms): one row per sample, with time_ms, value_mV and the label columns. Pick before plotting:
everything in the 8 crosstalk blocks is 14 million rows, the three singles of one patient are 29,000. The measure
figures take the measure tables (crosstalk_erna_mV.csv and the like): one row per waveform.

A measure panel follows one rule: a line is one patient, and nothing is averaged inside a patient. Two rows of one
patient at one x are refused, a missing value is a gap, and the only mean drawn is over patients, each counted once.

Two rules every waveform panel follows:
- Its limits are its own. A stimulation waveform keeps its artifact, which is more than a thousand times the response,
  so matplotlib's own limits would show the artifact and nothing else. The whole trace is drawn and the limits do the
  cutting: a time window (XLIM_MS), and y limits from the measure window after each pulse that is named
  (response_limit), unless they are given. That keeps every artifact peak out of the limits. It doesn't make them
  artifact-free: a tail still decaying 3 ms after its pulse is inside the window, for the limits as for the measures
- One line is one trace. Rows of two patients, blocks, conditions or burst pulses under one line would be joined into
  one zigzag (and a line plot that averages would blend them without a word), so that is refused. Every column is
  read as a label of the trace, whatever its type, except the ones named time... or value... (the samples)

Nothing here changes a value: no baseline is subtracted, nothing is filtered, and the artifact is not removed.

Figures are made through pyplot, so in a notebook a figure shows by itself at the end of its cell. Write
fig = plots.crosstalk_grid(...): a bare call on the last line of a cell shows the figure twice. Save with
fig.savefig("name.png") or "name.pdf". In a script that makes many figures, close each one after saving it
(matplotlib.pyplot.close(fig)), or they all stay in memory.
"""
import numbers
import re

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import is_color_like, to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from analyze_dbs import crosstalk, erna

#the look, set once: small sans text, no box around a panel, thin lines. Only settings read when something is made
STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 8, "legend.title_fontsize": 8, "figure.titlesize": 11, "figure.labelsize": 9,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.1,
         "legend.frameon": False, "figure.dpi": 150}
#line colors, as fixed slots: a line with no color given takes the next slot in the order drawn, and a ninth line is
#an error, never a repeated color. Neighbours in this order stay apart for a reader with a color vision deficiency
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
#the ERNA pairs a crosstalk lead keeps, each with its own color on every lead and in every figure. These four are told
#apart pair by pair (checked with all pairs, not only neighbours, because the four lines cross)
PAIR_COLORS = {"c6-c5": "#ec4647", "c7-c6": "#00b894", "c5-c7": "#f2a600", "c8-c567": "#257de0"}
ZERO_COLOR = "#c8c8c8" #the zero line: a hairline, behind the data
MARK_COLOR = "#666666" #pulse marks and notes
XLIM_MS = (-2.0, 25.0) #the time window of a waveform panel: the 2 ms before the pulse, and past the measure window
RESPONSE_MS = (3.0, 20.0) #the measure window after a pulse (erna.filtered_erna_window), where the y limits are read
#how long before a pulse its artifact is left out. Time 0 is the artifact peak, and on the 8 crosstalk blocks the
#artifact leaves the baseline 0.7 to 0.8 ms before its peak (0.5 mV by 0.5 ms before)
LEAD_IN_MS = 1.0
PAD = 0.10 #room left over the largest response
#the stacked crosstalk pages (crosstalk_singles_page, crosstalk_pairs_page): the look Garrett approved on 2026-12-17
#in his crosstalk atlas notebook. One color for the data, gray for the single pulse it is compared with
PAGE_STYLE = {"font.size": 9, "axes.edgecolor": "#e6e6e6", "axes.labelcolor": "#666666", "xtick.color": "#666666",
              "ytick.color": "#666666", "axes.titlecolor": "#191919", "axes.titlesize": 10, "axes.spines.top": False,
              "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "figure.dpi": 80}
INK_COLOR = "#191919" #a page's title and its scale bar
DATA_COLOR = "#257de0" #the waveform a page is about
BEHIND_COLOR = "#a0a0a0" #the waveform drawn behind it to compare with: a single pulse, alone
GRID_COLOR = "#e6e6e6" #a page's zero lines
BAND_COLOR = "#f3f3f3" #the span where every trace of a panel is hidden
#on a page a trace is hidden from 1 ms before each pulse to 2.5 ms after it: the artifact is visible from about 0.6 ms
#before its peak, and her figures start 2.5 ms after it
HIDE_MS = (-1.0, 2.5)
SPREAD = 2.2 #the step between stacked traces, in typical sizes (typical_size)
STACK_REACH = 2.0 #a stacked trace is cut where it is further than this many steps from its own zero line
PAGE_PAD = 0.25 #room left over the largest response in a panel of a page
SINGLE_OF_VOICE = {"A": "single_1", "B": "single_2", "AB": "single_5"} #the single pulse of each voice
PATIENT_COLOR = "#9a9a9a" #a patient's line where patients aren't told apart by color
MEAN_COLOR = "#191919" #the mean of the patients: the darkest and widest line, on top
TARGET_NAMES = {"stn": "STN", "gpi": "GPi", "gpe": "GPe", "vim": "VIM"}
#her ERNA pairs in her order, as the short names of pair_name: the order of lines and of the legend
PAIR_ORDER = [f"c{a}-c{b}" for a, b in erna.ERNA_PAIRS]


def pair_name(channel: str) -> str:
    """lead1_c6-lead1_c5 -> c6-c5: a bipolar pair's name without its lead. Any other name is returned as it is"""
    found = re.fullmatch(r"lead\d+_(c\d+)-lead\d+_(c\d+)", str(channel))
    return f"{found[1]}-{found[2]}" if found else str(channel)


def response_limit(data, pulses_ms=(0.0,), window_ms=RESPONSE_MS, value="value_mV") -> float:
    """
    The size a waveform panel has to show: the largest |value| over the response window, the artifacts left out
    Input: data: rows of a waveform table (any number of traces); pulses_ms: the time of every pulse in the
        waveform (a single: 0; a pair: 0 and its gap); window_ms: the window after a pulse (3 to 20 ms, the measure
        window); value: the column read
    Returns: the largest |value| over the samples from window_ms[0] after the first pulse to window_ms[1] after the
        last (both ends in) that are not next to a pulse. A sample is next to a pulse p when it is later than
        p - LEAD_IN_MS and earlier than p + window_ms[0]. NaN when no finite sample is left
    For a single this is the measure window, 3 to 20 ms. A later pulse that isn't named is read as response: its
    artifact then sets the size. Only the peaks are sure to be left out: an artifact's tail that is still decaying
    window_ms[0] after its pulse counts, as it does in the measures
    """
    t = data["time_ms"].to_numpy(float)
    v = np.abs(data[value].to_numpy(float))
    pulses = tuple(float(p) for p in pulses_ms) or (0.0,)
    keep = (t >= min(pulses) + window_ms[0]) & (t <= max(pulses) + window_ms[1]) & np.isfinite(v)
    for p in pulses:
        keep &= ~((t > p - LEAD_IN_MS) & (t < p + window_ms[0]))
    return float(v[keep].max()) if keep.any() else float("nan")


def _distinct(values) -> list:
    #the distinct values of a column, every blank (None, NaN, NA) counted as one value
    present = values[values.notna()]
    return list(pd.unique(present)) + ([None] if len(present) < len(values) else [])


def _traces(data, by: str, order, value: str) -> tuple:
    """
    The traces of a panel, checked: ({value of by: (times, values)}, the order they are drawn in)
    Raises ValueError for a missing column, no rows, a value of order twice or with no rows, or a line that is more
    than one trace: a label column with two values in it, or a time that repeats. Every column is a label except by,
    the value column, and columns named time... or value... (the samples). A column with a different value on every
    row of a line counts rows and labels nothing: it is passed over
    """
    for column in ("time_ms", value, by):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    groups = {name: part for name, part in data.groupby(by, sort=False, dropna=False)}
    if order is None:
        order = list(groups)
    twice = sorted({str(name) for name in order if list(order).count(name) > 1})
    if twice:
        raise ValueError(f"{by} {', '.join(twice)} is asked for twice")
    missing = [name for name in order if name not in groups]
    if missing:
        raise ValueError(f"no rows with {by} {', '.join(map(repr, missing))} (the table holds: "
                         f"{', '.join(map(repr, groups))})")
    labels = [c for c in data.columns if c not in (value, by) and not str(c).startswith(("time", "value"))]
    traces = {}
    for name in order:
        part = groups[name]
        for column in labels:
            held = _distinct(part[column])
            if 1 < len(held) < len(part):
                raise ValueError(f"{by} {name!r} holds {len(held)} values of {column!r} "
                                 f"({', '.join(map(str, held[:4]))}): one line is one trace, so pick one of them or "
                                 f"draw by {column!r}. (If {column!r} holds samples and not a label, leave it out "
                                 f"or name it value_...)")
        t, v = part["time_ms"].to_numpy(float), part[value].to_numpy(float)
        if len(np.unique(t)) != len(t):
            raise ValueError(f"{by} {name!r} holds the same time_ms more than once: these rows are more than one "
                             f"trace, and no column says which (was a label column dropped?)")
        if np.any(np.diff(t) < 0): #rows out of time order: drawn in time order, not as they come
            ordered = np.argsort(t, kind="stable")
            t, v = t[ordered], v[ordered]
        traces[name] = (t, v)
    return traces, list(order)


def _line_colors(order: list, colors) -> dict:
    #a color for every line: the one given, else the next fixed slot that no given color took, in the order drawn
    given = {name: colors[name] for name in order if name in (colors or {})}
    wrong = [str(color) for color in given.values() if not is_color_like(color)]
    if wrong:
        raise ValueError(f"not a color matplotlib knows: {', '.join(wrong)}")
    taken = {to_hex(color) for color in given.values()}
    slots = [color for color in CATEGORICAL if color not in taken]
    free = [name for name in order if name not in given]
    if len(free) > len(slots):
        raise ValueError(f"{len(free)} lines with no color given and {len(slots)} fixed colors left: give colors, "
                         f"draw fewer lines, or split them over panels")
    return {**dict(zip(free, slots)), **given}


def _limits(ylim, largest: float, what: str) -> tuple:
    #the y limits of a panel: (low, high) as given, a number as that far either side of zero, None as PAD over largest
    if ylim is None:
        if not (np.isfinite(largest) and largest > 0):
            raise ValueError(f"{what} has no response to set the y limits from (no sample in the response window, "
                             f"or all of them zero): pass ylim")
        ylim = largest * (1 + PAD)
    low, high = (-abs(float(ylim)), abs(float(ylim))) if np.ndim(ylim) == 0 else (float(ylim[0]), float(ylim[1]))
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"ylim must be a size above zero or (low, high) with low under high, not {ylim!r}")
    return (low, high)


def draw_waveforms(ax, data, by="channel", *, order=None, colors=None, labels=None, xlim=XLIM_MS, ylim=None,
                   pulses_ms=(0.0,), window_ms=RESPONSE_MS, xlabel="time after the pulse (ms)", ylabel="mV",
                   value="value_mV") -> list:
    """
    One panel of waveforms: a line per value of one column, with a zero line and a mark at every pulse
    Input: ax: the axes to draw on; data: rows of a waveform table, already cut down to what the panel shows (one
        patient, one lead, one condition for the default); by: the column that tells the lines apart ("channel":
        a line per channel; "condition": one channel, a line per condition); order: the values of by to draw, in
        order (default: all, as they come in the table); colors, labels: {value of by: color} and {value of by:
        legend text} (default: the fixed slots CATEGORICAL in the order drawn, and the value itself); xlim: the
        time window in ms; ylim: None (PAD over response_limit of the lines drawn), a number (that far either side
        of zero) or (low, high); pulses_ms: the time of every pulse in the waveforms drawn, marked and left out of
        the y limits. A pair needs (0, its gap): with the default, its second artifact sets the limits. Lines with
        different pulses (pairs of two gaps by condition) need all of them named; window_ms: as response_limit;
        xlabel, ylabel: None for no label; value: the column drawn
    Returns: the lines drawn, one per value of by, in the order drawn (each holds its whole trace)
    The whole trace is drawn, the artifact with it, and the limits cut it. Nothing is added to the legend here: the
    lines carry their labels (ax.legend() shows them)
    Raises ValueError, before anything is drawn, for a table with no rows or a column missing, a value of order twice
        or one the table doesn't hold, more lines with no color given than fixed colors left, a color matplotlib
        doesn't know, no response to set the limits from, limits that aren't finite with low under high, or a line
        that would be more than one trace (two values in a label column, or a time twice)
    """
    pulses_ms = tuple(float(p) for p in pulses_ms) #read once: it is used for the limits and for the marks
    traces, order = _traces(data, by, None if order is None else list(order), value)
    colors = _line_colors(order, colors)
    labels = labels or {}
    limits = _limits(ylim, response_limit(data[data[by].isin(order)], pulses_ms, window_ms, value)
                     if ylim is None else np.nan, "this panel")
    ax.axhline(0, color=ZERO_COLOR, linewidth=0.6, zorder=1, gid="zero")
    for p in pulses_ms:
        ax.axvline(p, color=MARK_COLOR, linewidth=0.7, linestyle=(0, (4, 3)), zorder=1, gid="pulse")
    lines = []
    for name in order:
        t, v = traces[name]
        lines += ax.plot(t, v, color=colors[name], label=str(labels.get(name, name)), zorder=2, gid="trace")
    ax.set_xlim(xlim)
    ax.set_ylim(limits)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return lines


def _new_figure(width: float, height: float, dpi=None, facecolor=None) -> Figure:
    """
    A new pyplot figure of that size in inches (dpi: STYLE's unless given; facecolor: the caller's own unless
    given), laid out by matplotlib's constrained layout
    Made before STYLE goes on, not under it. The first figure of a session loads pyplot's backend, and in a notebook
    that turns interactive mode on, which is itself a setting: one changed inside rc_context is undone when it ends,
    and later figures would then neither show nor be closed at the end of their cell
    """
    return plt.figure(figsize=(width, height), dpi=STYLE["figure.dpi"] if dpi is None else dpi,
                      facecolor=facecolor, layout="constrained")


def _variant(condition: str) -> int:
    #which voices fire, from a crosstalk condition's name: single_1 -> 1, pp17_3 -> 3, bursthf_5 -> 5. The whole name
    #has to be one of the protocol's (a pair's gap too), so a typo never gets a title that reads as a real condition
    found = re.fullmatch(r"single_([125])|pp[1-9]\d*_([1-5])|burst(?:hf|lf)_([1-5])", str(condition))
    if not found:
        raise ValueError(f"{condition!r} isn't a crosstalk condition (single_1, single_2, single_5, ppN_1 to ppN_5, "
                         f"bursthf_1 to bursthf_5, burstlf_1 to burstlf_5)")
    crosstalk.pair_gap_ms(str(condition))
    return int(next(group for group in found.groups() if group))


def _protocol_order(condition: str) -> tuple:
    #the protocol's order of conditions: singles, pairs by gap, 130 Hz bursts, 43 Hz bursts, each by who fires
    kind = str(condition).split("_")[0]
    rank = 0 if kind == "single" else 1 if kind.startswith("pp") else 2 if kind == "bursthf" else 3
    gap = int(kind[2:]) if kind.startswith("pp") and kind[2:].isdigit() else 0
    return (rank, gap, kind, _variant(condition))


def _pair_order(pair: str) -> tuple:
    #her ERNA pairs first, in her order, then any other channel by name
    return (PAIR_ORDER.index(pair), "") if pair in PAIR_ORDER else (len(PAIR_ORDER), pair)


def _lead_name(lead: str, targets: dict) -> str:
    #lead1 -> "lead 1 (STN)", or "lead 1" when the table doesn't say where it sits
    name = re.sub(r"^lead(\d+)$", r"lead \1", str(lead))
    target = targets.get(lead)
    target = "" if target is None or pd.isna(target) else str(target)
    return f"{name} ({TARGET_NAMES.get(target.lower(), target.upper())})" if target else name


def _who_fires(condition: str, targets: dict, pulse=None) -> str:
    """
    A crosstalk condition's voices in words: voice A is lead 1's and B is lead 2's (crosstalk.LEADS_FIRING)
    A pair's two pulses are the same voices' (_1, _2, _5: "twice") or one each (_3, _4: "then"). In a burst of _3 or
    _4 the leads take turns, and a waveform is one pulse's: the odd pulses are the first lead's, the even ones the
    other's (preprocess_dbs.crosstalk.trim_reference), so with the pulse known a second line says whose it is
    """
    variant = _variant(condition)
    one, two = _lead_name("lead1", targets), _lead_name("lead2", targets)
    if str(condition).startswith("burst") and variant in (3, 4):
        first, other = (one, two) if variant == 3 else (two, one)
        whose = "" if pulse is None else f"\npulse {pulse} is {first if pulse % 2 else other}'s"
        return f"{first} and {other} in turn{whose}"
    twice = " twice" if crosstalk.pair_gap_ms(condition) is not None else ""
    return {1: f"{one} fires{twice}", 2: f"{two} fires{twice}", 3: f"{one}, then {two}", 4: f"{two}, then {one}",
            5: f"both leads fire{twice}"}[variant]


def _one_pulse(condition: str, rows):
    """
    The burst pulse a condition's rows hold: its number. None for a single or a pair, whose pulse column is passed
    over (they have no pulse number)
    Raises ValueError for a burst with no pulse column, a row with no pulse, a pulse that isn't a whole number of the
        burst (1 to 10, or 1 to 20 where the leads take turns: its number says whose pulse it is, so a wrong one
        would name the wrong lead), or more than one pulse: a column of a figure is one waveform per channel
    """
    if not str(condition).startswith("burst"):
        return None
    if "pulse" not in rows:
        raise ValueError(f"{condition} is a burst and the table has no 'pulse' column to say which pulse this is")
    try:
        held = pd.to_numeric(rows["pulse"]).astype(float)
    except (ValueError, TypeError):
        raise ValueError(f"{condition} has a pulse that isn't a number") from None
    if held.isna().any():
        raise ValueError(f"{condition} has {int(held.isna().sum())} rows with no pulse number: every row of a "
                         f"burst needs one")
    pulses = sorted(float(p) for p in pd.unique(held))
    last = crosstalk.BURST_PULSES * (2 if _variant(condition) in (3, 4) else 1)
    wrong = [f"{p:g}" for p in pulses if p != round(p) or not 1 <= p <= last]
    if wrong:
        raise ValueError(f"{condition} has pulse {', '.join(wrong)}: its pulses are 1 to {last}")
    if len(pulses) > 1:
        raise ValueError(f"{condition} has pulses {', '.join(f'{p:g}' for p in pulses)} in the table: pick one "
                         f"pulse of a burst")
    return int(pulses[0])


def _lead_targets(data) -> dict:
    """
    {lead: where it sits} from a table's target column, blanks left out. {} when a lead's rows don't agree (two
    patients with different targets under one lead number): no lead is named then, and all go by their numbers
    """
    if "target" not in data:
        return {}
    targets = {}
    for lead, part in data.groupby("lead"):
        held = {str(target).strip().lower() for target in pd.unique(part["target"].dropna())} - {""}
        if len(held) > 1:
            return {}
        if held:
            targets[lead] = held.pop()
    return targets


def _column_title(condition: str, rows, targets: dict) -> str:
    #a column's name: the condition, what it averaged (a pair's gap, a burst's pulse, how many), and who fires
    notes = []
    gap = crosstalk.pair_gap_ms(condition)
    if gap is not None:
        notes.append(f"{gap:g} ms gap")
    pulse = _one_pulse(condition, rows)
    if pulse is not None:
        notes.append(f"pulse {pulse}")
    counts = sorted(int(n) for n in pd.unique(rows["nave"].dropna())) if "nave" in rows else []
    if counts:
        notes.append(f"n = {counts[0]}" if len(counts) == 1 else f"n = {counts[0]} to {counts[-1]}")
    return f"{condition} ({', '.join(notes)})\n{_who_fires(condition, targets, pulse)}" if notes \
        else f"{condition}\n{_who_fires(condition, targets, pulse)}"


def _pair_colors(pairs: list) -> dict:
    #a color for every pair of a figure: its own (PAIR_COLORS), or for another channel a fixed slot not taken
    free = [color for color in CATEGORICAL if color not in PAIR_COLORS.values()]
    other = [pair for pair in pairs if pair not in PAIR_COLORS]
    if len(other) > len(free):
        raise ValueError(f"{len(other)} channels besides her ERNA pairs and {len(free)} colors left for them: draw "
                         f"fewer channels in one figure")
    return {**PAIR_COLORS, **dict(zip(other, free))}


def crosstalk_grid(data, conditions=None, *, xlim=None, ylim=None, sharey="row", title=None,
                   panel_size=(2.9, 2.1)) -> Figure:
    """
    One patient's crosstalk waveforms: a row per recording lead, a column per condition, and in each panel that
    lead's channels overlaid (draw_waveforms)
    Input: data: rows of crosstalk.crosstalk_waveforms for one block of one patient (for a burst, one pulse of it);
        conditions: the columns, in order (default: every condition in the table, in the protocol's order: singles,
        pairs by gap, bursts); xlim: the time window in ms (default: XLIM_MS, made longer by the longest pair gap
        shown, the same for every panel); ylim: None (from sharey), a number or (low, high) for every panel, or
        {lead: number or (low, high)} for each row; sharey, used when ylim is None: "row" (a lead's panels share
        limits, PAD over the largest response_limit in the row, so sizes compare along a row), "all" (one for the
        whole figure) or "none" (each panel its own, so every shape shows and sizes don't compare); title: the
        figure's title (default: the study and block); panel_size: (width, height) of one panel in inches
    Returns: the Figure. Rows are the leads in the table, in order. A column's title says who fires (voice A is lead
        1's, B is lead 2's), a pair's gap, a burst's pulse, and how many pulses were averaged. In a burst where the
        leads take turns (_3, _4) it also says whose pulse the one shown is. The row's label says which lead
        recorded. A pair's second pulse is marked at its programmed gap (crosstalk.PAIR_GAPS_MS) and left out of the
        y limits, as the first is. A panel with no rows says "no waveform"
    A pair keeps its color on both leads. Time 0 is the artifact peak of the pulse the waveform is cut around: the
    only pulse of a single, the first of a pair, and for a burst the pulse shown, whichever lead fired it
    (crosstalk's module docstring). Nothing is de-artifacted: the artifact runs off the panel
    Raises ValueError, with no figure left open, for no rows, more than one block, a condition asked for that the
        table doesn't hold, a name that isn't a crosstalk condition, a burst with more than one pulse in the table,
        a row with no response to set its limits from, an unknown sharey, a ylim dict without one of the leads, or
        anything draw_waveforms refuses
    """
    if len(data) == 0:
        raise ValueError("no rows to draw")
    blocks = data[["study_id", "block"]].drop_duplicates()
    if len(blocks) != 1:
        shown = ", ".join(f"{s} {b}" for s, b in blocks.head(4).itertuples(index=False))
        raise ValueError(f"crosstalk_grid draws one block of one patient, and this table holds {len(blocks)} "
                         f"({shown}): pick one")
    if sharey not in ("row", "all", "none"):
        raise ValueError(f"sharey must be 'row', 'all' or 'none', not {sharey!r}")
    held = list(pd.unique(data["condition"]))
    if conditions is None:
        conditions = sorted(held, key=_protocol_order)
    conditions = list(conditions)
    for c in conditions:
        _variant(c) #a name that isn't the protocol's is refused here, before it gets a title
    missing = [c for c in conditions if c not in held]
    if missing:
        raise ValueError(f"no rows for {', '.join(missing)} (the table holds: {', '.join(map(str, held))})")
    twice = sorted({str(c) for c in conditions if conditions.count(c) > 1})
    if twice:
        raise ValueError(f"{', '.join(twice)} is asked for twice")
    data = data[data["condition"].isin(conditions)]
    for c in conditions:
        _one_pulse(c, data[data["condition"] == c]) #one pulse of a burst, the same on every lead
    leads = sorted(pd.unique(data["lead"]))
    if isinstance(ylim, dict) and any(lead not in ylim for lead in leads):
        raise ValueError(f"ylim has no limit for {', '.join(lead for lead in leads if lead not in ylim)}")
    targets = _lead_targets(data)
    pulses = {c: (0.0,) if crosstalk.pair_gap_ms(c) is None else (0.0, crosstalk.pair_gap_ms(c)) for c in conditions}
    longest = max(p[-1] for p in pulses.values())
    if xlim is None:
        xlim = (XLIM_MS[0], XLIM_MS[1] + longest)
    cells = {(lead, c): data[(data["lead"] == lead) & (data["condition"] == c)] for lead in leads for c in conditions}
    #each panel's limits: given, or from the largest response of the panels that share them
    sizes = {key: response_limit(cell, pulses[key[1]]) if len(cell) else np.nan for key, cell in cells.items()}
    limits = {}
    for (lead, c), size in sizes.items():
        if ylim is not None:
            limits[lead, c] = _limits(ylim[lead] if isinstance(ylim, dict) else ylim, np.nan, "")
        elif sharey == "none":
            limits[lead, c] = _limits(None, size, f"{lead} {c}") if len(cells[lead, c]) else None
        else:
            shared = [s for (other, _), s in sizes.items() if (other == lead or sharey == "all") and np.isfinite(s)]
            limits[lead, c] = _limits(None, max(shared, default=np.nan), lead if sharey == "row" else "the figure")
    pairs = sorted({pair_name(channel) for channel in pd.unique(data["channel"])}, key=_pair_order)
    colors = _pair_colors(pairs)
    titles = {c: _column_title(c, data[data["condition"] == c], targets) for c in conditions}
    #panels are linked where their limits are the same, so a zoom in a notebook moves all of them together
    linked = "row" if ylim is not None or sharey == "row" else (sharey == "all")
    fig = _new_figure(panel_size[0] * len(conditions) + 1.5, panel_size[1] * len(leads) + 1.0)
    try:
        with matplotlib.rc_context(STYLE):
            axes = fig.subplots(len(leads), len(conditions), squeeze=False, sharex=True, sharey=linked)
            for r, lead in enumerate(leads):
                for k, c in enumerate(conditions):
                    ax, cell = axes[r, k], cells[lead, c]
                    if len(cell):
                        channels = sorted(pd.unique(cell["channel"]), key=lambda ch: _pair_order(pair_name(ch)))
                        draw_waveforms(ax, cell, "channel", order=channels,
                                       colors={channel: colors[pair_name(channel)] for channel in channels},
                                       labels={channel: pair_name(channel) for channel in channels}, xlim=xlim,
                                       ylim=limits[lead, c], pulses_ms=pulses[c], xlabel=None, ylabel=None)
                    else:
                        ax.text(0.5, 0.5, "no waveform", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                        ax.set_xlim(xlim)
                        if limits[lead, c] is not None:
                            ax.set_ylim(limits[lead, c])
                    if r == 0:
                        ax.set_title(titles[c])
                    if k == 0:
                        ax.set_ylabel(f"recorded on {_lead_name(lead, targets)}\nmV")
            fig.supxlabel("time after the first pulse (ms)" if longest > 0 else "time after the pulse (ms)")
            study, block = blocks.iloc[0]
            fig.suptitle(title if title is not None else f"{study} {block}: averaged waveforms")
            fig.legend(handles=[Line2D([], [], color=colors[pair], label=pair) for pair in pairs],
                       loc="outside right upper", title="pair")
            fig.draw_without_rendering() #lays the figure out and makes its ticks now, while STYLE is in force
    except Exception:
        plt.close(fig) #a figure that was refused part way isn't left open to show up half drawn
        raise
    return fig


def _kind(value) -> str:
    #what kind of label a value is: labels of two kinds in one column can't be matched or sorted by one rule
    if isinstance(value, (bool, np.bool_)):
        return "true/false"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return "number"
    return "text" if isinstance(value, str) else type(value).__name__


def _labels(data, column: str) -> list:
    """
    A label column's values, one per row, as plain Python values
    Raises ValueError for a row with none (None, NaN, NA, or text that is empty) or values of more than one kind
        (numbers with text, true/false with numbers): 1, True and "1" would be matched, sorted and shown by
        different rules, and one could pass for another
    """
    values = data[column].tolist()
    blank = [v is None or (not isinstance(v, str) and bool(pd.isna(v))) or (isinstance(v, str) and not v.strip())
             for v in values]
    if any(blank):
        raise ValueError(f"{sum(blank)} rows have no {column}: every row needs one")
    kinds = sorted({_kind(v) for v in values})
    if len(kinds) > 1:
        raise ValueError(f"{column!r} holds values of more than one kind ({', '.join(kinds)}): make them one kind")
    return values


def _patient_table(data, x: str, y: str, order: list, patient: str, patients=None) -> pd.DataFrame:
    """
    A measure table as patients (rows) by the values of x (columns, as order has them), for one panel
    Input: data: one row per (patient, value of x); order: the values of x wanted, any of which the table may lack;
        patients: the rows wanted (default: the patients with a row at one of the values wanted, sorted)
    Returns: the values of y as floats, NaN where a patient has no row or no value
    Rows are matched to order and to patients by plain equality, the same rule everywhere. Only the rows at a value
    of order are read: a row at another x is passed over, whatever it holds
    Raises ValueError for a column missing, a row with no patient or no x, labels of more than one kind in either,
        a y that isn't a column of numbers or holds an infinite one, or a patient with two rows at one x (the message
        names the columns they differ in)
    """
    for column in (x, y, patient):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    names, xs = _labels(data, patient), _labels(data, x)
    kinds = pd.api.types
    if kinds.is_bool_dtype(data[y]) or kinds.is_datetime64_any_dtype(data[y]) or kinds.is_timedelta64_dtype(data[y]):
        raise ValueError(f"{y!r} isn't a column of numbers (it is {data[y].dtype})")
    try:
        values = pd.to_numeric(data[y]).to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{y!r} holds something that isn't a number ({error})") from None
    try:
        position = {name: k for k, name in enumerate(order)}
    except TypeError:
        raise ValueError(f"a value of {x} asked for can't be matched to the table (it isn't a plain value)") from None
    keep = [i for i, value in enumerate(xs) if value in position]
    if any(np.isinf(values[i]) for i in keep):
        raise ValueError(f"{y!r} holds an infinite value: it can't be drawn or averaged")
    if patients is None:
        patients = sorted({names[i] for i in keep})
    row = {name: r for r, name in enumerate(patients)}
    table, seen = np.full((len(patients), len(order)), np.nan), {}
    for i in keep:
        key = (row[names[i]], position[xs[i]])
        if key in seen:
            same = data.iloc[[j for j in keep if names[j] == names[i] and xs[j] == xs[i]]]
            differ = [c for c in same.columns if c != y and len(_distinct(same[c])) > 1]
            labels = [c for c in differ if not pd.api.types.is_float_dtype(same[c])] or differ
            raise ValueError(f"{names[i]} has {len(same)} rows at {x} {xs[i]!r}"
                             + (f", which differ in {', '.join(map(repr, labels[:4]))}" if labels else "")
                             + ": a panel takes one value per patient, so pick one or summarize first")
        seen[key] = i
        table[key] = values[i]
    return pd.DataFrame(table, index=pd.Index(list(patients), dtype=object),
                        columns=pd.Index(list(order), dtype=object))


def _patient_colors(patients: list, colors) -> dict:
    #the colors given, for the patients drawn. Raises ValueError for one matplotlib doesn't know
    given = {name: colors[name] for name in patients if name in (colors or {})}
    wrong = [str(color) for color in given.values() if not is_color_like(color)]
    if wrong:
        raise ValueError(f"not a color matplotlib knows: {', '.join(wrong)}")
    return given


def _room_for_counts(axes, tables) -> None:
    #where a count is written, the panels that share a y axis get a band under their values for it, so a count
    #never sits on a point: 16% of the values' span below the lowest, 6% above the highest
    if all(table.notna().all(axis=None) for table in tables):
        return
    values = np.concatenate([table.to_numpy(float).ravel() for table in tables])
    values = values[np.isfinite(values)]
    if len(values):
        low, high = float(values.min()), float(values.max())
        span = (high - low) or abs(high) or 1.0
        for ax in axes:
            ax.set_ylim(low - 0.16 * span, high + 0.06 * span)


def _draw_patient_table(ax, table, labels: dict, colors: dict, mean: bool) -> dict:
    #draws a _patient_table: a line per row over the columns at 0, 1, 2 ..., the mean of the rows, and the counts
    positions = np.arange(table.shape[1])
    lines = {}
    for name, values in zip(table.index, table.to_numpy(float)):
        lines[name], = ax.plot(positions, values, color=colors.get(name, PATIENT_COLOR), linewidth=1.0, marker="o",
                               markersize=3.5, label=str(name), zorder=2, gid="patient")
    mean_line = None
    if mean:
        mean_line, = ax.plot(positions, table.mean(axis=0).to_numpy(float), color=MEAN_COLOR, linewidth=2.2,
                             marker="o", markersize=5.5, label="mean", zorder=3, gid="mean")
    for position, count in zip(positions, table.notna().sum(axis=0)):
        if count != len(table):
            ax.annotate(f"n = {count}", (position, 0), xycoords=("data", "axes fraction"), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=MARK_COLOR,
                        gid="count")
    ax.set_xticks(positions, [str(labels.get(name, name)) for name in table.columns])
    ax.set_xlim(-0.5, len(positions) - 0.5)
    return {"patients": lines, "mean": mean_line}


def draw_patient_lines(ax, data, x: str, y: str, *, order=None, labels=None, colors=None, mean: bool = True,
                       ylabel=None, patient: str = "study_id") -> dict:
    """
    One panel of a measure across patients: each patient's values joined by a line over the values of x, and the
    mean of the patients on top
    Input: ax: the axes to draw on; data: a measure table cut down to one row per (patient, value of x); x: the
        column along the x axis (a condition, a depth), drawn at 0, 1, 2 ... in order; y: the column of values;
        order: the values of x to draw, in order (default: all, as they come); labels: {value of x: tick label}
        (default: the value); colors: {patient: color} (a patient with none given is a quiet gray, so one patient can
        be picked out); mean: draw the mean of the patients; ylabel: the y label (default: y's name); patient: the
        column that names the patient
    Returns: {"patients": {patient: its line}, "mean": the mean's line, or None}, patients in sorted order
    The patients are the ones with a row at a value of x that is drawn. One with no value at an x (no row there, or
    NaN) has a gap there, and the mean at that x is over the patients that have one. Where that isn't every patient
    in the panel, the count is written at the foot of the panel, and the y limits are set to leave a band under the
    values for it (otherwise they are matplotlib's)
    The mean's line joins means that can be over different patients. Between two values of x where the count
    changes, its slope mixes a change in the values with a change in who is counted, and can even point the other
    way from the patients that have both: read the patients' lines there, not the mean's
    Nothing is averaged within a patient: two rows of one patient at one x are refused. Which value stands for a
    patient (one channel, the mean of a lead's channels, the largest) is a choice to make before the call. Every
    patient counts once in the mean
    Raises ValueError, before anything is drawn, for no rows, a column missing, a row with no patient or no x,
        labels of more than one kind in either, a y that isn't a column of numbers or holds an infinite one among the
        rows drawn, no value of x asked for, one asked for twice or that the table doesn't hold, a color matplotlib
        doesn't know, or a patient with two rows at one x (the message names the columns they differ in)
    """
    for column in (x, y, patient):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    held = list(dict.fromkeys(_labels(data, x)))
    order = held if order is None else list(order)
    if not order:
        raise ValueError(f"no value of {x} asked for")
    twice = sorted({str(name) for name in order if order.count(name) > 1})
    if twice:
        raise ValueError(f"{x} {', '.join(twice)} is asked for twice")
    missing = [name for name in order if name not in held]
    if missing:
        raise ValueError(f"no rows with {x} {', '.join(map(repr, missing))} (the table holds: "
                         f"{', '.join(map(repr, held))})")
    table = _patient_table(data, x, y, order, patient)
    colors = _patient_colors(list(table.index), colors)
    drawn = _draw_patient_table(ax, table, labels or {}, colors, mean)
    _room_for_counts([ax], [table])
    ax.set_ylabel(y if ylabel is None else ylabel)
    return drawn


def _lead_short(lead: str, targets: dict) -> str:
    #lead1 -> "STN" when the table says where each lead sits and the two differ, else "lead 1"
    names = {key: _lead_name(key, targets) for key in ("lead1", "lead2")}
    short = {key: name[name.index("(") + 1:-1] if "(" in name else "" for key, name in names.items()}
    if all(short.values()) and short["lead1"] != short["lead2"]:
        return short[lead]
    return re.sub(r"^lead(\d+)$", r"lead \1", str(lead))


def _who_fires_short(condition: str, targets: dict, pulse=None) -> str:
    #a crosstalk condition's voices in a few words, for a tick label (_who_fires says it in full)
    variant = _variant(condition)
    one, two = _lead_short("lead1", targets), _lead_short("lead2", targets)
    if str(condition).startswith("burst") and variant in (3, 4):
        first, other = (one, two) if variant == 3 else (two, one)
        return f"{first}, {other} in turn" if pulse is None else f"{first if pulse % 2 else other}'s turn"
    if crosstalk.pair_gap_ms(condition) is not None:
        return {1: f"{one} twice", 2: f"{two} twice", 3: f"{one}, then {two}", 4: f"{two}, then {one}",
                5: "both twice"}[variant]
    return {1: f"{one} fires", 2: f"{two} fires", 5: "both fire"}[variant]


def _tick(condition: str, pulse, targets: dict) -> str:
    #a condition's tick label: its name, a pair's gap, a burst's pulse, and who fires
    gap = crosstalk.pair_gap_ms(condition)
    lines = [condition] + ([f"{gap:g} ms"] if gap is not None else []) + ([f"pulse {pulse}"] if pulse else [])
    return "\n".join(lines + [_who_fires_short(condition, targets, pulse)])


def crosstalk_measure_grid(data, value: str = "rms", conditions=None, *, ylabel=None, title=None, colors=None,
                           sharey: str = "row", panel_size=None) -> Figure:
    """
    One crosstalk measure across patients: a row per recording lead, a column per ERNA pair, and in each panel
    every patient's value joined by a line across the conditions, with the mean of the patients (draw_patient_lines)
    Input: data: rows of a crosstalk measure table (crosstalk_erna_mV.csv, one of the z tables, or one units of
        crosstalk_measures), one row per (patient, condition, channel): for a burst, one pulse of it; value: the
        measure's column (rms, n_peaks, freq, latencies_1, amplitudes_1, coastline ...); conditions: the x axis, in
        order (default: every condition in the table, in the protocol's order); ylabel: what the value is, with
        its units (default: the column's name. The table doesn't say whether it is in mV or z); title: the figure's
        title; colors: {patient: color} (default: with 8 patients or fewer each has a fixed color, in sorted order,
        and with more they are all one gray. A patient left out of a dict given is gray: {} for all gray, one entry
        to pick a patient out); sharey: "row" (a lead's panels share their y axis, so the pairs compare along a
        row: a pair with small values is then drawn small) or "none"; panel_size: (width, height) of one panel in
        inches (default: 2.2 high, and wide enough for the conditions' tick labels)
    Returns: the Figure. A tick says the condition, a pair's gap, a burst's pulse and who fires. The leads are named
        by their targets when every patient's agree, else by number. The legend names the patients that have a
        color. A panel with no value at all says "no values"
    The patients are the ones with a row among the conditions drawn, and each panel's counts are out of all of them.
    No value is combined: each pair is its own panel, so nothing has to stand for a patient's lead, and every
    patient counts once in a mean. A patient with no value leaves a gap (NaN in the table: not measured, see its
    reason column, or a measure the waveform doesn't have, such as a frequency with one peak) and the mean is over
    the others, with the count written where it isn't everyone. Where the count changes from one condition to the
    next, the mean's slope also carries the change in who is counted (draw_patient_lines). A condition keeps its
    place on the axis in a panel that has no value for it
    The measures are the table's: for a pair they are read 3 to 20 ms after the first pulse, where the second
    pulse's artifact sits for most gaps (crosstalk's module docstring), so a pair's value is not a response size
    Raises ValueError, with no figure left open, for no rows, a column missing, a row with no patient, condition,
        channel or lead, a condition asked for twice or that the table doesn't hold, a name that isn't a crosstalk
        condition, a burst whose rows don't all hold one pulse of it, an unknown sharey, a color matplotlib doesn't
        know, or two rows for one patient, pair and condition (two tables stacked, two blocks of one patient)
    """
    for column in (value, "study_id", "condition", "channel", "lead"):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    if sharey not in ("row", "none"):
        raise ValueError(f"sharey must be 'row' or 'none', not {sharey!r}")
    for column in ("study_id", "condition", "channel", "lead"):
        _labels(data, column)
    held = list(pd.unique(data["condition"]))
    conditions = sorted(held, key=_protocol_order) if conditions is None else list(conditions)
    for c in conditions:
        _variant(c)
    twice = sorted({str(c) for c in conditions if conditions.count(c) > 1})
    if twice:
        raise ValueError(f"{', '.join(twice)} is asked for twice")
    missing = [c for c in conditions if c not in held]
    if missing:
        raise ValueError(f"no rows for {', '.join(missing)} (the table holds: {', '.join(map(str, held))})")
    data = data[data["condition"].isin(conditions)]
    pulses = {c: _one_pulse(c, data[data["condition"] == c]) for c in conditions}
    data = data.assign(_pair=data["channel"].map(pair_name))
    leads = sorted(pd.unique(data["lead"]))
    pairs = sorted(pd.unique(data["_pair"]), key=_pair_order)
    patients = sorted(set(_labels(data, "study_id")))
    if colors is None:
        colors = dict(zip(patients, CATEGORICAL)) if len(patients) <= len(CATEGORICAL) else {}
    colors = _patient_colors(patients, colors)
    targets = _lead_targets(data)
    ticks = {c: _tick(c, pulses[c], targets) for c in conditions}
    tables = {(lead, pair): _patient_table(data[(data["lead"] == lead) & (data["_pair"] == pair)]
                                           .drop(columns="_pair"), "condition", value, conditions, "study_id",
                                           patients) for lead in leads for pair in pairs}
    what = value if ylabel is None else ylabel
    if panel_size is None:
        panel_size = (max(2.3, 0.85 * len(conditions)), 2.2)
    fig = _new_figure(panel_size[0] * len(pairs) + 1.9, panel_size[1] * len(leads) + 1.1)
    try:
        with matplotlib.rc_context(STYLE):
            axes = fig.subplots(len(leads), len(pairs), squeeze=False, sharex=True,
                                sharey="row" if sharey == "row" else False)
            for r, lead in enumerate(leads):
                for k, pair in enumerate(pairs):
                    ax, table = axes[r, k], tables[lead, pair]
                    if table.notna().any(axis=None):
                        _draw_patient_table(ax, table, ticks, colors, mean=True)
                    else:
                        ax.text(0.5, 0.5, "no values", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                        ax.set_xticks(np.arange(len(conditions)), [ticks[c] for c in conditions])
                        ax.set_xlim(-0.5, len(conditions) - 0.5)
                    if r == 0:
                        ax.set_title(pair)
                    if k == 0:
                        ax.set_ylabel(f"recorded on {_lead_name(lead, targets)}\n{what}")
                    if sharey == "none":
                        _room_for_counts([ax], [table])
                if sharey == "row":
                    _room_for_counts(axes[r], [tables[lead, pair] for pair in pairs])
            count = f"{len(patients)} patient{'' if len(patients) == 1 else 's'}"
            fig.suptitle(title if title is not None else f"crosstalk {value}: {count}")
            handles = [Line2D([], [], color=colors[p], marker="o", markersize=3.5, linewidth=1.0, label=str(p))
                       for p in patients if p in colors]
            if len(handles) < len(patients):
                handles.append(Line2D([], [], color=PATIENT_COLOR, marker="o", markersize=3.5, linewidth=1.0,
                                      label="another patient" if handles else "a patient"))
            handles.append(Line2D([], [], color=MEAN_COLOR, marker="o", markersize=5.5, linewidth=2.2,
                                  label="mean of the patients\nwith a value there"))
            fig.legend(handles=handles, loc="outside right upper")
            fig.draw_without_rendering()
    except Exception:
        plt.close(fig)
        raise
    return fig


#the stacked crosstalk pages


def hide_pulses(times_ms, values, pulses_ms=(0.0,), hide_ms=HIDE_MS) -> np.ndarray:
    """
    A trace's values with the samples around each pulse hidden (NaN), so its line has a gap where the artifact is
    Input: times_ms, values: one trace; pulses_ms: the time of every pulse in it; hide_ms: (before, after), a sample
        is hidden when it is from pulse + before to pulse + after, both ends in
    Returns: a new float array. The values given are left as they are
    """
    t = np.asarray(times_ms, float)
    v = np.array(values, float)
    for p in pulses_ms:
        v[(t >= p + hide_ms[0]) & (t <= p + hide_ms[1])] = np.nan
    return v


def typical_size(lines, xlim, percent: float = 98.0) -> float:
    """
    The size most of what a panel will show stays under: the percent-th percentile of |value| over the samples of
    every line that fall inside xlim (both ends in). Hidden samples (NaN) don't count. NaN when nothing is left
    Input: lines: [(times, values)]; xlim: (low, high) in ms
    It sets the step of a stack (draw_stack) from the bulk of the traces, so one large swing doesn't flatten the rest
    """
    kept = []
    for t, v in lines:
        t, v = np.asarray(t, float), np.asarray(v, float)
        kept.append(v[(t >= xlim[0]) & (t <= xlim[1])])
    values = np.concatenate(kept) if kept else np.array([])
    values = values[np.isfinite(values)]
    return float(np.percentile(np.abs(values), percent)) if len(values) else float("nan")


def draw_stack(ax, rows, step: float, *, xlim, pulses_ms=(0.0,), hide_ms=HIDE_MS) -> list:
    """
    One panel of stacked traces, the first row on top: each row has its own zero line, one step under the row above
    Input: ax: the axes to draw on; rows: one dict per row, top to bottom: "label" (its name on the y axis), "lines"
        ([(times, values)], drawn in DATA_COLOR) and, if wanted, "behind" ([(times, values)], drawn in gray under
        them) and "marks" ([times], a pulse only that row has: a short tick across the row's zero line, and a pale
        band over hide_ms one row high); step: the distance between two rows' zero lines, in the values' units;
        xlim: the time window; pulses_ms: the pulses every row shares, each a pale band over hide_ms down the whole
        panel (a band only says where: hide the samples with hide_pulses before the call)
    Returns: one dict per row: {"lines": [...], "behind": [...], "marks": [...], "bands": [...], "cut": n}, what was
        drawn, and how many of the row's "lines" were cut inside xlim
    A trace may run into the rows next to it. It is cut only where it goes further than two steps from its own zero
    line, so one large swing can't cover the whole stack. The y axis has no scale: its ticks are the rows' labels
    (give the panel a scale bar)
    Raises ValueError for no rows or a step that isn't a number above zero
    """
    rows = list(rows)
    if not rows:
        raise ValueError("no rows to draw")
    if not _above_zero(step):
        raise ValueError(f"the step between rows must be a number above zero, not {step!r}")
    for p in pulses_ms:
        ax.axvspan(p + hide_ms[0], p + hide_ms[1], color=BAND_COLOR, zorder=0, linewidth=0, gid="hidden")
    drawn = []
    for r, row in enumerate(rows):
        zero = -r * step
        ax.axhline(zero, color=GRID_COLOR, linewidth=0.8, zorder=1, gid="zero")
        made = {"lines": [], "behind": [], "marks": [], "bands": [], "cut": 0}
        for key, color, width, z in (("behind", BEHIND_COLOR, 1.1, 2), ("lines", DATA_COLOR, 1.5, 3)):
            for t, v in row.get(key, []):
                t, v = np.asarray(t, float), np.asarray(v, float)
                with np.errstate(invalid="ignore"):
                    far = np.abs(v) > STACK_REACH * step
                if key == "lines":
                    made["cut"] += int(np.any(far & (t >= xlim[0]) & (t <= xlim[1])))
                made[key] += ax.plot(t, np.where(far, np.nan, v) + zero, color=color, linewidth=width, zorder=z,
                                     gid="trace" if key == "lines" else "behind")
        for x in row.get("marks", []):
            made["bands"].append(ax.fill_between([x + hide_ms[0], x + hide_ms[1]], zero - 0.5 * step,
                                                 zero + 0.5 * step, color=BAND_COLOR, linewidth=0, zorder=0,
                                                 gid="hidden row"))
            made["marks"] += ax.plot([x, x], [zero - 0.38 * step, zero + 0.38 * step], color=MARK_COLOR,
                                     linewidth=0.9, zorder=2, gid="pulse")
        drawn.append(made)
    ax.set_xlim(xlim)
    ax.set_ylim(-(len(rows) - 1) * step - 1.5 * step, 1.3 * step)
    ax.set_yticks([-r * step for r in range(len(rows))], [str(row["label"]) for row in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    return drawn


def _above_zero(x) -> bool:
    #a plain number above zero (not None, text, a bool, NaN or infinity)
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and bool(np.isfinite(x)) and x > 0


def _round_size(x: float) -> float:
    #the largest round number (1, 2 or 5 times a power of ten) that isn't above x, for a scale bar. A size a
    #rounding error under a round number is that number
    x = x * (1 + 1e-9)
    exponent = np.floor(np.log10(x))
    return float(next(lead * 10.0 ** exponent for lead in (5.0, 2.0, 1.0) if lead * 10.0 ** exponent <= x))


def _scale_bar(ax, step: float, spread: float, xlim) -> float:
    #a vertical bar of a round size (about the typical size of the traces) in the top right corner of a stack. The
    #panel's top limit is raised when the bar wouldn't fit under it
    size, width = _round_size(step / spread), xlim[1] - xlim[0]
    x = xlim[1] - 0.03 * width
    ax.plot([x, x], [0.7 * step, 0.7 * step + size], color=INK_COLOR, linewidth=1.6, solid_capstyle="butt", zorder=4,
            gid="scale")
    ax.text(x - 0.02 * width, 0.7 * step + size / 2, f"{size:g} mV", ha="right", va="center", fontsize=8,
            color=MARK_COLOR, gid="scale")
    if 0.7 * step + size > ax.get_ylim()[1] - 0.1 * step: #a small spread: the bar is longer than the room over row 1
        ax.set_ylim(top=0.8 * step + size)
    return size


def _finish_page(fig, title: str, notes: list, legend=None) -> None:
    #a page's title (top left), its small print (bottom left) and, over the small print, what blue and gray are
    inch = 1 / fig.get_figheight() #one inch as a share of the page's height
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK_COLOR)
    top = 0.1 + 0.15 * len(notes) #inches from the bottom edge to the top of the small print
    foot = top + 0.05 #room to keep free under the panels
    if legend:
        handles = [Line2D([], [], color=DATA_COLOR, linewidth=2), Line2D([], [], color=BEHIND_COLOR, linewidth=1.5)]
        fig.legend(handles, list(legend), loc="lower left", bbox_to_anchor=(0.005, (top + 0.02) * inch), ncols=2,
                   frameon=False, fontsize=9)
        foot = top + 0.37
    fig.get_layout_engine().set(rect=(0, foot * inch, 1, 1 - foot * inch))
    fig.text(0.012, 0.1 * inch, "\n".join(notes), fontsize=8, color=MARK_COLOR, ha="left", va="bottom",
             gid="small print")


def _block_traces(data, pair: str, value: str = "value_mV") -> dict:
    """
    One pair's waveforms out of the waveform table of one block of one patient:
        {(condition, pulse, lead): (times, values)}, pulse None for a single or a pair
    Raises ValueError for a column missing, no rows, more than one block, no rows of that pair, or two traces under
        one name (two channels of one lead with that pair name, or a time held twice: a table stacked twice)
    """
    for column in ("study_id", "block", "condition", "channel", "lead", "time_ms", value):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    blocks = data[["study_id", "block"]].drop_duplicates()
    if len(blocks) != 1:
        shown = ", ".join(f"{s} {b}" for s, b in blocks.head(4).itertuples(index=False))
        raise ValueError(f"a page draws one block of one patient, and this table holds {len(blocks)} ({shown}): "
                         f"pick one")
    channels = list(pd.unique(data["channel"]))
    wanted = [channel for channel in channels if pair_name(channel) == pair]
    if not wanted:
        raise ValueError(f"no rows of pair {pair!r} (the table holds: "
                         f"{', '.join(sorted({pair_name(channel) for channel in channels}))})")
    part = data[data["channel"].isin(wanted)]
    pulse = pd.to_numeric(part["pulse"]) if "pulse" in part else pd.Series(np.nan, index=part.index)
    keys = [part["condition"].to_numpy(), pulse.fillna(0).astype(int).to_numpy(), part["lead"].to_numpy()]
    traces = {}
    for (condition, k, lead), rows in part.groupby(keys, sort=False):
        t, v = rows["time_ms"].to_numpy(float), rows[value].to_numpy(float)
        held = list(pd.unique(rows["channel"]))
        if len(held) > 1:
            raise ValueError(f"{condition}{f' pulse {k}' if k else ''} on {lead} has more than one channel named "
                             f"{pair} ({', '.join(map(str, held))}): these rows are more than one trace")
        if len(np.unique(t)) != len(t):
            raise ValueError(f"{condition}{f' pulse {k}' if k else ''} on {lead} holds the same time_ms more than "
                             f"once: these rows are more than one trace")
        if np.any(np.diff(t) < 0):
            ordered = np.argsort(t, kind="stable")
            t, v = t[ordered], v[ordered]
        traces[condition, int(k) or None, lead] = (t, v)
    return traces


def _block_clocks(clocks, study, block, pair: str) -> dict:
    #crosstalk.crosstalk_clocks' rows for one pair of one block: {(condition, pulse, lead): (clock_sample, fs)}.
    #Empty when it holds none: _clock_shift_ms refuses when a clock is needed
    for column in crosstalk.CLOCK_COLUMNS:
        if column not in clocks.columns:
            raise ValueError(f"clocks has no {column!r} column: it is the table of crosstalk.crosstalk_clocks")
    part = clocks[(clocks["study_id"] == study) & (clocks["block"] == block)]
    part = part[part["channel"].map(pair_name) == pair]
    pulse = pd.to_numeric(part["pulse"]).fillna(0).astype(int)
    held = {(c, int(k) or None, lead): (float(sample), float(fs)) for c, k, lead, sample, fs
            in zip(part["condition"], pulse, part["lead"], part["clock_sample"], part["fs"])}
    if len(held) != len(part):
        raise ValueError(f"clocks holds a waveform of {study} {block} {pair} more than once")
    return held


def _clock_shift_ms(clock: dict, moved: tuple, onto: tuple) -> float:
    #how far (ms) to move waveform `moved` so it sits on the clock of waveform `onto`, both of one channel
    for key in (moved, onto):
        name = f"{key[0]}{f' pulse {key[1]}' if key[1] else ''} on {key[2]}"
        if key not in clock or not np.isfinite(clock[key][0]):
            raise ValueError(f"clocks has no clock_sample for {name}: the single can't be put on the pulse it "
                             f"belongs to (clocks is crosstalk.crosstalk_clocks of the same block)")
        if not _above_zero(clock[key][1]):
            raise ValueError(f"clocks has no sampling rate (fs) for {name}: {clock[key][1]!r}")
    if clock[moved][1] != clock[onto][1]:
        raise ValueError(f"clocks has two sampling rates for one channel ({clock[moved][1]:g} and "
                         f"{clock[onto][1]:g} Hz)")
    return (clock[moved][0] - clock[onto][0]) / clock[onto][1] * 1000


def _voices(variant: int) -> tuple:
    #the voices of a variant's first and second pulse: 3 -> ("A", "B"), 5 -> ("AB", "AB")
    names = crosstalk.VOICES[variant].split("-")
    return names[0], names[-1]


def _voice_name(voice: str, targets: dict) -> str:
    #a voice in words: A is lead 1's ("STN", or "lead 1" when the table doesn't say), B is lead 2's, AB is "both"
    return {"A": _lead_short("lead1", targets), "B": _lead_short("lead2", targets), "AB": "both"}[voice]


def _lead_words(lead: str, targets: dict) -> str:
    #a recording lead in words: "STN lead", or "lead 1" when the table doesn't say where it sits
    short = _lead_short(lead, targets)
    return short if short.startswith("lead ") else f"{short} lead"


def _page_columns(data) -> None:
    #a page's table: the columns of crosstalk.crosstalk_waveforms it reads, and at least one row
    for column in ("study_id", "block", "condition", "channel", "lead", "time_ms", "value_mV"):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")


def _page_setup(data, pairs) -> tuple:
    #what every page needs from the rows it draws: (study, block, targets, pairs), the pairs asked for checked
    _page_columns(data)
    blocks = data[["study_id", "block"]].drop_duplicates()
    if len(blocks) != 1:
        shown = ", ".join(f"{s} {b}" for s, b in blocks.head(4).itertuples(index=False))
        raise ValueError(f"a page draws one block of one patient, and this table holds {len(blocks)} ({shown}): "
                         f"pick one")
    held = sorted({pair_name(channel) for channel in pd.unique(data["channel"])}, key=_pair_order)
    pairs = held if pairs is None else list(pairs)
    missing = [pair for pair in pairs if pair not in held]
    if missing:
        raise ValueError(f"no rows of pair {', '.join(missing)} (the table holds: {', '.join(held)})")
    study, block = blocks.iloc[0]
    return study, block, _lead_targets(data), pairs


def _small_print(study, data, hide_ms) -> str:
    #the line under every page: whose data, what an average is, what is hidden, and what not to read off it. data:
    #the rows that are drawn
    counts = sorted(int(n) for n in pd.unique(data["nave"].dropna())) if "nave" in data else []
    runs = ("Averages" if not counts else f"Average of {counts[0]} runs" if len(counts) == 1
            else f"Averages of {counts[0]} to {counts[-1]} runs")
    return (f"{study}. {runs}, not de-artifacted. Pale bands: each trace is hidden from {-hide_ms[0]:g} ms before a "
            f"pulse to {hide_ms[1]:g} ms after it. Each average has its own baseline, so compare shape and timing, "
            f"not height.")


def _short_pair(pair: str) -> str:
    return pair.replace("c", "") #c8-c567 -> 8-567, as the lab says it


def crosstalk_singles_page(data, pairs=None, *, xlim=(-2.0, 30.0), hide_ms=HIDE_MS, title=None) -> Figure:
    """
    One patient's single pulses, one waveform per panel: a row per channel (lead 1's pairs, then lead 2's) and a
    column per single (lead 1 fires, lead 2 fires, both fire)
    Input: data: rows of crosstalk.crosstalk_waveforms for one block of one patient, with single_1, single_2 and
        single_5 in it (other conditions are passed over); pairs: the pairs to draw, as pair_name has them
        (default: every pair a single has, her ERNA pairs first, in her order); xlim: the time window in ms;
        hide_ms: the span hidden around the pulse (hide_pulses), shown as a pale band; title: the page's title
    Returns: the Figure. A row shares its y limits: PAGE_PAD over the row's largest |value| 3 to 20 ms after the
        pulse (response_limit's window, both ends in). A row with nothing there (a flat or short waveform) takes
        the largest |value| it shows instead. A panel says so when its lead is the one stimulated. A single the
        table doesn't have for a channel says "no waveform"
    Nothing is changed: no baseline is subtracted and the artifact stays in the data. It is hidden, not removed
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one block, a pair the
        singles don't hold, none of the three singles in the table, or two traces under one name
    """
    _page_columns(data)
    singles = [SINGLE_OF_VOICE[voice] for voice in ("A", "B", "AB")]
    data = data[data["condition"].isin(singles)]
    if len(data) == 0:
        raise ValueError(f"the table holds none of {', '.join(singles)}")
    study, block, targets, pairs = _page_setup(data, pairs)
    data = data[data["channel"].map(pair_name).isin(pairs)]
    traces = {pair: _block_traces(data, pair) for pair in pairs}
    rows = [(lead, pair) for lead in sorted(pd.unique(data["lead"])) for pair in pairs
            if any(key[2] == lead for key in traces[pair])]
    limits = {}
    for lead, pair in rows:
        sizes, shown = [], []
        for single in singles:
            if (single, None, lead) in traces[pair]:
                t, v = traces[pair][single, None, lead]
                inside = np.abs(v[(t >= RESPONSE_MS[0]) & (t <= RESPONSE_MS[1]) & np.isfinite(v)])
                sizes += [float(inside.max())] if len(inside) else []
                shown.append(typical_size([(t, hide_pulses(t, v, (0.0,), hide_ms))], xlim, percent=100.0))
        largest = max(sizes, default=0.0) or max([size for size in shown if np.isfinite(size)], default=0.0)
        limits[lead, pair] = largest * (1 + PAGE_PAD) if largest > 0 else 1.0
    fig = _new_figure(13, 1.8 * len(rows) + (0.0 if len(rows) > 1 else 0.8), PAGE_STYLE["figure.dpi"],
                      PAGE_STYLE["figure.facecolor"])
    try:
        with matplotlib.rc_context(PAGE_STYLE):
            axes = fig.subplots(len(rows), 3, sharex=True, squeeze=False)
            for r, (lead, pair) in enumerate(rows):
                for k, single in enumerate(singles):
                    ax = axes[r, k]
                    ax.axvspan(*hide_ms, color=BAND_COLOR, zorder=0, linewidth=0, gid="hidden")
                    ax.axhline(0, color=GRID_COLOR, linewidth=0.8, zorder=1, gid="zero")
                    if (single, None, lead) in traces[pair]:
                        t, v = traces[pair][single, None, lead]
                        ax.plot(t, hide_pulses(t, v, (0.0,), hide_ms), color=DATA_COLOR, linewidth=1.6, zorder=3,
                                gid="trace", label=single)
                    else:
                        ax.text(0.5, 0.5, "no waveform", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                    if lead in crosstalk.LEADS_FIRING[_variant(single)]:
                        ax.text(0.98, 0.94, "this lead is stimulated", transform=ax.transAxes, ha="right", va="top",
                                color=MARK_COLOR, fontsize=7.5, gid="stimulated")
                    if r == 0:
                        voice = _voice_name(("A", "B", "AB")[k], targets)
                        ax.set_title(f"{voice} fire" if voice == "both" else f"{voice} fires")
                    ax.set_xlim(xlim)
                    ax.set_ylim(-limits[lead, pair], limits[lead, pair])
                axes[r, 0].set_ylabel(f"{_lead_words(lead, targets)}\n{_short_pair(pair)} (mV)")
            for ax in axes[-1]:
                ax.set_xlabel("time after the pulse (ms)")
            _finish_page(fig, title if title is not None else f"{study} {block}: single pulses",
                         [_small_print(study, data, hide_ms)])
            fig.draw_without_rendering()
    except Exception:
        plt.close(fig)
        raise
    return fig


def _cut_note(drawn: list) -> str:
    #what a page says when draw_stack cut a trace: how many, and where a trace is cut
    cut = sum(row["cut"] for panel in drawn for row in panel)
    if not cut:
        return ""
    return (f" {cut} blue trace{' is' if cut == 1 else 's are'} cut where {'it reaches' if cut == 1 else 'they reach'}"
            f" more than {STACK_REACH:g} rows from {'its' if cut == 1 else 'their'} own zero line.")


def crosstalk_pairs_page(data, pair: str, clocks, *, xlim=(-2.0, 40.0), hide_ms=HIDE_MS, spread: float = SPREAD,
                         title=None) -> Figure:
    """
    One channel's paired pulses for one patient: a row of panels per recording lead, a column per variant (who fires
    first, who second), and in each panel the gaps stacked from shortest to longest under the first pulse's single
    Input: data: rows of crosstalk.crosstalk_waveforms for one block of one patient, with the singles and the pairs
        to draw in it (bursts and other channels are passed over); pair: the channel, as pair_name has it ("c6-c5");
        clocks: crosstalk.crosstalk_clocks of the same block (see there: each channel has its own clock, and a
        single of the other voice has to be moved onto the pair's); xlim: the time window in ms, time 0 the first
        pulse; hide_ms: the span hidden around each pulse; spread: the step between stacked traces, in typical
        sizes; title: the page's title
    Returns: the Figure. In a panel:
        - the top row is the single of the voice that fires first, alone
        - every other row is one gap, named by its programmed gap in ms. Blue is the pair, hidden around both its
          pulses. The tick is the second pulse, with a pale band over its hidden span: the gap after the first,
          moved onto this waveform's clock
        - gray is the single of the voice that fires second, alone, moved to where the second pulse lands and shown
          from the end of its own hidden span. Where blue leaves gray, the first pulse changed the answer to the
          second, or its own tail is still there: blue carries both
        A lead's panels share one step: spread times the typical size (typical_size) of the blue traces of its five
        panels, the pairs and the single on top of each. The last panel of the row has a scale bar. A trace may run
        into the rows next to it, and is cut only where it is more than two rows from its own zero line (draw_stack).
        The small print says how many traces that touched, when any
    Nothing is added, subtracted or scaled: the single is drawn behind the pair, not taken out of it
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one block, a pair the
        table doesn't hold, no pair condition in the table, two traces under one name, a spread that isn't a number
        above zero, or a clock (or its sampling rate) missing for a waveform that has to be moved. clocks is read
        only where the second pulse is another voice's
    """
    if not _above_zero(spread):
        raise ValueError(f"spread must be a number above zero, not {spread!r}")
    _page_columns(data)
    is_pair = data["channel"].map(pair_name) == pair
    study, block, targets, _ = _page_setup(data[is_pair] if is_pair.any() else data, [pair]) #or says what it holds
    data = data[is_pair]
    singles = list(SINGLE_OF_VOICE.values())
    data = data[data["condition"].isin(singles) | data["condition"].astype(str).str.startswith("pp")]
    if len(data) == 0:
        raise ValueError("the table holds no pair condition (ppN_v)")
    traces = _block_traces(data, pair)
    clock = _block_clocks(clocks, study, block, pair)
    gaps = sorted({crosstalk.pair_gap_ms(c): int(str(c).split("_")[0][2:]) for c, _, _ in traces
                   if str(c).startswith("pp") and _variant(c)}.items())
    if not gaps:
        raise ValueError("the table holds no pair condition (ppN_v)")
    leads = sorted({lead for _, _, lead in traces})
    columns = {}
    for lead in leads:
        for variant in (1, 2, 3, 4, 5):
            first, second = (SINGLE_OF_VOICE[voice] for voice in _voices(variant))
            rows = [{"label": "single", "lines": []}]
            if (first, None, lead) in traces:
                t, v = traces[first, None, lead]
                rows[0]["lines"].append((t, hide_pulses(t, v, (0.0,), hide_ms)))
            for gap, n in gaps:
                name = f"pp{n}_{variant}"
                row = {"label": f"{gap:g}", "lines": [], "behind": [], "marks": []}
                if (name, None, lead) in traces:
                    lands = gap
                    if first != second: #the second voice's single is on another clock: 0 when one voice fires twice
                        lands += _clock_shift_ms(clock, (second, None, lead), (name, None, lead))
                    t, v = traces[name, None, lead]
                    row["lines"].append((t, hide_pulses(t, v, (0.0, lands), hide_ms)))
                    row["marks"].append(lands)
                    if (second, None, lead) in traces:
                        ts, vs = traces[second, None, lead]
                        after = ts > hide_ms[1] #the single, from the end of its own hidden span
                        row["behind"].append((ts[after] + lands, vs[after]))
                rows.append(row)
            columns[lead, variant] = rows
    steps = {}
    for lead in leads:
        lines = [line for variant in (1, 2, 3, 4, 5) for row in columns[lead, variant] for line in row["lines"]]
        steps[lead] = spread * typical_size(lines, xlim)
        if not (np.isfinite(steps[lead]) and steps[lead] > 0):
            raise ValueError(f"{lead} has no waveform of {pair} that isn't flat inside {xlim[0]:g} to {xlim[1]:g} ms "
                             f"to size the stack from")
    fig = _new_figure(17, 5 * len(leads), PAGE_STYLE["figure.dpi"], PAGE_STYLE["figure.facecolor"])
    try:
        with matplotlib.rc_context(PAGE_STYLE):
            axes = fig.subplots(len(leads), 5, sharex=True, squeeze=False)
            drawn = []
            for r, lead in enumerate(leads):
                for k, variant in enumerate((1, 2, 3, 4, 5)):
                    ax = axes[r, k]
                    drawn.append(draw_stack(ax, columns[lead, variant], steps[lead], xlim=xlim, hide_ms=hide_ms))
                    ax.tick_params(labelleft=(k == 0))
                    if r == 0:
                        first, second = (_voice_name(voice, targets) for voice in _voices(variant))
                        ax.set_title(f"{first}, then {second}")
                    if r == len(leads) - 1:
                        ax.set_xlabel("time after the first pulse (ms)")
                words = _lead_words(lead, targets)
                axes[r, 0].set_ylabel(f"recorded on {'' if words.startswith('lead ') else 'the '}{words}\n"
                                      f"gap between the two pulses (ms)")
                _scale_bar(axes[r, -1], steps[lead], spread, xlim)
            _finish_page(fig, title if title is not None else f"{study} {block}: pairs, channel {_short_pair(pair)}",
                         [_small_print(study, data, hide_ms),
                          "After the second pulse, blue still carries the tail of the first pulse's response."
                          + _cut_note(drawn)],
                         ("the pair", "the second pulse's single, alone, moved to the second pulse"))
            fig.draw_without_rendering()
    except Exception:
        plt.close(fig)
        raise
    return fig
