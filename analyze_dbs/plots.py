"""
Figures of the ERNA waveforms, drawn with matplotlib. matplotlib comes with the optional "plots" extra
(pip install -e ".[plots]"). Nothing else in the toolbox imports this module, so the cluster jobs run without it.

How the module is laid out:
- a draw_... function draws one kind of panel on the axes it is given and returns what it drew: draw_waveforms
  (traces over time), draw_heatmap (waveforms as rows of color over time), draw_patient_lines (a measure across
  patients)
- a figure function (crosstalk_grid, crosstalk_measure_grid, increment_grid, increment_measure_grid,
  stage2_lead_grid, stage2_lead_heatmap) takes a table already cut down to what the figure shows, lays the panels
  out and returns the Figure. It reads no file and saves none: the caller picks the rows and saves the figure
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
A heatmap follows the same two: its color limits are read from the response window, and a row is one trace

Nothing here changes a value: no baseline is subtracted, nothing is filtered, and the artifact is not removed.

Figures are made through pyplot, so in a notebook a figure shows by itself at the end of its cell. Write
fig = plots.crosstalk_grid(...): a bare call on the last line of a cell shows the figure twice. Save with
fig.savefig("name.png") or "name.pdf". In a script that makes many figures, close each one after saving it
(matplotlib.pyplot.close(fig)), or they all stay in memory.
"""
import numbers
import re
import textwrap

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
#the crosstalk pages (crosstalk_singles_page, crosstalk_pairs_page, crosstalk_burst_lf_page,
#crosstalk_burst_hf_page): the look Garrett approved on 2026-12-17 in his crosstalk atlas notebook. One color for the
#data, gray for the single pulse it is compared with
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
TAIL_MS = 60.0 #how long a burst page follows the response after the last pulse
STARTS_MS = 2.0 #a stored waveform starts this long before its pulse (preprocess_dbs: epochs start 2 ms before)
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


def _limits(ylim, largest: float, what: str, name: str = "ylim", scale: str = "the y limits") -> tuple:
    #the limits of a panel: (low, high) as given, a number as that far either side of zero, None as PAD over largest.
    #name and scale say whose limits they are in a message: a heatmap's are its color limits (vlim)
    if ylim is None:
        if not (np.isfinite(largest) and largest > 0):
            raise ValueError(f"{what} has no response to set {scale} from (no sample in the response window, "
                             f"or all of them zero): pass {name}")
        ylim = largest * (1 + PAD)
    low, high = (-abs(float(ylim)), abs(float(ylim))) if np.ndim(ylim) == 0 else (float(ylim[0]), float(ylim[1]))
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"{name} must be a size above zero or (low, high) with low under high, not {ylim!r}")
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


def _draw_patient_table(ax, table, labels: dict, colors: dict, mean: bool, ends: float = 0.5,
                        changes: bool = False) -> dict:
    #draws a _patient_table: a line per row over the columns at 0, 1, 2 ..., the mean of the rows, and the counts.
    #ends is the room at each end of the x axis, in steps between ticks. A count is written under every column
    #where it isn't everyone, or with changes only where it differs from the column before (back to everyone too),
    #for x axes too crowded for a number under each
    positions = np.arange(table.shape[1])
    lines = {}
    for name, values in zip(table.index, table.to_numpy(float)):
        lines[name], = ax.plot(positions, values, color=colors.get(name, PATIENT_COLOR), linewidth=1.0, marker="o",
                               markersize=3.5, label=str(name), zorder=2, gid="patient")
    mean_line = None
    if mean:
        mean_line, = ax.plot(positions, table.mean(axis=0).to_numpy(float), color=MEAN_COLOR, linewidth=2.2,
                             marker="o", markersize=5.5, label="mean", zorder=3, gid="mean")
    #the counts are a row of numbers under their points, named once by an "n" left of the first: "n = 2" under
    #every point runs into its neighbor where the ticks are close
    first, before, last, high = None, len(table), None, False
    for position, count in zip(positions, table.notna().sum(axis=0)):
        write = count != before if changes else count != len(table)
        before = count
        if write:
            #a count next to the one before is written higher, so neighbors never run together
            high = changes and last is not None and position - last == 1 and not high
            last = position
            note = ax.annotate(str(count), (position, 0), xycoords=("data", "axes fraction"),
                               xytext=(0, 10 if high else 2),
                               textcoords="offset points", ha="center", va="bottom", fontsize=7, color=MARK_COLOR,
                               gid="count")
            first = note if first is None else first
    if first is not None:
        ax.annotate("n", (0, 0), xycoords=first, xytext=(-2, 0), textcoords="offset points", ha="right",
                    va="bottom", fontsize=7, color=MARK_COLOR, gid="count_name")
    ax.set_xticks(positions, [str(labels.get(name, name)) for name in table.columns])
    ax.set_xlim(-ends, len(positions) - 1 + ends)
    return {"patients": lines, "mean": mean_line}


def _patient_legend(fig, patients: list, colors: dict) -> None:
    #the legend of a figure of patients' lines: the patients that have a color, one entry for the gray ones, and
    #the mean
    handles = [Line2D([], [], color=colors[p], marker="o", markersize=3.5, linewidth=1.0, label=str(p))
               for p in patients if p in colors]
    if len(handles) < len(patients):
        handles.append(Line2D([], [], color=PATIENT_COLOR, marker="o", markersize=3.5, linewidth=1.0,
                              label="another patient" if handles else "a patient"))
    handles.append(Line2D([], [], color=MEAN_COLOR, marker="o", markersize=5.5, linewidth=2.2,
                          label="mean of the patients\nwith a value there"))
    fig.legend(handles=handles, loc="outside right upper")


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
    in the panel, the count is written at the foot of the panel under its point, in a row named once by an "n"
    left of its first number, and the y limits are set to leave a band under the values for it (otherwise they are
    matplotlib's)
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
            _patient_legend(fig, patients, colors)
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
    columns = getattr(clocks, "columns", None)
    if columns is None:
        raise ValueError(f"clocks must be the table of crosstalk.crosstalk_clocks for this block, not "
                         f"{type(clocks).__name__}")
    for column in crosstalk.CLOCK_COLUMNS:
        if column not in columns:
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


def _page_columns(data) -> tuple:
    #a page's table, checked before anything is picked from it: the columns of crosstalk.crosstalk_waveforms a page
    #reads, at least one row, and one block of one patient in the whole table, whatever the page goes on to draw.
    #Returns (study, block)
    for column in ("study_id", "block", "condition", "channel", "lead", "time_ms", "value_mV"):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    blocks = data[["study_id", "block"]].drop_duplicates()
    if len(blocks) != 1:
        shown = ", ".join(f"{s} {b}" for s, b in blocks.head(4).itertuples(index=False))
        raise ValueError(f"a page draws one block of one patient, and this table holds {len(blocks)} ({shown}): "
                         f"pick one")
    return tuple(blocks.iloc[0])


def _page_setup(data, pairs) -> tuple:
    #what every page needs from the rows it draws: (study, block, targets, pairs), the pairs asked for checked
    study, block = _page_columns(data)
    held = sorted({pair_name(channel) for channel in pd.unique(data["channel"])}, key=_pair_order)
    pairs = held if pairs is None else list(pairs)
    missing = [pair for pair in pairs if pair not in held]
    if missing:
        raise ValueError(f"no rows of pair {', '.join(missing)} (the table holds: {', '.join(held)})")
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


def _burst_setup(data, pair: str, rate: str) -> tuple:
    #what a burst page draws from: (study, block, targets, the rows drawn, their traces, the leads with a burst)
    _page_columns(data)
    is_pair = data["channel"].map(pair_name) == pair
    study, block, targets, _ = _page_setup(data[is_pair] if is_pair.any() else data, [pair]) #or says what it holds
    names = [f"burst{rate}_{variant}" for variant in (1, 2, 3, 4, 5)]
    data = data[is_pair & data["condition"].isin([*SINGLE_OF_VOICE.values(), *names])]
    #a burst row's pulse is a whole number of its burst: the page places a pulse by its number
    burst = data[data["condition"].isin(names)]
    if len(burst):
        if "pulse" not in burst:
            raise ValueError("the table has no 'pulse' column to say which pulse of a burst a row is")
        number = pd.to_numeric(burst["pulse"], errors="coerce").to_numpy(float)
        last = burst["condition"].map({name: crosstalk.BURST_PULSES * (2 if _variant(name) in (3, 4) else 1)
                                       for name in names}).to_numpy(float)
        with np.errstate(invalid="ignore"):
            wrong = ~((number == np.round(number)) & (number >= 1) & (number <= last))
        if wrong.any():
            shown = sorted({f"{c} pulse {p}" for c, p in zip(burst["condition"][wrong], burst["pulse"][wrong])})
            raise ValueError(f"not a pulse of its burst: {', '.join(shown[:4])} (a burst's pulses are 1 to "
                             f"{crosstalk.BURST_PULSES}, or 1 to {2 * crosstalk.BURST_PULSES} where the leads take "
                             f"turns)")
    traces = _block_traces(data, pair) if len(data) else {}
    leads = sorted({lead for condition, pulse, lead in traces if condition in names and pulse is not None})
    if not leads:
        raise ValueError(f"the table holds no pulse of a burst{rate}_v condition for {pair}")
    return study, block, targets, data, traces, leads


def _burst_titles(targets: dict) -> dict:
    #a burst variant in words: who fires
    a, b = _voice_name("A", targets), _voice_name("B", targets)
    return {1: f"{a} fires", 2: f"{b} fires", 3: f"taking turns, {a} first", 4: f"taking turns, {b} first",
            5: "both fire together"}


def _single_ends(traces: dict, leads: list, until: float) -> str:
    #what a burst page says when a gray single stops before the page does (until, ms after the last pulse): its
    #waveform is shorter than what follows a burst
    ends = sorted({round(float(t[-1])) for (condition, pulse, lead), (t, _) in traces.items()
                   if pulse is None and lead in leads and len(t) and t[-1] < until})
    if not ends:
        return ""
    return (f" The single's waveform ends at {ends[0]:g} ms." if len(ends) == 1
            else f" The singles' waveforms end at {ends[0]:g} to {ends[-1]:g} ms.")


def _joined_hide(hide_ms, gap_ms: float) -> None:
    """
    Checks the hidden span of a page that joins pulses. Each pulse is drawn until the next one's waveform starts,
    STARTS_MS before that pulse (gap_ms after its own), and is hidden around its own pulse only
    Raises ValueError for a span that starts before a waveform does or ends after the next one starts: samples of
        one pulse would then show inside the pale band of another
    """
    low, high = float(hide_ms[0]), float(hide_ms[1])
    if not -STARTS_MS <= low <= high <= gap_ms - STARTS_MS:
        raise ValueError(f"hide_ms must start no earlier than {-STARTS_MS:g} ms (where a pulse's waveform starts) and "
                         f"end no later than {gap_ms - STARTS_MS:.2f} ms (where the next pulse's starts), not "
                         f"{hide_ms!r}")


def _turn_delay_ms(clock: dict, traces: dict, name: str, lead: str, pulses: int, delay: float,
                   singles: tuple) -> float:
    """
    Where the second voice's pulse sits in a cycle of a burst that takes turns, on the clock of the first voice's
    pulse: the programmed delay, moved by (the clock of an even pulse - the clock of an odd pulse). Each voice's
    pulses are lined up on that voice's single (preprocess_dbs trim_reference), so every cycle has the same answer
    singles: (the first voice's single, the second voice's). Where the table has no pulse of one voice, that
    voice's single stands in for it (it has the same clock), so a cycle sits where it does on the whole page
    Raises ValueError for a clock that is missing, or pulses of one voice lined up on more than one clock
    """
    odd = [(name, k, lead) for k in range(1, pulses + 1, 2) if (name, k, lead) in traces]
    even = [(name, k, lead) for k in range(2, pulses + 1, 2) if (name, k, lead) in traces]
    odd, even = odd or [(singles[0], None, lead)], even or [(singles[1], None, lead)]
    shifts = ({round(_clock_shift_ms(clock, key, odd[0]), 9) for key in even}
              | {round(_clock_shift_ms(clock, even[0], key), 9) for key in odd})
    if len(shifts) > 1:
        raise ValueError(f"clocks has the pulses of one voice of {name} on {lead} lined up on more than one sample: "
                         f"a cycle can't be put together")
    return delay + shifts.pop()


def crosstalk_burst_lf_page(data, pair: str, clocks, *, tail_ms: float = TAIL_MS, hide_ms=HIDE_MS,
                            spread: float = SPREAD, title=None) -> Figure:
    """
    One channel's low-frequency bursts (43 Hz) for one patient, pulse by pulse: per recording lead a row of stacked
    panels with a strip under each, and a column per variant (lead 1 fires, lead 2 fires, taking turns with lead 1
    first, taking turns with lead 2 first, both together)
    Input: data: rows of crosstalk.crosstalk_waveforms for one block of one patient, with the singles and the
        burstlf conditions in it (other conditions and channels are passed over); pair: the channel, as pair_name
        has it ("c6-c5"); clocks: crosstalk.crosstalk_clocks of the same block, read only where the table holds a
        burst that takes turns; tail_ms: how long the strip follows the last pulse; hide_ms: the span hidden around
        each pulse; spread: the step between stacked rows, in typical sizes; title: the page's title
    Returns: the Figure. In a stacked panel each row is one cycle of the burst, the first on top, against the time
        in the cycle:
        - one voice (or both together): the cycle is one pulse, drawn until the next pulse's waveform starts
          (STARTS_MS before the next pulse, one period after this one)
        - taking turns: the cycle is one pulse of each voice. The first voice's pulse is at 0, drawn until the
          other's waveform starts. The other voice's is at the programmed delay (crosstalk.BURST_DELAYS_MS), moved
          onto the first voice's clock (crosstalk_clocks), drawn until the next cycle's waveform starts, one
          period after this cycle's. So a row shows each moment of its cycle once
        - gray behind each pulse is the single of the voice that fired it, alone, put on that pulse, from the end
          of its own hidden span
        A lead's stacked panels share one step (spread times typical_size of what they show in blue) and the last
        has a scale bar. A trace is cut only where it is more than two rows from its own zero line (draw_stack),
        and the small print says how many were
        The strip under a panel is what follows the burst: the last pulse's whole waveform up to tail_ms, in mV,
        with the single of that pulse's voice in gray. A lead's strips share their y limits (15% over the largest
        size shown in blue). Gray sets no limit: a single larger than that runs off its strip
    Nothing is added, subtracted or scaled. A pulse the table doesn't have leaves its place empty. A panel with no
    pulse of its burst, and a strip with no last pulse, say "no waveform"
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one block in the table, a
        pair the table doesn't hold, no burstlf pulse in the table, a pulse number that isn't one of its burst's,
        two traces under one name, a spread that isn't a number above zero, a hidden span that starts before a
        waveform does or runs into the next pulse's (_joined_hide), or a clock missing where the leads take turns
    """
    if not _above_zero(spread):
        raise ValueError(f"spread must be a number above zero, not {spread!r}")
    study, block, targets, data, traces, leads = _burst_setup(data, pair, "lf")
    period, delay, count = crosstalk.BURST_PERIODS_MS["lf"], crosstalk.BURST_DELAYS_MS["lf"], crosstalk.BURST_PULSES
    _joined_hide(hide_ms, period)
    xlim, tail_xlim = (-STARTS_MS, period - 1.5), (-STARTS_MS, tail_ms)
    clock, columns, tails, steps, limits = None, {}, {}, {}, {}
    for lead in leads:
        for variant in (1, 2, 3, 4, 5):
            name, turns = f"burstlf_{variant}", variant in (3, 4)
            first, second = (SINGLE_OF_VOICE[voice] for voice in _voices(variant))
            other = delay if turns else None
            if turns and any((name, k, lead) in traces for k in range(1, 2 * count + 1)):
                clock = _block_clocks(clocks, study, block, pair) if clock is None else clock
                other = _turn_delay_ms(clock, traces, name, lead, 2 * count, delay, (first, second))
                _joined_hide(hide_ms, min(other, period - other))
            rows = []
            for k in range(1, count + 1):
                #(the pulse, where it sits in the cycle, its voice's single, where the next waveform starts on this
                #pulse's own clock). The first voice fires again one period after its last pulse, so the second
                #voice's pulse runs until STARTS_MS before that: the clock move comes back out of what is left
                parts = ([(2 * k - 1, 0.0, first, other - STARTS_MS),
                          (2 * k, other, second, period - other - STARTS_MS)]
                         if turns else [(k, 0.0, first, period - STARTS_MS)])
                row = {"label": str(k), "lines": [], "behind": []}
                for pulse, at, single, end in parts:
                    if (name, pulse, lead) not in traces:
                        continue
                    t, v = traces[name, pulse, lead]
                    keep = t <= end
                    row["lines"].append((t[keep] + at, hide_pulses(t, v, (0.0,), hide_ms)[keep]))
                    if (single, None, lead) in traces:
                        ts, vs = traces[single, None, lead]
                        shown = (ts > hide_ms[1]) & (ts <= end)
                        row["behind"].append((ts[shown] + at, vs[shown]))
                rows.append(row)
            columns[lead, variant] = (rows, (0.0, other) if turns else (0.0,))
            tails[lead, variant] = (traces.get((name, 2 * count if turns else count, lead)),
                                    traces.get((second, None, lead)))
        lines = [line for variant in (1, 2, 3, 4, 5) for row in columns[lead, variant][0] for line in row["lines"]]
        steps[lead] = spread * typical_size(lines, xlim)
        if not (np.isfinite(steps[lead]) and steps[lead] > 0):
            raise ValueError(f"{lead} has no burst pulse of {pair} that isn't flat inside {xlim[0]:g} to "
                             f"{xlim[1]:g} ms to size the stack from")
        after = [(t, hide_pulses(t, v, (0.0,), hide_ms)) for t, v in
                 (tails[lead, variant][0] for variant in (1, 2, 3, 4, 5) if tails[lead, variant][0] is not None)]
        largest = typical_size(after, tail_xlim, percent=100.0)
        limits[lead] = 1.15 * largest if np.isfinite(largest) and largest > 0 else 1.0
    titles = _burst_titles(targets)
    fig = _new_figure(17, 6.5 * len(leads), PAGE_STYLE["figure.dpi"], PAGE_STYLE["figure.facecolor"])
    try:
        with matplotlib.rc_context(PAGE_STYLE):
            grid = fig.add_gridspec(2 * len(leads), 5, height_ratios=[4, 1.2] * len(leads))
            drawn = []
            for r, lead in enumerate(leads):
                words = _lead_words(lead, targets)
                for k, variant in enumerate((1, 2, 3, 4, 5)):
                    rows, pulses = columns[lead, variant]
                    ax = fig.add_subplot(grid[2 * r, k])
                    drawn.append(draw_stack(ax, rows, steps[lead], xlim=xlim, pulses_ms=pulses, hide_ms=hide_ms))
                    if not any(row["lines"] for row in rows):
                        ax.text(0.5, 0.5, "no waveform", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                    ax.tick_params(labelleft=(k == 0))
                    ax.set_xlabel("time in the cycle (ms)", fontsize=8)
                    if r == 0:
                        ax.set_title(titles[variant])
                    if k == 0:
                        ax.set_ylabel(f"recorded on {'' if words.startswith('lead ') else 'the '}{words}\n"
                                      f"cycle of the burst")
                    if k == 4:
                        _scale_bar(ax, steps[lead], spread, xlim)
                    strip = fig.add_subplot(grid[2 * r + 1, k])
                    strip.axvspan(*hide_ms, color=BAND_COLOR, zorder=0, linewidth=0, gid="hidden")
                    strip.axhline(0, color=GRID_COLOR, linewidth=0.8, zorder=1, gid="zero")
                    last, single = tails[lead, variant]
                    if last is None: #no last pulse: its single alone would read as what followed the burst
                        strip.text(0.5, 0.5, "no waveform", transform=strip.transAxes, ha="center", va="center",
                                   color=MARK_COLOR)
                    else:
                        if single is not None:
                            ts, vs = single
                            shown = (ts > hide_ms[1]) & (ts <= tail_ms)
                            strip.plot(ts[shown], vs[shown], color=BEHIND_COLOR, linewidth=1.1, zorder=2,
                                       gid="behind")
                        t, v = last
                        keep = t <= tail_ms
                        strip.plot(t[keep], hide_pulses(t, v, (0.0,), hide_ms)[keep], color=DATA_COLOR,
                                   linewidth=1.5, zorder=3, gid="trace")
                    strip.set_xlim(tail_xlim)
                    strip.set_ylim(-limits[lead], limits[lead])
                    strip.set_xlabel("time after the last pulse (ms)", fontsize=8)
                    strip.tick_params(labelleft=(k == 0))
                    if k == 0:
                        strip.set_ylabel("after the\nburst (mV)")
            rate = f"{1000 / period:.0f} Hz"
            _finish_page(fig, title if title is not None
                         else f"{study} {block}: low-frequency bursts ({rate}), channel {_short_pair(pair)}",
                         [_small_print(study, data, hide_ms),
                          "Each row is one cycle of the burst." + _single_ends(traces, leads, tail_ms)
                          + _cut_note(drawn)],
                         ("the burst, pulse by pulse", "the single pulse of the same voice, alone"))
            fig.draw_without_rendering()
    except Exception:
        plt.close(fig)
        raise
    return fig


def crosstalk_burst_hf_page(data, pair: str, *, tail_ms: float = TAIL_MS, hide_ms=HIDE_MS, title=None) -> Figure:
    """
    One channel's high-frequency bursts (130 Hz) for one patient, the pulses joined in the order they were given
    and followed after the last: a row of panels per recording lead and a column per variant (lead 1 fires, lead 2
    fires, taking turns with lead 1 first, taking turns with lead 2 first, both together)
    Input: data: rows of crosstalk.crosstalk_waveforms for one block of one patient, with the singles and the
        bursthf conditions in it (other conditions and channels are passed over); pair: the channel, as pair_name
        has it ("c6-c5"); tail_ms: how long to follow the last pulse; hide_ms: the span hidden around each pulse;
        title: the page's title
    Returns: the Figure. Time 0 is the last pulse of the burst. In a panel:
        - one voice (or both together): pulse k of 10 is put (k - 10) periods before 0 (crosstalk.BURST_PERIODS_MS)
          and drawn until the next pulse's waveform starts, the last one up to tail_ms. Each pulse was averaged on
          its own, so small steps can appear where two meet
        - taking turns: only the last of the 20 pulses is drawn, from time 0 on. The block files hold no other (the
          time to the other voice's pulse is too short for preprocess_dbs to baseline an average). The 2 ms stored
          before the last pulse are left out: they begin inside the hidden span of the pulse before, which isn't
          drawn, and end inside this pulse's own. With the default hide_ms, 0.35 ms between the two (1.35 to 1 ms
          before the last pulse) could be shown and is left out with them
        - gray is the single of the voice that fired last, alone, at time 0, from the end of its own hidden span
        - marks along the top are the pulses, at their programmed times before the last (a voice's pulses one
          period apart, the second voice crosstalk.BURST_DELAYS_MS after the first): dark where the pulse is
          drawn, gray where it isn't, and the panel says why. A mark of the other voice is not moved onto the last
          pulse's clock (its artifact sits up to a few samples from it)
        A lead's panels share their y limits: 30% over the 99.5th percentile of what they show in blue
        (typical_size), so a swing at a join can run off the panel. Gray sets no limit, and can run off it too
    Nothing is added, subtracted or scaled, and no waveform has to be moved onto another's clock: everything in a
        panel that is laid over something else was lined up on the same voice's single
    A panel with no pulse to draw says "no waveform"
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one block in the table, a
        pair the table doesn't hold, no bursthf pulse this page draws in the table (where the leads take turns
        that is the last), a pulse number that isn't one of its burst's, a hidden span that starts before a
        waveform does or runs into the next pulse's (_joined_hide), or two traces under one name
    """
    study, block, targets, data, traces, leads = _burst_setup(data, pair, "hf")
    period, delay, count = crosstalk.BURST_PERIODS_MS["hf"], crosstalk.BURST_DELAYS_MS["hf"], crosstalk.BURST_PULSES
    _joined_hide(hide_ms, period)
    #from 2 ms before the first pulse of a burst that takes turns (9 periods and a delay before the last), out to a
    #whole ms
    xlim = (-(float(np.ceil((count - 1) * period + delay)) + STARTS_MS), tail_ms)
    panels, limits = {}, {}
    for lead in leads:
        for variant in (1, 2, 3, 4, 5):
            name, turns = f"bursthf_{variant}", variant in (3, 4)
            #pulse 1 first, the last at 0. Taking turns, an even pulse is the second voice's, whole periods before
            #the last, and an odd one is the first voice's, the delay before the even pulse of its cycle
            times = ([((n + 1) // 2 - count) * period - (delay if n % 2 else 0.0) for n in range(1, 2 * count + 1)]
                     if turns else [(k - count) * period for k in range(1, count + 1)])
            blue, there, absent = [], [], []
            for number, at in enumerate(times, start=1):
                last = number == len(times)
                if (name, number, lead) not in traces or (turns and not last):
                    absent.append(at)
                    continue
                t, v = traces[name, number, lead]
                keep = (t <= (tail_ms if last else period - STARTS_MS)) & ((t > 0) if turns else True)
                blue.append((t[keep] + at, hide_pulses(t, v, (0.0,), hide_ms)[keep]))
                there.append(at)
            if not blue: #nothing of this burst to draw: marks and a single alone would read as a burst with no answer
                panels[lead, variant] = ([], None, [], [], None)
                continue
            stored = [number for number in range(1, len(times)) if (name, number, lead) in traces]
            note = ("" if not absent else "earlier pulses are not in the block file" if turns and not stored
                    else "earlier pulses are not drawn" if turns else "a gray mark: that pulse has no waveform here")
            gray = None
            second = SINGLE_OF_VOICE[_voices(variant)[1]]
            if (second, None, lead) in traces:
                ts, vs = traces[second, None, lead]
                shown = (ts > hide_ms[1]) & (ts <= tail_ms)
                gray = (ts[shown], vs[shown])
            panels[lead, variant] = (blue, gray, there, absent, note)
        size = typical_size([line for variant in (1, 2, 3, 4, 5) for line in panels[lead, variant][0]], xlim,
                            percent=99.5)
        limits[lead] = 1.3 * size if np.isfinite(size) and size > 0 else 1.0
    if not any(panel[0] for panel in panels.values()):
        raise ValueError(f"the table holds no pulse of a bursthf_v condition that this page draws for {pair} (where "
                         f"the leads take turns that is the last pulse, {2 * count}, only)")
    titles = _burst_titles(targets)
    fig = _new_figure(17, 3.75 * len(leads), PAGE_STYLE["figure.dpi"], PAGE_STYLE["figure.facecolor"])
    try:
        with matplotlib.rc_context(PAGE_STYLE):
            axes = fig.subplots(len(leads), 5, sharex=True, squeeze=False)
            for r, lead in enumerate(leads):
                limit = limits[lead]
                for k, variant in enumerate((1, 2, 3, 4, 5)):
                    blue, gray, there, absent, note = panels[lead, variant]
                    ax = axes[r, k]
                    for at in there:
                        ax.axvspan(at + hide_ms[0], at + hide_ms[1], color=BAND_COLOR, zorder=0, linewidth=0,
                                   gid="hidden")
                    ax.axhline(0, color=GRID_COLOR, linewidth=0.8, zorder=1, gid="zero")
                    if gray is not None:
                        ax.plot(*gray, color=BEHIND_COLOR, linewidth=1.1, zorder=2, gid="behind")
                    for t, v in blue:
                        ax.plot(t, v, color=DATA_COLOR, linewidth=1.5, zorder=3, gid="trace")
                    for times, color, gid in ((absent, BEHIND_COLOR, "absent"), (there, INK_COLOR, "pulse")):
                        ax.plot(times, [0.92 * limit] * len(times), linestyle="none", marker="|", color=color,
                                markersize=6, gid=gid)
                    if note is None:
                        ax.text(0.5, 0.5, "no waveform", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                    elif note:
                        ax.text(xlim[0] + 2, -0.94 * limit, note, fontsize=7.5, color=MARK_COLOR, va="bottom",
                                gid="absent")
                    ax.set_xlim(xlim)
                    ax.set_ylim(-limit, limit)
                    ax.tick_params(labelleft=(k == 0))
                    if r == 0:
                        ax.set_title(titles[variant])
                    if r == len(leads) - 1:
                        ax.set_xlabel("time after the last pulse (ms)")
                words = _lead_words(lead, targets)
                axes[r, 0].set_ylabel(f"recorded on {'' if words.startswith('lead ') else 'the '}{words} (mV)")
            rate = f"{1000 / period:.0f} Hz"
            _finish_page(fig, title if title is not None
                         else f"{study} {block}: high-frequency bursts ({rate}), channel {_short_pair(pair)}",
                         [_small_print(study, data, hide_ms),
                          "Marks along the top are the pulses. Pulses are joined in the order delivered, so steps can "
                          "appear at the joins." + _single_ends(traces, leads, tail_ms)],
                         ("the burst and what follows it", "the single pulse alone, at the last pulse"))
            fig.draw_without_rendering()
    except Exception:
        plt.close(fig)
        raise
    return fig


#the increment figures

#a stim contact keeps its color in every figure (the first three fixed slots)
STIM_COLORS = {"stim2": CATEGORICAL[0], "stim3": CATEGORICAL[1], "stim4": CATEGORICAL[2]}
#the room at each end of the depth axis of increment_measure_grid, in steps between depths: left of the first depth
#it holds the "n" that names the row of counts, also where that depth's count has two digits and there are seven
DEPTH_ENDS = 0.7


def _numbered(name, kind: str):
    #the number in a label like depth3 or stim2 (kind: "depth", "stim"). None for any other name
    found = re.fullmatch(rf"{kind}(\d+)", str(name))
    return int(found[1]) if found else None


def _number_order(name, kind: str) -> tuple:
    #depth2 before depth10: by the number in the name. Any other name after them, by name
    number = _numbered(name, kind)
    return (0, number, "") if number is not None else (1, 0, str(name))


def _stim_name(stim) -> str:
    #stim2 -> "contact 2". Any other name as it is
    number = _numbered(stim, "stim")
    return str(stim) if number is None else f"contact {number}"


def _stim_colors(stims: list) -> dict:
    #a color for every stim contact of a figure: its own (STIM_COLORS), or for another name a fixed slot not taken
    free = [color for color in CATEGORICAL if color not in STIM_COLORS.values()]
    other = [stim for stim in stims if stim not in STIM_COLORS]
    if len(other) > len(free):
        raise ValueError(f"{len(other)} stim contacts besides stim2, stim3 and stim4, and {len(free)} colors left "
                         f"for them: draw fewer in one figure")
    return {**STIM_COLORS, **dict(zip(other, free))}


def _increment_setup(data, what: str, columns, depths) -> tuple:
    """
    What both increment figures check before anything else
    Input: data: an increment table; what: the figure's name, for the messages; columns: the label columns the
        figure draws one value of; depths: the depths asked for, or None for all
    Returns: ({column: its one value}, the rows of the depths drawn, the depths in order). A stage or stimulating
        column, when the table has one, has to hold one value too. Depths go by the number in their name (depth2
        before depth10), other names after them
    Raises ValueError for a column missing, no rows, a column that holds two values (a figure draws one increment,
        one recording lead, one branch, one condition) or none, a row with no depth, stim contact or channel, no
        depth asked for, a depth asked for twice or that the table doesn't hold, or two depths drawn that have the
        same number (depth1 and depth01)
    """
    for column in ("depth", "stim_contact", "channel", *columns):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    one = {}
    for column in (*columns, *(c for c in ("stage", "stimulating") if c in data.columns)):
        held = _distinct(data[column])
        if len(held) != 1:
            raise ValueError(f"{what} draws one {column}, and this table holds {len(held)} "
                             f"({', '.join(map(str, held[:4]))}): pick one")
        if held[0] is None and column in columns:
            raise ValueError(f"the rows have no {column}: every row needs one")
        one[column] = held[0]
    for column in ("stim_contact", "channel"):
        _labels(data, column)
    held = sorted(_labels(data.drop_duplicates("depth"), "depth"), key=lambda depth: _number_order(depth, "depth"))
    depths = held if depths is None else list(depths)
    if not depths:
        raise ValueError("no depth asked for")
    twice = sorted({str(depth) for depth in depths if depths.count(depth) > 1})
    if twice:
        raise ValueError(f"{', '.join(twice)} is asked for twice")
    missing = [str(depth) for depth in depths if depth not in held]
    if missing:
        raise ValueError(f"no rows for {', '.join(missing)} (the table holds: {', '.join(map(str, held))})")
    numbers = [_numbered(depth, "depth") for depth in depths]
    same = sorted(str(depth) for depth, number in zip(depths, numbers)
                  if number is not None and numbers.count(number) > 1)
    if same:
        raise ValueError(f"{', '.join(same)} have the same number, and a depth is drawn by its number: rename one")
    return one, data[data["depth"].isin(depths)], depths


def _take_name(block, increment, depth, retake=None) -> str:
    #what a block's name says after its increment and depth: "increment2_depth5_v2" -> "v2", a take, or whatever
    #else sets the block apart (a contact, a note). "" for the plain name. A block named another way goes by its
    #retake mark, when the table has one
    plain, block = f"increment{increment}_{depth}", str(block)
    if block == plain:
        return ""
    if block.startswith(f"{plain}_"):
        return block[len(plain) + 1:]
    return "" if retake is None or pd.isna(retake) else str(retake).strip()


def _fit_title(fig, title) -> None:
    #keeps a title inside its figure and clear of a legend beside the panels, so a figure of one or two columns
    #still says what it shows. A title that runs into a legend on its right is centered on the room left of that
    #legend. A title wider than its room is broken into lines between words, and the lines are shortened until the
    #widest fits or a line is down to its longest word. The figure has to be laid out already, and is laid out
    #again when the title changes
    box, room = title.get_window_extent(), fig.bbox.width
    beside = [legend.get_window_extent() for legend in fig.legends]
    edges = [held.x0 for held in beside
             if (held.x0 + held.x1) / 2 > room / 2 and held.y1 > box.y0 and box.x1 > held.x0]
    moved = bool(edges)
    if moved:
        room = min(edges)
        title.set_x(room / 2 / fig.bbox.width)
    lines = title.get_text().split("\n")
    chars = max(len(line) for line in lines)
    word = max((len(word) for line in lines for word in line.split()), default=1)
    while box.width > 0.94 * room and chars > word:
        chars = max(word, min(chars - 1, int(chars * 0.94 * room / box.width)))
        title.set_text("\n".join(piece for line in lines
                                 for piece in textwrap.wrap(line, chars, break_long_words=False,
                                                            break_on_hyphens=False) or [""]))
        fig.draw_without_rendering()
        box, moved = title.get_window_extent(), False
    if moved:
        fig.draw_without_rendering()


def _increment_words(one: dict, lead_words: str) -> str:
    #what an increment figure's title says after the patient or the measure: the condition, the branch when it
    #isn't the de-artifacted one, the lead that recorded and whether it is the one that stimulates
    branch = {"deartifacted": "", "not_deartifacted": ", not de-artifacted"}.get(one["branch"], f", {one['branch']}")
    stimulating = one.get("stimulating")
    role = ""
    if isinstance(stimulating, (bool, np.bool_)):
        role = ", the lead that stimulates" if stimulating else " while the other lead stimulates"
    return f"{one['condition']}{branch}: recorded on {lead_words}{role}"


def increment_grid(data, depths=None, *, xlim=XLIM_MS, ylim=None, sharey: str = "column", title=None,
                   panel_size=(2.3, 1.4)) -> Figure:
    """
    One patient's increment waveforms depth by depth: a row per depth, a column per recording channel, and in each
    panel a line per stimulating contact (draw_waveforms)
    Input: data: rows of merge.increment_waveforms for one patient, one increment, one recording lead, one branch
        and one condition, with one take of every stim contact at a depth; depths: the rows, in order (default:
        every depth in the table, by its number); xlim: the time window in ms; ylim: None (from sharey), a number
        or (low, high) for every panel, or {pair: number or (low, high)} for each column; sharey, used when ylim
        is None: "column" (a channel's panels share limits, PAD over the largest response_limit in the column, so
        sizes compare down the depths), "all" (one for the whole figure) or "none" (each panel its own, so every
        shape shows and sizes don't compare); title: the figure's title; panel_size: (width, height) of one panel
        in inches
    Returns: the Figure. Columns are the channels in the table, her ERNA pairs in her order. A row's label is its
        depth, with what the block's name says after its depth when that is anything ("depth 1 (v2)" for
        increment1_depth1_v2), or the contacts that come from such a block when only some do ("v2: contact 4").
        A stim contact keeps its color in every panel (STIM_COLORS). The title says the patient, the increment,
        the condition, the lead that recorded and whether that lead is the one stimulating, on more lines where
        the figure is narrow. A panel with no rows says "no waveform"
    On the lead that stimulates, a pair of the lower ring is recorded only while the contact that isn't in it
    stimulates, so its column has one line. Time 0 is where preprocess_dbs lined the waveform up: the artifact's
    peak as it found it, the same time 0 as the measures'. In the de-artifacted branch every condition is cut at
    its single's peak, so a condition that was lined up on another feature of the artifact is not exactly at 0
    (preprocess_dbs warns of it in the block's file). Every waveform has one pulse in it. A pair's
    ("paired_<gap>_1") is preprocess_dbs's estimate of what its second pulse did: in both branches the single is
    taken off the pair and the pair is moved back by its gap, so time 0 is the second pulse and the gap in the
    name is not a time in the waveform. The limits are read 3 to 20 ms after the pulse (response_limit): what is
    left of the artifact before that runs off the panel, also in the de-artifacted branch
    A depth can be spread over two blocks that hold different stim contacts (in the real tables the second file,
    mostly named v2, goes on where the first stopped): the row draws both. Two blocks with the same stim contact
    at one depth are two takes of it, and the caller picks one
    Nothing is averaged or combined: every line is one waveform of the table
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one patient, increment,
        recording lead, branch or condition, or rows with none, a stim contact with more than one block at a depth
        (two takes: the message names the blocks), a depth asked for twice or that the table doesn't hold, an
        unknown sharey, a ylim dict without one of the channels, a column or figure with no response to set its
        limits from, more stim contacts than colors, or anything draw_waveforms refuses
    """
    for column in ("block", "time_ms", "value_mV"):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    one, data, depths = _increment_setup(data, "increment_grid",
                                         ("study_id", "increment", "lead", "branch", "condition"), depths)
    if sharey not in ("column", "all", "none"):
        raise ValueError(f"sharey must be 'column', 'all' or 'none', not {sharey!r}")
    #one take of every stim contact at a depth, and each row's name: its depth, and which contacts come from a block
    #whose name says more than its depth
    takes = data[["depth", "stim_contact", "block", *(["retake"] if "retake" in data.columns else [])]]
    takes = takes.drop_duplicates(["depth", "stim_contact", "block"])
    names = {}
    for depth in depths:
        rows = takes[takes["depth"] == depth]
        marked = {}
        for stim in sorted(pd.unique(rows["stim_contact"]), key=lambda stim: _number_order(stim, "stim")):
            mine = rows[rows["stim_contact"] == stim]
            if len(mine) > 1:
                raise ValueError(f"{depth} {_stim_name(stim)} has {len(mine)} blocks "
                                 f"({', '.join(sorted(map(str, mine['block'])))}): a line is one take, so pick one")
            mark = _take_name(mine["block"].iloc[0], one["increment"], depth,
                              mine["retake"].iloc[0] if "retake" in mine else None)
            if mark:
                marked.setdefault(mark, []).append(_stim_name(stim))
        number = _numbered(depth, "depth")
        lines = [str(depth) if number is None else f"depth {number}"]
        for mark, contacts in marked.items():
            if len(contacts) == rows["stim_contact"].nunique():
                lines[0] += f" ({mark})"
            else:
                lines.append(f"{mark}: {', '.join(contacts)}")
        names[depth] = "\n".join(lines)
    data = data.assign(_pair=data["channel"].map(pair_name))
    pairs = sorted(pd.unique(data["_pair"]), key=_pair_order)
    if isinstance(ylim, dict) and any(pair not in ylim for pair in pairs):
        raise ValueError(f"ylim has no limit for {', '.join(pair for pair in pairs if pair not in ylim)}")
    stims = sorted(pd.unique(data["stim_contact"]), key=lambda stim: _number_order(stim, "stim"))
    colors = _stim_colors(stims)
    held = {key: part.drop(columns="_pair") for key, part in data.groupby(["depth", "_pair"], sort=False)}
    cells = {(depth, pair): held.get((depth, pair)) for depth in depths for pair in pairs}
    #each panel's limits: given, or from the largest response of the panels that share them
    sizes = {key: np.nan if cell is None else response_limit(cell) for key, cell in cells.items()}
    limits = {}
    for (depth, pair), size in sizes.items():
        if ylim is not None:
            limits[depth, pair] = _limits(ylim[pair] if isinstance(ylim, dict) else ylim, np.nan, "")
        elif sharey == "none":
            limits[depth, pair] = None if cells[depth, pair] is None else _limits(None, size, f"{depth} {pair}")
        else:
            shared = [s for (_, other), s in sizes.items() if (other == pair or sharey == "all") and np.isfinite(s)]
            limits[depth, pair] = _limits(None, max(shared, default=np.nan),
                                          pair if sharey == "column" else "the figure")
    lead_words = _lead_name(one["lead"], _lead_targets(data))
    #panels are linked where their limits are the same, so a zoom in a notebook moves all of them together
    linked = "col" if ylim is not None or sharey == "column" else (sharey == "all")
    fig = _new_figure(panel_size[0] * len(pairs) + 1.6, panel_size[1] * len(depths) + 1.1)
    try:
        with matplotlib.rc_context(STYLE):
            axes = fig.subplots(len(depths), len(pairs), squeeze=False, sharex=True, sharey=linked)
            for r, depth in enumerate(depths):
                for k, pair in enumerate(pairs):
                    ax, cell = axes[r, k], cells[depth, pair]
                    if cell is not None:
                        order = sorted(pd.unique(cell["stim_contact"]), key=lambda stim: _number_order(stim, "stim"))
                        draw_waveforms(ax, cell, "stim_contact", order=order,
                                       colors={stim: colors[stim] for stim in order},
                                       labels={stim: _stim_name(stim) for stim in order}, xlim=xlim,
                                       ylim=limits[depth, pair], xlabel=None, ylabel=None)
                    else:
                        ax.text(0.5, 0.5, "no waveform", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                        ax.set_xlim(xlim)
                        if limits[depth, pair] is not None:
                            ax.set_ylim(limits[depth, pair])
                    if r == 0:
                        ax.set_title(pair)
                    if k == 0:
                        ax.set_ylabel(f"{names[depth]}\nmV")
            pair = str(one["condition"]).startswith("paired_") #its second pulse is the one at time 0
            fig.supxlabel(f"time after the {'second ' if pair else ''}pulse (ms)")
            said = fig.suptitle(title if title is not None else
                                f"{one['study_id']} increment {one['increment']}, "
                                f"{_increment_words(one, lead_words)}")
            fig.legend(handles=[Line2D([], [], color=colors[stim], label=_stim_name(stim)) for stim in stims],
                       loc="outside right upper", title="stimulating")
            fig.draw_without_rendering() #lays the figure out and makes its ticks now, while STYLE is in force
            _fit_title(fig, said)
    except Exception:
        plt.close(fig) #a figure that was refused part way isn't left open to show up half drawn
        raise
    return fig


def _lead_of_patients(data, lead) -> str:
    #a recording lead for a figure of many patients: "lead 1 (STN)" when every patient's sits in one target,
    #"lead 1 (GPi in 3 patients, STN in 15)" when they differ, so a mean isn't read as one target's, and "lead 1"
    #when the table doesn't say. A patient the table gives no target for is counted too ("no target given for 1")
    name = _lead_name(lead, {})
    if "target" not in data.columns:
        return name
    held = data[["study_id", "target"]].drop_duplicates()
    held = held.assign(target=held["target"].fillna("").astype(str).str.strip().str.lower())
    named = held[held["target"] != ""]
    counts = named.groupby("target")["study_id"].nunique()
    if len(counts) == 0:
        return name
    blank = len(set(held["study_id"]) - set(named["study_id"]))
    words = [TARGET_NAMES.get(target, target.upper()) for target in counts.index]
    if len(counts) == 1 and not blank:
        return f"{name} ({words[0]})"
    parts = [f"{words[0]} in {counts.iloc[0]} patient{'' if counts.iloc[0] == 1 else 's'}"]
    parts += [f"{word} in {n}" for word, n in zip(words[1:], counts.iloc[1:])]
    return f"{name} ({', '.join(parts + ([f'no target given for {blank}'] if blank else []))})"


def increment_measure_grid(data, value: str = "rms", depths=None, *, ylabel=None, title=None, colors=None,
                           sharey: str = "row", panel_size=(1.9, 1.9)) -> Figure:
    """
    One increment measure across patients, by depth: a row per stimulating contact, a column per recording channel,
    and in each panel every patient's value joined by a line down the depths, with the mean of the patients
    (draw_patient_lines)
    Input: data: rows of an increment measure table (the release's erna_mV.csv or erna_z.csv, or one units of
        merge_blocks) for one increment, one recording lead, one branch and one condition: one row per (patient,
        depth, stim contact, channel); value: the measure's column (rms, n_peaks, freq, latencies_1, amplitudes_1,
        coastline ...); depths: the x axis, in order (default: every depth in the table, by its number); ylabel:
        what the value is, with its units (default: the column's name. The table doesn't say whether it is in mV
        or z); title: the figure's title; colors: {patient: color} (default: with 8 patients or fewer each has a
        fixed color, in sorted order, and with more they are all one gray. A patient left out of a dict given is
        gray: {} for all gray, one entry to pick a patient out); sharey: "row" (a stim contact's panels share
        their y axis, so the channels compare along a row) or "none"; panel_size: (width, height) of one panel in
        inches
    Returns: the Figure. A tick is a depth's number. Columns are the channels in the table, her ERNA pairs in her
        order. The title says the increment, the measure, the condition, the lead that recorded (with its target,
        or how many patients have each target when they differ), whether that lead is the one stimulating, and how
        many patients are drawn, on more lines where the figure is narrow. A panel with no value at all says "no
        values": on the lead that stimulates, a pair of the lower ring is recorded only while the contact that
        isn't in it stimulates
    The patients are the ones with a row among the depths drawn, and each panel's counts are out of all of them.
    No value is combined: each stim contact and channel is its own panel, and every patient counts once in a mean.
    A patient with no value leaves a gap (no row at that depth, or NaN: not measured, see the table's reason
    column, or a measure the waveform doesn't have) and the mean is over the others, with the count written where
    it isn't everyone. Where the count changes from one depth to the next, the mean's slope also carries the change
    in who is counted (draw_patient_lines). The patients didn't all have the same depths recorded
    A depth's number is the label in the block's name, and nothing more: it is not a count of stops (one patient's
    first recorded depth can be depth 3, and another has a depth 0), the tables don't say where a depth is, and
    depths are not matched across patients by anatomy
    A patient's values at one depth and stim contact come from one block. Where the table has a block column, two
    blocks there are refused, also when they hold different channels: a panel row would mix two takes. Without the
    column only two rows for one channel can be seen
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one increment, recording
        lead, branch or condition, a row with no patient, depth, stim contact or channel, a depth asked for twice
        or that the table doesn't hold, an unknown sharey, a color matplotlib doesn't know, a patient with two
        blocks at one depth and stim contact (two takes: the message names the blocks), or two rows for one
        patient, depth, stim contact and channel (the message names the columns they differ in)
    """
    for column in (value, "study_id"):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    one, data, depths = _increment_setup(data, "increment_measure_grid",
                                         ("increment", "lead", "branch", "condition"), depths)
    if sharey not in ("row", "none"):
        raise ValueError(f"sharey must be 'row' or 'none', not {sharey!r}")
    _labels(data, "study_id")
    if "block" in data.columns: #one take a patient, depth and stim contact, whatever channels each block holds
        takes = data[["study_id", "depth", "stim_contact", "block"]].drop_duplicates()
        twice = takes[takes.duplicated(["study_id", "depth", "stim_contact"], keep=False)]
        if len(twice):
            study, depth, stim = twice.iloc[0][["study_id", "depth", "stim_contact"]]
            blocks = twice[(twice["study_id"] == study) & (twice["depth"] == depth)
                           & (twice["stim_contact"] == stim)]["block"]
            more = twice.drop_duplicates(["study_id", "depth", "stim_contact"]).shape[0] - 1
            raise ValueError(f"{study} {depth} {_stim_name(stim)} has {len(blocks)} blocks "
                             f"({', '.join(sorted(map(str, blocks)))})"
                             + (f", and {more} more like it" if more else "")
                             + ": a patient's values at a depth come from one take, so pick one")
    data = data.assign(_pair=data["channel"].map(pair_name))
    stims = sorted(pd.unique(data["stim_contact"]), key=lambda stim: _number_order(stim, "stim"))
    pairs = sorted(pd.unique(data["_pair"]), key=_pair_order)
    patients = sorted(set(_labels(data, "study_id")))
    if colors is None:
        colors = dict(zip(patients, CATEGORICAL)) if len(patients) <= len(CATEGORICAL) else {}
    colors = _patient_colors(patients, colors)
    ticks = {depth: str(depth) if _numbered(depth, "depth") is None else str(_numbered(depth, "depth"))
             for depth in depths}
    tables = {(stim, pair): _patient_table(data[(data["stim_contact"] == stim) & (data["_pair"] == pair)]
                                           .drop(columns="_pair"), "depth", value, depths, "study_id", patients)
              for stim in stims for pair in pairs}
    what = value if ylabel is None else ylabel
    fig = _new_figure(panel_size[0] * len(pairs) + 1.9, panel_size[1] * len(stims) + 1.1)
    try:
        with matplotlib.rc_context(STYLE):
            axes = fig.subplots(len(stims), len(pairs), squeeze=False, sharex=True,
                                sharey="row" if sharey == "row" else False)
            for r, stim in enumerate(stims):
                for k, pair in enumerate(pairs):
                    ax, table = axes[r, k], tables[stim, pair]
                    if table.notna().any(axis=None):
                        _draw_patient_table(ax, table, ticks, colors, mean=True, ends=DEPTH_ENDS)
                    else:
                        ax.text(0.5, 0.5, "no values", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                        ax.set_xticks(np.arange(len(depths)), [ticks[depth] for depth in depths])
                        ax.set_xlim(-DEPTH_ENDS, len(depths) - 1 + DEPTH_ENDS)
                    if r == 0:
                        ax.set_title(pair)
                    if k == 0:
                        ax.set_ylabel(f"stim {_stim_name(stim)}\n{what}")
                    if sharey == "none":
                        _room_for_counts([ax], [table])
                if sharey == "row":
                    _room_for_counts(axes[r], [tables[stim, pair] for pair in pairs])
            fig.supxlabel("depth")
            count = f"{len(patients)} patient{'' if len(patients) == 1 else 's'}"
            words = _increment_words(one, _lead_of_patients(data, one["lead"]))
            said = fig.suptitle(title if title is not None else
                                f"increment {one['increment']} {value}, {words}. {count}")
            _patient_legend(fig, patients, colors)
            fig.draw_without_rendering()
            _fit_title(fig, said)
    except Exception:
        plt.close(fig)
        raise
    return fig


#the stage 2 figures: one lead's channels laid out as the lead

#where each of her 12 stage 2 pairs sits: (row, column), row 0 at the top of the lead (contact 8) and row 4 at its
#tip (contact 1). The rows are the groups her stage 2 figures are built from (dbsrow in
#uh3_stage2_erp_plot_dashboard.R): 8 and the dorsal ring, the dorsal ring's pairs, the pairs from one ring to the
#other, the ventral ring's pairs, 1 and the ventral ring. Within a row the pairs are in her order. The pair of the
#two whole rings is in her dorsal-ventral group, so it sits at the end of that row, in a column of its own
LEAD_PLACES = {"c8-c567": (0, 1),
               "c5-c6": (1, 0), "c6-c7": (1, 1), "c7-c5": (1, 2),
               "c2-c5": (2, 0), "c3-c6": (2, 1), "c4-c7": (2, 2), "c567-c234": (2, 3),
               "c2-c3": (3, 0), "c3-c4": (3, 1), "c4-c2": (3, 2),
               "c1-c234": (4, 1)}
LEAD_ROWS = ("8 and the dorsal ring", "dorsal ring", "dorsal to ventral", "ventral ring", "1 and the ventral ring")
STAGE2_XLIM_MS = (-1.0, 25.0) #a stage 2 waveform starts 1 ms before its pulse. Shown to this long after the last
SHADES = ("Blues", 0.35, 1.0) #more lines than fixed colors: one hue, light to dark, from this part of the colormap
#a heatmap's colors: mV with its sign, blue under zero, red over it and white at zero, so the color says which way a
#value goes as well as how far
HEAT_CMAP = "RdBu_r"
NO_DATA_COLOR = "#c4c4c4" #a heatmap cell with no sample in it: past a waveform's end, or a row with no waveform
HEAT_TICKS = 8 #a heatmap names at most this many of its rows
GRID_SLACK = 0.02 #how far a sample may be from the time grid its heatmap's rows share, in steps of that grid


def _stage2_gap_ms(condition):
    #a stage 2 pair's gap in ms from its name (pair_isi5 -> 5.0, pair_isi0dot3 -> 0.3). None for any other condition
    condition = str(condition)
    if not condition.startswith("pair_isi"):
        return None
    found = re.fullmatch(r"pair_isi(\d+)(?:dot(\d+))?", condition)
    if not found:
        raise ValueError(f"{condition} is named as a pair, and its gap can't be read off the name")
    return float(f"{found[1]}.{found[2] or 0}")


def _numbered_order(name) -> tuple:
    #conditions in the order they are named and numbered: probe_2 before probe_10, pair_isi0dot8 before pair_isi5
    name = str(name)
    found = re.fullmatch(r"(.*?)(\d+)(?:dot(\d+))?", name)
    return (found[1], float(f"{found[2]}.{found[3] or 0}"), name) if found else (name, -1.0, name)


def _run_name(stim) -> str:
    #a stage 2 run in words: stim3 -> contact 3, and stim2_run9 (a contact that was run again) -> contact 2 (run 9).
    #A run named any other way is said as it is named
    found = re.fullmatch(r"stim(\d+)(?:_run(\d+))?", str(stim))
    if not found:
        return str(stim)
    return f"contact {found[1]}" + (f" (run {found[2]})" if found[2] else "")


def _stage2_size(wave, gap, shown, pulsed: bool = True) -> float:
    """
    The size of one stage 2 waveform for the y limits: response_limit over the part of it that is shown, its own
    pulses left out
    Input: wave: the rows of one waveform; gap: the time of its second pulse (a pair that still holds both), or
        None; shown: (first, last) time drawn, in ms; pulsed: False for rest, which has no pulse and so no response
        window (its size is the largest |value| shown)
    Returns: the largest |value| from 3 ms after the waveform's first pulse to 20 ms after its last, between the
        times shown, with the samples next to a pulse left out. NaN when nothing is left
    A waveform that stops inside that window was cut where a next pulse comes (a pulse of a burst: the next pulse of
    the burst), and its last samples already hold the start of that pulse. Its end counts as a pulse: the last
    LEAD_IN_MS of it is left out
    """
    seen = wave[wave["time_ms"].between(shown[0], shown[1])]
    if not pulsed:
        values = np.abs(seen["value_mV"].to_numpy(float))
        return float(np.nanmax(values)) if np.isfinite(values).any() else float("nan")
    pulses = [0.0] if gap is None else [0.0, float(gap)]
    end = float(wave["time_ms"].max())
    if end < pulses[-1] + RESPONSE_MS[1]:
        pulses.append(end)
    return response_limit(seen, pulses)


def _legend_beside(fig, handles: list) -> None:
    #the legend beside the panels, at the top right, in as many columns as it takes to fit the figure's height.
    #Columns past the first widen the figure by their width, so the panels keep their room. Lays the figure out
    columns = 1
    while True:
        legend = fig.legend(handles=handles, loc="outside right upper", ncols=columns)
        fig.draw_without_rendering()
        box = legend.get_window_extent()
        if box.height <= fig.bbox.height or columns >= len(handles):
            break
        legend.remove()
        columns += 1
    if columns > 1:
        fig.set_size_inches(fig.get_figwidth() + box.width / fig.dpi * (columns - 1) / columns, fig.get_figheight())
        fig.draw_without_rendering()


def _stage2_setup(data, conditions, what: str) -> dict:
    """
    What a stage 2 lead figure reads off its table, checked (stage2_lead_grid, stage2_lead_heatmap)
    Input: data, conditions: as the figure's; what: the figure function's name, for the messages
    Returns: a dict. one: {column: the one value the table holds of it}, a blank stim_lead as None; lead: the lead
        that recorded; conditions: the ones drawn, in order; rest: True when rest is the only one; raw: True unless
        the branch is the de-artifacted one; second: {condition: the time of its second pulse, a pair's test pulse
        where the waveform still holds both, else None}; paired: True when every condition is a pair; cells:
        {pair: its rows of the conditions drawn}
    Raises ValueError for no rows, a column missing, more than one patient, block, run, output, branch or
        stimulating lead, a blank patient, block, run, output or branch, an output that isn't dbs_bipolar, the
        channels of more than one lead, a channel that isn't one of her 12 pairs, a pair whose gap can't be read
        off its name, rest together with another condition, or a condition the table doesn't hold
    """
    for column in ("study_id", "block", "stim", "output", "branch", "condition", "channel", "time_ms", "value_mV"):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    one = {}
    for column in ("study_id", "block", "stim", "output", "branch", *(c for c in ("stim_lead",) if c in data)):
        held = _distinct(data[column])
        if len(held) != 1:
            raise ValueError(f"{what} draws one {column}, and this table holds {len(held)} "
                             f"({', '.join(map(str, held[:4]))}): pick one")
        blank = held[0] is None or str(held[0]).strip() == ""
        if blank and column != "stim_lead":
            raise ValueError(f"the rows have no {column}: every row needs one")
        one[column] = None if blank else held[0]
    if one["output"] != "dbs_bipolar":
        raise ValueError(f"this figure draws her 12 bipolar pairs (output dbs_bipolar), and these rows are "
                         f"{one['output']}")
    #the channels: her pairs, on one lead
    channels = list(dict.fromkeys(_labels(data, "channel")))
    leads = {}
    for channel in channels:
        found = re.fullmatch(r"(lead\d+)_c\d+-(lead\d+)_c\d+", str(channel))
        if not found or found[1] != found[2] or pair_name(channel) not in LEAD_PLACES:
            raise ValueError(f"{channel} has no place on the lead: this figure draws her 12 stage 2 pairs (output "
                             f"dbs_bipolar: {', '.join(LEAD_PLACES)}), and it is not one of them")
        leads[channel] = found[1]
    if len(set(leads.values())) != 1:
        raise ValueError(f"the table holds channels of {len(set(leads.values()))} leads "
                         f"({', '.join(sorted(set(leads.values())))}): pick one")
    held = sorted(dict.fromkeys(_labels(data, "condition")), key=_numbered_order)
    conditions = held if conditions is None else list(conditions)
    rest = conditions == ["rest"]
    if "rest" in conditions and not rest:
        raise ValueError("rest has no pulse, and the other conditions' is marked at time 0: draw rest in a figure "
                         "of its own")
    #each waveform's second pulse: not de-artifacted, a pair's test pulse at the gap its name gives
    raw = one["branch"] != "deartifacted"
    gaps = [_stage2_gap_ms(condition) for condition in conditions]
    data = data.assign(_pair=data["channel"].map(pair_name))
    cells = {pair: part.drop(columns="_pair") for pair, part in data[data["condition"].isin(conditions)]
             .groupby("_pair", sort=False)}
    missing = [str(c) for c in conditions if c not in held]
    if missing or not cells:
        raise ValueError(f"no rows for {', '.join(missing)} (the table holds: {', '.join(map(str, held))})")
    return {"one": one, "lead": leads[channels[0]], "conditions": conditions, "rest": rest, "raw": raw,
            "second": {condition: gap if raw else None for condition, gap in zip(conditions, gaps)},
            "paired": all(gap is not None for gap in gaps), "cells": cells}


def _stage2_window(found: dict) -> tuple:
    #the time window a stage 2 lead figure shows when none is given: from 1 ms before the pulse to 25 ms after the
    #last pulse marked (STAGE2_XLIM_MS), and for rest the whole waveform
    if found["rest"]:
        times = pd.concat([cell["time_ms"] for cell in found["cells"].values()])
        return (float(times.min()), float(times.max()))
    last = max((gap for gap in found["second"].values() if gap is not None), default=0.0)
    return (STAGE2_XLIM_MS[0], last + STAGE2_XLIM_MS[1])


def _stage2_sizes(found: dict, xlim) -> dict:
    #{pair: the size of its panel}: the largest of its waveforms' sizes, each read around its own pulses
    #(_stage2_size). NaN for a panel with nothing to read
    sizes = {}
    for pair, cell in found["cells"].items():
        own = [_stage2_size(wave, found["second"][condition], xlim, pulsed=not found["rest"])
               for condition, wave in cell.groupby("condition", sort=False)]
        sizes[pair] = max((size for size in own if np.isfinite(size)), default=np.nan)
    return sizes


def _stage2_title(found: dict, what) -> str:
    #a stage 2 lead figure's title: the patient, the block, the stimulating contact and its lead, what is drawn
    #(None: rest), the branch when it isn't the de-artifacted one, the lead that recorded and whether it stimulates
    one, lead = found["one"], found["lead"]
    stim_lead = None if one.get("stim_lead") is None else str(one["stim_lead"]).strip()
    contact = f"{_run_name(one['stim'])}{' of ' + _lead_name(stim_lead, {}) if stim_lead else ''}"
    branch = {"deartifacted": "", "not_deartifacted": ", not de-artifacted"}.get(one["branch"], f", {one['branch']}")
    if what is None:
        return (f"{one['study_id']} stage 2, {one['block']}, the run of {contact}: rest, with no stimulation"
                f"{branch}, recorded on {_lead_name(lead, {})}")
    role = ""
    if stim_lead:
        role = ", the lead that stimulates" if lead == stim_lead else f" while {_lead_name(stim_lead, {})} stimulates"
    return (f"{one['study_id']} stage 2, {one['block']}: {contact} stimulates. {what}{branch}, recorded on "
            f"{_lead_name(lead, {})}{role}")


def _stage2_time_label(found: dict) -> str:
    #the x label of a stage 2 lead figure: which pulse time 0 is
    if found["rest"]:
        return "time (ms)"
    pulse = "pulse"
    if found["paired"]:
        pulse = "conditioning pulse" if found["raw"] else "test pulse"
    return f"time after the {pulse} (ms)"


def _lead_mosaic(pairs) -> tuple:
    #the lead as a grid of panels (fig.subplot_mosaic): five rows, and three columns or four with the pair of the
    #two whole rings. A place with no pair is left empty (".")
    columns = 1 + max(LEAD_PLACES[pair][1] for pair in pairs) if "c567-c234" in pairs else 3
    mosaic = [["."] * columns for _ in LEAD_ROWS]
    for pair in pairs:
        mosaic[LEAD_PLACES[pair][0]][LEAD_PLACES[pair][1]] = pair
    return mosaic, columns


def _lead_edges(pair: str, pairs) -> tuple:
    #(first, lowest, last) of a panel among the pairs drawn: the first of its row from the left, where the row's
    #label and y ticks go, the lowest of its column, where the column's x ticks go, and the last of its row. With
    #places left empty these aren't always the grid's first column, last row and last column
    row, column = LEAD_PLACES[pair]
    in_row = [LEAD_PLACES[other][1] for other in pairs if LEAD_PLACES[other][0] == row]
    in_column = [LEAD_PLACES[other][0] for other in pairs if LEAD_PLACES[other][1] == column]
    return min(in_row) == column, max(in_column) == row, max(in_row) == column


def stage2_lead_grid(data, conditions=None, *, colors=None, labels=None, xlim=None, ylim=None,
                     sharey: str = "all", title=None, panel_size=(2.4, 1.5)) -> Figure:
    """
    One lead's stage 2 waveforms for one run, laid out as the lead: a panel per bipolar pair at the pair's place on
    the lead, contact 8 at the top and contact 1 at the bottom, and in each panel a line per condition
    (draw_waveforms)
    Input: data: rows of stage2.stage2_waveforms (output "dbs_bipolar") for one patient, one block, one run
        (stim), one branch and the channels of one lead; conditions: the lines, in order (default: every
        condition in the table, as they are named and numbered: probe_2 before probe_10); colors, labels:
        {condition: color} and {condition: legend text} (default: the fixed colors in the order drawn, or with more
        than 8 lines one hue from light to dark in that order, and the condition's name); xlim: the time window in
        ms (default: STAGE2_XLIM_MS, from 1 ms before the pulse to 25 ms after the last pulse marked, and for rest
        the whole waveform); ylim: None (from sharey), a number or (low, high) for every panel; sharey, used when
        ylim is None: "all" (one limit for the figure, PAD over the largest size of its panels, so sizes compare
        over the lead) or "none" (each panel its own, so every shape shows and sizes don't compare); title: the
        figure's title; panel_size: (width, height) of one panel in inches
    Returns: the Figure. The grid has five rows whichever pairs the table holds (LEAD_ROWS, from the top of the
        lead: 8 and the dorsal ring, the dorsal ring's pairs, the pairs from one ring to the other, the ventral
        ring's pairs, 1 and the ventral ring) and each pair has its own place in it (LEAD_PLACES). A pair the
        table doesn't hold leaves its place empty: on the lead that stimulates, every pair with the stimulating
        contact in it. The pair of the two whole rings (c567-c234) is in a fourth column, which is there only when
        the table holds that pair. The title says the patient, the block, the stimulating contact and its lead,
        the condition (or how many), the branch when it isn't the de-artifacted one, the lead that recorded and
        whether that lead is the one stimulating. With more than one condition a legend names the lines, in as
        many columns as it takes to fit the figure's height
    The layout is her stage 2 patchwork design, with two differences. Hers drops the row that is empty for the
    stimulating contact, so a pair moves up or down from one contact's figure to the next. Here the five rows stay,
    and a pair is in the same spot in every figure. And hers has no place for c567-c234, which the lead that
    doesn't stimulate records
    Time 0 is where preprocess_dbs has the waveform's own pulse (her TTL, 1 ms after the waveform's start). Not
    de-artifacted, a pair ("pair_isi<gap>") starts at its conditioning pulse and holds both pulses: the test pulse
    is marked at the gap its name gives, in the panels that hold that pair. De-artifacted, a pair's waveform is its
    test pulse's, with one pulse at time 0, and lining a waveform up with the artifact's template can have moved it
    by a sample or two (0.02 to 0.04 ms at 50 kHz): time 0 is then the nominal pulse. Rest has no pulse: it is drawn
    with no mark, over its whole length, and only in a figure of its own. A sham pulse (single_zero, 0 uA) is drawn
    as any pulse, marked where the pulse would be, and only its name says that nothing was delivered
    The limits come from each waveform's own size (PAD over the largest): the largest |value| from 3 ms after its
    first pulse to 20 ms after its last (response_limit), over the part that xlim shows, its own pulses left out.
    A pulse of a burst is cut where the next pulse comes, and its last samples already hold the start of that
    pulse: a waveform that stops inside the window has its last LEAD_IN_MS left out. Rest has no window: its size
    is the largest |value| shown
    Nothing is averaged or combined: every line is one waveform of the table
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one patient, block, run,
        output, branch or stimulating lead, a blank patient, block, run, output or branch, an output that isn't
        dbs_bipolar, the channels of more than one lead, a channel that isn't one of her 12 pairs, a pair whose gap
        can't be read off its name, rest together with another condition, an unknown sharey, a figure or panel with
        nothing to set its limits from, or anything draw_waveforms refuses (a condition asked for twice or that the
        table doesn't hold, a line that would be two waveforms). A blank stimulating lead is drawn, and the title
        then leaves out which lead stimulates
    """
    if sharey not in ("all", "none"):
        raise ValueError(f"sharey must be 'all' or 'none', not {sharey!r}")
    found = _stage2_setup(data, conditions, "stage2_lead_grid")
    conditions, second, cells, rest = found["conditions"], found["second"], found["cells"], found["rest"]
    if colors is None and len(conditions) > len(CATEGORICAL): #an ordered run of lines: one hue, light to dark
        name, light, dark = SHADES
        shades = matplotlib.colormaps[name](np.linspace(light, dark, len(conditions)))
        colors = {condition: to_hex(shade) for condition, shade in zip(conditions, shades)}
    colors = _line_colors(conditions, colors)
    if xlim is None:
        xlim = _stage2_window(found)
    #each panel's limits: given, its own, or from the largest of the figure
    sizes = _stage2_sizes(found, xlim)
    if ylim is not None:
        limits = dict.fromkeys(cells, _limits(ylim, np.nan, ""))
    elif sharey == "none":
        limits = {pair: _limits(None, size, pair) for pair, size in sizes.items()}
    else:
        largest = max((size for size in sizes.values() if np.isfinite(size)), default=np.nan)
        limits = dict.fromkeys(cells, _limits(None, largest, "the figure"))
    mosaic, columns = _lead_mosaic(cells)
    what = None if rest else str(conditions[0]) if len(conditions) == 1 else f"{len(conditions)} conditions"
    fig = _new_figure(panel_size[0] * columns + 1.6, panel_size[1] * len(LEAD_ROWS) + 1.1)
    try:
        with matplotlib.rc_context(STYLE):
            axes = fig.subplot_mosaic(mosaic, sharex=True, sharey=ylim is not None or sharey == "all",
                                      empty_sentinel=".")
            for pair, ax in axes.items():
                cell = cells[pair]
                here = set(cell["condition"])
                order = [condition for condition in conditions if condition in here]
                #the pulses of the waveforms in this panel: each one's own at time 0, and a pair's test pulse
                marks = () if rest else tuple(sorted({0.0, *(second[c] for c in order if second[c] is not None)}))
                draw_waveforms(ax, cell, "condition", order=order, colors={c: colors[c] for c in order},
                               labels=labels, xlim=xlim, ylim=limits[pair], pulses_ms=marks, xlabel=None,
                               ylabel=None)
                ax.set_title(pair)
                first, lowest, _ = _lead_edges(pair, cells)
                if first:
                    ax.set_ylabel(f"{LEAD_ROWS[LEAD_PLACES[pair][0]]}\nmV")
                ax.tick_params(labelleft=first or (ylim is None and sharey == "none"), labelbottom=lowest)
            fig.supxlabel(_stage2_time_label(found))
            said = fig.suptitle(title if title is not None else _stage2_title(found, what))
            #the figure is laid out and its ticks made now, while STYLE is in force
            if len(conditions) > 1:
                _legend_beside(fig, [Line2D([], [], color=colors[c], label=str((labels or {}).get(c, c)))
                                     for c in conditions])
            else:
                fig.draw_without_rendering()
            _fit_title(fig, said)
    except Exception:
        plt.close(fig) #a figure that was refused part way isn't left open to show up half drawn
        raise
    return fig


def draw_heatmap(ax, data, by="condition", *, order=None, rows=None, labels=None, xlim=XLIM_MS, vlim=None,
                 pulses_ms=(0.0,), row_pulses_ms=None, window_ms=RESPONSE_MS, cmap=HEAT_CMAP,
                 xlabel="time after the pulse (ms)", ylabel=None, value="value_mV"):
    """
    One panel of waveforms as a heatmap: a row of color per value of one column, over time, with a mark at every
    pulse. Her rasters of one channel: the probes or the pulse gaps up the panel, time along it
    Input: ax: the axes to draw on; data: rows of a waveform table, already cut down to what the panel shows (one
        patient, one channel for the default); by: the column that tells the rows apart ("condition": a row per
        condition); order: the values of by to draw, in order (default: all, as they are named and numbered:
        probe_2 under probe_10); rows:
        every row of the panel, from the bottom up (default: order). A row with no waveform drawn in it stays
        blank, so the panels of a figure can share their rows when one lacks a condition; labels: {value of by:
        the name of its row} (default: the value itself); xlim: the time window in ms, which is also what the
        heatmap holds; vlim: the color limits: None (PAD over the largest response of the rows drawn, each read
        around its own pulses, either side of zero), a number (that far either side of zero) or (low, high).
        A row that stops less than window_ms[1] after its last pulse was cut where a next pulse comes, so its
        end counts as a pulse and its last LEAD_IN_MS is left out of the limits; pulses_ms: the time of every
        pulse that all the rows have, marked over the whole panel and left out of the color limits;
        row_pulses_ms: {value of by: the time of one more pulse of that row alone}, marked on that row only and
        left out of its part of the color limits (a pair of pulses that still holds both: its second pulse at
        its gap. Nothing here reads a gap off a name, so a pair given without it has its second artifact in
        the limits. stage2_lead_heatmap gives them); window_ms: as response_limit; cmap: a colormap or the name of one (HEAT_CMAP: signed, white at
        zero); xlabel, ylabel: None for no label; value: the column drawn
    Returns: the heatmap (matplotlib's QuadMesh). Its values are (rows, times): row k of the panel is centered on
        y = k, the first row at the bottom, and a cell is centered on its sample's time. fig.colorbar(it, ax=ax)
        draws its scale: nothing here does
    The whole waveform between the times shown is in the heatmap, the artifact with it, and the color limits cut
    it: a value past them has the color at the end of the scale. Nothing is resampled, smoothed or averaged. The
    rows share their columns, so the waveforms have to be on one time grid: every waveform a sample every step of
    the grid, with no sample skipped, and sample times that line up to within GRID_SLACK of a step (checked over
    the times shown). They can start and stop at different times. The columns run over the whole window. A cell
    with no sample (before a waveform's start, past its end, a value that isn't a number, a row with no
    waveform, or a time in the window that no row reaches) has NO_DATA_COLOR, which is not a color of the
    scale. Any condition is drawn, rest too: refusing rest is stage2_lead_heatmap's. At most HEAT_TICKS rows are named, evenly spread from the
    first
    Raises ValueError, before anything is drawn, for a table with no rows or a column missing, a value of order or
        of rows twice, a value of order that the table doesn't hold or that isn't one of the rows, a pulse given
        for a row that isn't drawn, no sample between the times shown, waveforms that aren't on one time grid, a
        colormap matplotlib doesn't know, no response to set the color limits from, limits that aren't finite
        with low under high, or a row that would be more than one trace (two values in a label column, or a time
        twice)
    """
    pulses_ms = tuple(float(p) for p in pulses_ms)
    given = order is not None
    traces, order = _traces(data, by, list(order) if given else None, value)
    if not given: #as they are named and numbered: probe_2 under probe_10
        order = sorted(order, key=_numbered_order)
    rows = list(order) if rows is None else list(rows)
    twice = sorted({str(name) for name in rows if rows.count(name) > 1})
    if twice:
        raise ValueError(f"row {', '.join(twice)} is asked for twice")
    outside = [str(name) for name in order if name not in rows]
    if outside:
        raise ValueError(f"{by} {', '.join(outside)} is drawn and is not one of the rows "
                         f"({', '.join(map(str, rows))})")
    row_pulses = {name: float(p) for name, p in (row_pulses_ms or {}).items()}
    stray = [str(name) for name in row_pulses if name not in order]
    if stray:
        raise ValueError(f"a pulse is given for {', '.join(stray)}, which is not drawn")
    labels = labels or {}
    if isinstance(cmap, str) and cmap not in matplotlib.colormaps:
        raise ValueError(f"not a colormap matplotlib knows: {cmap}")
    colors = (matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap).with_extremes(bad=NO_DATA_COLOR)
    #the part of each waveform between the times shown
    low, high = float(xlim[0]), float(xlim[1])
    shown = {}
    for name in order:
        t, v = traces[name]
        keep = (t >= low) & (t <= high)
        shown[name] = (t[keep], v[keep])
    #the time grid: the waveform with the most samples shown sets it, and every sample has to sit on it
    most = max(order, key=lambda name: len(shown[name][0]))
    start = shown[most][0]
    if len(start) == 0:
        raise ValueError(f"no samples between {low:g} and {high:g} ms")
    step = 1.0
    if len(start) > 1:
        step = float(np.median(np.diff(start)))
        step = float(start[-1] - start[0]) / max(round(float(start[-1] - start[0]) / step), 1)
    places = {}
    for name in order:
        at = (shown[name][0] - start[0]) / step
        whole = np.round(at)
        if np.any(np.abs(at - whole) > GRID_SLACK) or np.any(np.diff(whole) != 1):
            raise ValueError(f"{name} is not on the time grid{'' if name == most else f' of {most}'} (a sample "
                             f"every {step:g} ms from {start[0]:g} ms): the rows of a heatmap share their columns, "
                             f"so put the waveforms on one time grid first")
        places[name] = whole.astype(int)
    #the columns run over the whole window, so where no row has a sample the panel is NO_DATA_COLOR, not white
    first = min(int(np.floor((low - start[0]) / step + 0.5 + 1e-9)),
                *(int(place.min()) for place in places.values() if len(place)))
    last = max(int(np.ceil((high - start[0]) / step - 0.5 - 1e-9)),
               *(int(place.max()) for place in places.values() if len(place)))
    cells = np.full((len(rows), last - first + 1), np.nan)
    for name in order:
        cells[rows.index(name), places[name] - first] = shown[name][1]
    largest = np.nan
    if vlim is None: #each row is read around its own pulses
        sizes = []
        for name in order:
            own = (*pulses_ms, *([row_pulses[name]] if name in row_pulses else []))
            end = float(np.max(traces[name][0]))
            if own and end < max(own) + float(window_ms[1]): #cut where a next pulse comes: its end counts as one
                own = (*own, end)
            sizes.append(response_limit(pd.DataFrame({"time_ms": shown[name][0], value: shown[name][1]}), own,
                                        window_ms, value))
        largest = max((size for size in sizes if np.isfinite(size)), default=np.nan)
    limits = _limits(vlim, largest, "this panel", "vlim", "the color limits")
    edges = start[0] + step * (np.arange(first, last + 2) - 0.5)
    mesh = ax.pcolormesh(edges, np.arange(len(rows) + 1) - 0.5, np.ma.masked_invalid(cells), cmap=colors,
                         vmin=limits[0], vmax=limits[1], shading="flat", rasterized=True, zorder=1, gid="heat")
    for p in pulses_ms:
        ax.axvline(p, color=MARK_COLOR, linewidth=0.7, linestyle=(0, (4, 3)), zorder=2, gid="pulse")
    for name, p in row_pulses.items():
        row = rows.index(name)
        ax.plot([p, p], [row - 0.5, row + 0.5], color=MARK_COLOR, linewidth=0.7, solid_capstyle="butt", zorder=2,
                gid="row pulse")
    named = range(0, len(rows), int(np.ceil(len(rows) / HEAT_TICKS)))
    ax.set_yticks(list(named), [str(labels.get(rows[k], rows[k])) for k in named])
    ax.set_xlim(low, high)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return mesh


def stage2_lead_heatmap(data, conditions=None, *, labels=None, xlim=None, vlim=None, share: str = "all",
                        cmap=HEAT_CMAP, title=None, panel_size=(2.4, 1.7)) -> Figure:
    """
    One lead's stage 2 waveforms for one run as heatmaps, laid out as the lead: a panel per bipolar pair at the
    pair's place on the lead (as stage2_lead_grid), and in each panel a row of color per condition over time
    (draw_heatmap). For a run of conditions in an order: the probes after a burst, the pulse gaps of the pairs,
    the pulses of a burst
    Input: data: rows of stage2.stage2_waveforms (output "dbs_bipolar") for one patient, one block, one run
        (stim), one branch and the channels of one lead; conditions: the rows, from the bottom up (default: every
        condition in the table, as they are named and numbered: probe_2 under probe_10); labels: {condition: the
        name of its row} (default: when the conditions are one numbered kind, the number, as 5 for pair_isi5 and
        0.3 for pair_isi0dot3, else the condition's name); xlim: the time window in ms (default: STAGE2_XLIM_MS,
        from 1 ms before the pulse to 25 ms after the last pulse marked); vlim: the color limits: None (from
        share), a number (that far either side of zero) or (low, high) for every panel; share, used when vlim is
        None: "all" (one color scale for the figure, PAD over the largest size of its panels either side of zero,
        so sizes compare over the lead) or "none" (each panel its own scale and color bar, so every shape shows
        and sizes don't compare); cmap: a colormap or the name of one (HEAT_CMAP: signed, white at zero); title:
        the figure's title; panel_size: (width, height) of one panel in inches
    Returns: the Figure. The grid, the places and the title are stage2_lead_grid's, and the title also says which
        condition is at the bottom and which at the top. Every panel has the same rows: a pair that lacks a
        condition keeps that row blank. One color bar in mV for the figure, or one a panel with share "none". At
        most HEAT_TICKS rows are named, on the first panel of each row of the lead
    Her rasters (uh3_stage2_erp_plot_dashboard.R) are a strip of panels, one a channel. Her probe raster colors a
    z-score of the filtered waveform, taken over all the channels, probes and times of one stimulating contact,
    in two panels, each with its own z: early, and late shown to 40 ms. Her pair raster colors mV of the test
    pulse at the therapeutic amplitude, for the gaps over 0.4 ms, to 30 ms.
    Neither sets a color scale, and both smooth between the cells. Here every heatmap is mV as stored, with no
    filter and no z-score (which z to use is not decided), in one panel over the whole window. The panels are laid
    out as the lead, the colors are signed with white at zero, the limits come from the response window so the
    artifact doesn't set them, and a cell is a sample
    Time 0, the pulses and the sizes are as in stage2_lead_grid. Not de-artifacted, a pair holds both pulses: its
    test pulse is marked on its own row, at the gap its name gives, so the marks step across the panel from one
    row to the next. De-artifacted, a pair's waveform is its test pulse's, with one pulse at time 0. The color
    limits come from each waveform's own size (_stage2_size) over the part that xlim shows. Waveforms of
    different length share a panel: a pulse of a burst stops where the next one comes, and its row is blank
    (NO_DATA_COLOR) from there on
    Nothing is averaged, smoothed or resampled: every row is one waveform of the table, a cell a sample
    Raises ValueError, with no figure left open, for what stage2_lead_grid refuses of a table, for rest (no pulse,
        and one waveform a channel), an unknown share, a figure or panel with nothing to set its color limits
        from, or anything draw_heatmap refuses (waveforms that aren't on one time grid, no sample between the
        times shown, a condition asked for twice)
    """
    if share not in ("all", "none"):
        raise ValueError(f"share must be 'all' or 'none', not {share!r}")
    found = _stage2_setup(data, conditions, "stage2_lead_heatmap")
    if found["rest"]:
        raise ValueError("rest has no pulse and is one waveform a channel, so its heatmap would be one row: draw "
                         "it with stage2_lead_grid")
    conditions, second, cells = found["conditions"], found["second"], found["cells"]
    if xlim is None:
        xlim = _stage2_window(found)
    #each panel's color limits: given, its own, or from the largest of the figure
    sizes = _stage2_sizes(found, xlim)
    one_scale = vlim is not None or share == "all"
    if vlim is not None:
        limits = dict.fromkeys(cells, _limits(vlim, np.nan, "", "vlim", "the color limits"))
    elif share == "none":
        limits = {pair: _limits(None, size, pair, "vlim", "the color limits") for pair, size in sizes.items()}
    else:
        largest = max((size for size in sizes.values() if np.isfinite(size)), default=np.nan)
        limits = dict.fromkeys(cells, _limits(None, largest, "the figure", "vlim", "the color limits"))
    #the rows' names: conditions of one numbered kind go by their numbers
    numbered = [_numbered_order(condition) for condition in conditions]
    names = {}
    if len({kind for kind, _, _ in numbered}) == 1 and all(number >= 0 for _, number, _ in numbered):
        names = {condition: f"{number:g}" for condition, (_, number, _) in zip(conditions, numbered)}
    names.update(labels or {})
    mosaic, columns = _lead_mosaic(cells)
    what = str(conditions[0])
    if len(conditions) > 1:
        what = f"{len(conditions)} conditions, {conditions[0]} at the bottom to {conditions[-1]} at the top"
    fig = _new_figure(panel_size[0] * columns + 1.6, panel_size[1] * len(LEAD_ROWS) + 1.1)
    try:
        with matplotlib.rc_context(STYLE):
            axes = fig.subplot_mosaic(mosaic, sharex=True, sharey=True, empty_sentinel=".")
            heats = {}
            for pair, ax in axes.items():
                cell = cells[pair]
                here = set(cell["condition"])
                order = [condition for condition in conditions if condition in here]
                heats[pair] = draw_heatmap(ax, cell, "condition", order=order, rows=conditions, labels=names,
                                           xlim=xlim, vlim=limits[pair], cmap=cmap, xlabel=None,
                                           row_pulses_ms={c: second[c] for c in order if second[c] is not None})
                ax.set_title(pair)
                first, lowest, _ = _lead_edges(pair, cells)
                if first:
                    ax.set_ylabel(LEAD_ROWS[LEAD_PLACES[pair][0]])
                ax.tick_params(labelleft=first, labelbottom=lowest)
            if one_scale:
                fig.colorbar(next(iter(heats.values())), ax=list(axes.values()), label="mV", extend="both",
                             shrink=0.4, aspect=24)
            else:
                for pair, ax in axes.items():
                    fig.colorbar(heats[pair], ax=ax, extend="both",
                                 label="mV" if _lead_edges(pair, cells)[2] else None) #named at the end of a row
            fig.supxlabel(_stage2_time_label(found))
            said = fig.suptitle(title if title is not None else _stage2_title(found, what))
            fig.draw_without_rendering() #the figure is laid out and its ticks made now, while STYLE is in force
            _fit_title(fig, said)
    except Exception:
        plt.close(fig) #a figure that was refused part way isn't left open to show up half drawn
        raise
    return fig


#stage 2 measures by pair gap

GAP_TICKS = 7 #a figure of measures by pair gap names at most this many gaps on its x axis


def _contact_of_run(stim):
    #the contact a stage 2 run stimulates: stim3 -> 3, stim2_run9 (contact 2 run again) -> 2. None for another name
    found = re.fullmatch(r"stim(\d+)(?:_run(\d+))?", str(stim))
    return int(found[1]) if found else None


def _lead_pair_order(pair: str) -> tuple:
    #her 12 stage 2 pairs from the top of the lead down, in her order within a row (LEAD_PLACES), any other after
    return (*LEAD_PLACES[pair], "") if pair in LEAD_PLACES else (len(LEAD_ROWS), 0, pair)


def stage2_gap_measure_grid(data, value: str = "rms", gaps=None, *, ylabel=None, title=None, colors=None,
                            sharey: str = "row", panel_size=(1.9, 1.9)) -> Figure:
    """
    One stage 2 measure across patients, by the pulse gap of the pairs: a row per stimulating contact, a column per
    recording channel, and in each panel every patient's value joined by a line across the gaps, with the mean of
    the patients (as increment_measure_grid does by depth)
    Input: data: rows of a stage 2 measure table (the release's stage2_erna_mV.csv or stage2_erna_z.csv) for one
        recording lead and one branch, pairs only: one row per (patient, run, channel, pair gap); value: the
        measure's column (rms, n_peaks, freq, latencies_1, amplitudes_1, coastline ...); gaps: the pair conditions
        on the x axis (default: every pair in the table), drawn shortest gap first whatever order they are given in; ylabel: what the value is,
        with its units (default: the column's name); title: the figure's title; colors: as increment_measure_grid;
        sharey: "row" or "none"; panel_size: (width, height) of one panel in inches
    Returns: the Figure. The gaps are evenly spaced, whatever their size, as the depths of increment_measure_grid
        are: a slope across them is not a rate. At most GAP_TICKS of them are named. A row is a stimulating
        contact: a run made again (stim2_run9) is its contact's. Columns are the channels in the table, her pairs
        from the top of the lead down. The title says the measure, the branch, the lead that recorded and whether
        it stimulates, and how many patients are drawn
    No value is combined: each contact and channel is its own panel, and every patient counts once in a mean, over
    the patients with a value at that gap. The count is written where it changes from the gap before (there are too
    many gaps for one under each): it holds until the next number. A count next to the one before is written higher. A de-artifacted pair is cut
    to the length of the single it was cleaned with, so where that single is short (probe 19 stands in, about 25
    ms) the gaps from about 5 ms up end before 20 ms and have no value: the table's reason column says why
    Raises ValueError, with no figure left open, for no rows, a column missing, more than one recording lead or
        branch (or stimulating lead, where the table has the column), a condition that isn't a pair, a run name
        that isn't stimN or stimN_runM, a gap asked for twice or that the table doesn't hold, an unknown sharey, a
        color matplotlib doesn't know, or a patient with two runs or blocks of one contact (the message names
        them: which take to draw is a choice)
    """
    for column in (value, "study_id", "stim", "lead", "branch", "condition", "channel"):
        if column not in data.columns:
            raise ValueError(f"the table has no {column!r} column (it has: {', '.join(map(str, data.columns))})")
    if len(data) == 0:
        raise ValueError("no rows to draw")
    if sharey not in ("row", "none"):
        raise ValueError(f"sharey must be 'row' or 'none', not {sharey!r}")
    one = {}
    for column in ("lead", "branch", *(c for c in ("stim_lead", "stimulating") if c in data.columns)):
        held = _distinct(data[column])
        if len(held) != 1:
            raise ValueError(f"stage2_gap_measure_grid draws one {column.replace('_', ' ')}, and this table holds "
                             f"{len(held)} ({', '.join(map(str, held[:4]))}): pick one")
        if held[0] is None or str(held[0]).strip() == "":
            raise ValueError(f"the rows have no {column.replace('_', ' ')}: every row needs one")
        one[column] = held[0]
    for column in ("study_id", "stim", "channel", "condition"):
        _labels(data, column)
    held = list(dict.fromkeys(data["condition"]))
    single = [str(c) for c in held if _stage2_gap_ms(c) is None]
    if single:
        raise ValueError(f"{', '.join(single)} is not a pair: this figure draws the pairs by their gap")
    held = sorted(held, key=_stage2_gap_ms)
    gaps = held if gaps is None else list(gaps)
    if not gaps:
        raise ValueError("no gap asked for")
    twice = sorted({str(gap) for gap in gaps if gaps.count(gap) > 1})
    if twice:
        raise ValueError(f"{', '.join(twice)} is asked for twice")
    missing = [str(gap) for gap in gaps if gap not in held]
    if missing:
        raise ValueError(f"no rows for {', '.join(missing)} (the table holds: {', '.join(map(str, held))})")
    contacts = data["stim"].map(_contact_of_run)
    if contacts.isna().any():
        raise ValueError(f"{data['stim'][contacts.isna()].iloc[0]} is not a run name stage 2 uses (stim3, or "
                         f"stim2_run9 for contact 2 run again)")
    gaps = sorted(gaps, key=_stage2_gap_ms)
    data = data.assign(_contact=contacts.astype(int), _pair=data["channel"].map(pair_name))
    #one take a patient and contact, over every gap the table holds: a run made again, or a second block, is a
    #choice, and leaving out the gap where the second take sits doesn't make it
    take = ["study_id", "_contact", "stim", *(c for c in ("block",) if c in data.columns)]
    takes = data[take].drop_duplicates()
    twice = takes[takes.duplicated(["study_id", "_contact"], keep=False)]
    if len(twice):
        study, contact = twice.iloc[0][["study_id", "_contact"]]
        mine = twice[(twice["study_id"] == study) & (twice["_contact"] == contact)]
        names = sorted({str(row["stim"]) + (f" of {row['block']}" if "block" in mine and mine["block"].nunique() > 1
                                              else "") for _, row in mine.iterrows()})
        more = twice.drop_duplicates(["study_id", "_contact"]).shape[0] - 1
        raise ValueError(f"{study} contact {contact} has {len(names)} runs ({', '.join(names)})"
                         + (f", and {more} more like it" if more else "")
                         + ": a patient's values at a contact come from one run, so pick one")
    data = data[data["condition"].isin(gaps)]
    stims = sorted(pd.unique(data["_contact"]))
    pairs = sorted(pd.unique(data["_pair"]), key=_lead_pair_order)
    patients = sorted(set(_labels(data, "study_id")))
    if colors is None:
        colors = dict(zip(patients, CATEGORICAL)) if len(patients) <= len(CATEGORICAL) else {}
    colors = _patient_colors(patients, colors)
    every = int(np.ceil(len(gaps) / GAP_TICKS))
    ticks = {gap: f"{_stage2_gap_ms(gap):g}" if k % every == 0 else "" for k, gap in enumerate(gaps)}
    tables = {(stim, pair): _patient_table(data[(data["_contact"] == stim) & (data["_pair"] == pair)]
                                           .drop(columns=["_pair", "_contact"]), "condition", value, gaps,
                                           "study_id", patients)
              for stim in stims for pair in pairs}
    what = value if ylabel is None else ylabel
    fig = _new_figure(panel_size[0] * len(pairs) + 1.9, panel_size[1] * len(stims) + 1.1)
    try:
        with matplotlib.rc_context(STYLE):
            axes = fig.subplots(len(stims), len(pairs), squeeze=False, sharex=True,
                                sharey="row" if sharey == "row" else False)
            for r, stim in enumerate(stims):
                for k, pair in enumerate(pairs):
                    ax, table = axes[r, k], tables[stim, pair]
                    if table.notna().any(axis=None):
                        _draw_patient_table(ax, table, ticks, colors, mean=True, ends=DEPTH_ENDS, changes=True)
                    else:
                        ax.text(0.5, 0.5, "no values", transform=ax.transAxes, ha="center", va="center",
                                color=MARK_COLOR)
                        ax.set_xticks(np.arange(len(gaps)), [ticks[gap] for gap in gaps])
                        ax.set_xlim(-DEPTH_ENDS, len(gaps) - 1 + DEPTH_ENDS)
                    if r == 0:
                        ax.set_title(pair)
                    if k == 0:
                        ax.set_ylabel(f"stim contact {stim}\n{what}")
                    if sharey == "none":
                        _room_for_counts([ax], [table])
                if sharey == "row":
                    _room_for_counts(axes[r], [tables[stim, pair] for pair in pairs])
            fig.supxlabel("pair gap (ms), evenly spaced: not to scale")
            count = f"{len(patients)} patient{'' if len(patients) == 1 else 's'}"
            branch = {"deartifacted": "", "not_deartifacted": ", not de-artifacted"}.get(one["branch"],
                                                                                         f", {one['branch']}")
            stimulating = one.get("stimulating")
            role = ""
            if isinstance(stimulating, (bool, np.bool_)):
                role = ", the lead that stimulates" if stimulating else " while the other lead stimulates"
            words = _lead_of_patients(data, one["lead"])
            said = fig.suptitle(title if title is not None else
                                f"stage 2 {value} by pair gap{branch}: recorded on {words}{role}. {count}")
            _patient_legend(fig, patients, colors)
            fig.draw_without_rendering()
            _fit_title(fig, said)
    except Exception:
        plt.close(fig)
        raise
    return fig
