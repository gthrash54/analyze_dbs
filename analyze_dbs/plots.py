"""
Figures of the ERNA waveforms, drawn with matplotlib. matplotlib comes with the optional "plots" extra
(pip install -e ".[plots]"). Nothing else in the toolbox imports this module, so the cluster jobs run without it.

How the module is laid out:
- a draw_... function draws one kind of panel on the axes it is given and returns what it drew: draw_waveforms
  (traces over time), draw_patient_lines (a measure across patients)
- a figure function (crosstalk_grid, crosstalk_measure_grid) takes a table already cut down to what the figure
  shows, lays the panels out and returns the Figure. It reads no file and saves none: the caller picks the rows
  and saves the figure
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


def _new_figure(width: float, height: float) -> Figure:
    """
    A new pyplot figure of that size in inches, laid out by matplotlib's constrained layout
    Made before STYLE goes on, not under it. The first figure of a session loads pyplot's backend, and in a notebook
    that turns interactive mode on, which is itself a setting: one changed inside rc_context is undone when it ends,
    and later figures would then neither show nor be closed at the end of their cell
    """
    return plt.figure(figsize=(width, height), dpi=STYLE["figure.dpi"], layout="constrained")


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
