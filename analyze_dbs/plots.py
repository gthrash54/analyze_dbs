"""
Figures of the ERNA waveforms, drawn with matplotlib. matplotlib comes with the optional "plots" extra
(pip install -e ".[plots]"). Nothing else in the toolbox imports this module, so the cluster jobs run without it.

How the module is laid out:
- a draw_... function draws one kind of panel on the axes it is given and returns what it drew
- a figure function (crosstalk_grid) takes a table already cut down to what the figure shows, lays the panels out and
  returns the Figure. It reads no file and saves none: the caller picks the rows and saves the figure
- STYLE is the one place the look is set. A figure function draws under it and leaves the caller's settings alone

The data are the waveform tables (crosstalk.crosstalk_waveforms, merge.increment_waveforms,
stage2.stage2_waveforms): one row per sample, with time_ms, value_mV and the label columns. Pick before plotting:
everything in the 8 crosstalk blocks is 14 million rows, the three singles of one patient are 29,000.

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
    found = re.fullmatch(r"single_([125])|pp\d+_([1-5])|burst(?:hf|lf)_([1-5])", str(condition))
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
    #the burst pulse a condition's rows hold: its number, or None when they name none (a single, a pair)
    #Raises ValueError for more than one: a column of the grid is one waveform per channel
    pulses = sorted(int(p) for p in pd.unique(rows["pulse"].dropna())) if "pulse" in rows else []
    if len(pulses) > 1:
        raise ValueError(f"{condition} has pulses {', '.join(map(str, pulses))} in the table: pick one pulse of a "
                         f"burst")
    return pulses[0] if pulses else None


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
    data = data[data["condition"].isin(conditions)]
    for c in conditions:
        _one_pulse(c, data[data["condition"] == c]) #one pulse of a burst, the same on every lead
    leads = sorted(pd.unique(data["lead"]))
    if isinstance(ylim, dict) and any(lead not in ylim for lead in leads):
        raise ValueError(f"ylim has no limit for {', '.join(lead for lead in leads if lead not in ylim)}")
    targets = {lead: part["target"].iloc[0] for lead, part in data.groupby("lead")} if "target" in data else {}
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
