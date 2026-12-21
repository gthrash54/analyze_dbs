"""
Figures (analyze_dbs.plots) on made-up waveform tables. The tests read what was drawn (how many lines, their data, the
limits, the labels), never pixels
"""
import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib") #the "plots" extra: the rest of the toolbox runs without it
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from analyze_dbs import crosstalk, plots

FS = 24414.0625 #the TDT rate of the crosstalk blocks
PAIRS = [(6, 5), (7, 6), (5, 7), (8, 567)] #her ERNA pairs that survive on a crosstalk lead
VOICES = {1: "A", 2: "B", 3: "A-B", 4: "B-A", 5: "AB"}
FIRING = {1: ("lead1",), 2: ("lead2",), 3: ("lead1", "lead2"), 4: ("lead1", "lead2"), 5: ("lead1", "lead2")}


def wave(condition="single_1", lead="lead1", pair=(6, 5), size=1.0, study="s1", pulse=None, second_ms=None):
    """
    One made-up waveform, as crosstalk_waveforms gives it (a sample at time 0, -2 to 48 ms, mV):
        150 mV within 1 ms of time 0 (the artifact)
        +0.08 * size from 5 to 6 ms and -0.10 * size from 12 to 13 ms (the response: its largest size is 0.10 * size)
        +0.5 from 40 to 41 ms (after the response window: it must never set a limit)
        second_ms: a second artifact, 100 mV within 0.3 ms of that time
    """
    t = np.arange(round(-2 * FS / 1000), round(48 * FS / 1000) + 1) * 1000 / FS
    v = np.zeros(len(t))
    v[np.abs(t) < 1] = 150.0
    v[(t >= 5) & (t <= 6)] = 0.08 * size
    v[(t >= 12) & (t <= 13)] = -0.10 * size
    v[(t >= 40) & (t <= 41)] = 0.5
    if second_ms is not None:
        v[np.abs(t - second_ms) < 0.3] = 100.0
    variant = int(condition.split("_")[1])
    return pd.DataFrame({"study_id": study, "block": "crosstalk", "condition": condition,
                         "pulse": pd.Series([pulse] * len(t), dtype=object),
                         "channel": f"{lead}_c{pair[0]}-{lead}_c{pair[1]}", "lead": lead,
                         "target": {"lead1": "stn", "lead2": "gpi"}[lead], "voices": VOICES[variant],
                         "lead_fires": lead in FIRING[variant], "nave": 15, "time_ms": t, "value_mV": v})


#the size of each made-up response: lead 1 is ten times lead 2, and each pair and condition has its own
SIZES = {"lead1": 1.0, "lead2": 0.1}
PAIR_SIZES = {(6, 5): 1.0, (7, 6): 0.5, (5, 7): 0.25, (8, 567): 0.75}
CONDITION_SIZES = {"single_1": 1.0, "single_2": 0.5, "single_5": 2.0}


def lead_table(condition="single_1", lead="lead1", **kwargs):
    #the four pairs of one lead for one condition, sizes PAIR_SIZES
    return pd.concat([wave(condition, lead, pair, PAIR_SIZES[pair], **kwargs) for pair in PAIRS], ignore_index=True)


def singles_table(study="s1"):
    #one patient's three singles on both leads: 24 waveforms
    return pd.concat([wave(c, lead, pair, SIZES[lead] * PAIR_SIZES[pair] * CONDITION_SIZES[c], study=study)
                      for c in CONDITION_SIZES for lead in SIZES for pair in PAIRS], ignore_index=True)


@pytest.fixture(autouse=True)
def close_figures():
    #a figure function's figure is pyplot's until it is closed
    yield
    plt.close("all")


def new_axes():
    return Figure().subplots()


def traces(ax):
    return [line for line in ax.lines if line.get_gid() == "trace"]


def marks(ax, gid):
    return [line for line in ax.lines if line.get_gid() == gid]


def test_pair_name():
    assert plots.pair_name("lead1_c6-lead1_c5") == "c6-c5"
    assert plots.pair_name("lead2_c8-lead2_c567") == "c8-c567"
    assert plots.pair_name("ecog_c3") == "ecog_c3" #not a lead channel: left as it is


def test_response_limit_is_read_after_the_artifact():
    one = wave(size=1.0)
    #3 to 20 ms holds +0.08 and -0.10. The 150 mV artifact and the 0.5 at 40 ms are outside it
    assert plots.response_limit(one) == pytest.approx(0.10)
    assert plots.response_limit(wave(size=0.3)) == pytest.approx(0.03)
    #a window of its own: 4 to 7 ms holds only the +0.08
    assert plots.response_limit(one, window_ms=(4, 7)) == pytest.approx(0.08)
    #a window that reaches 40 ms takes the 0.5 in
    assert plots.response_limit(one, window_ms=(3, 45)) == pytest.approx(0.5)


def test_response_limit_leaves_out_every_pulse_named():
    pair = wave("pp20_3", second_ms=7.69)
    #a second artifact at 7.69 ms sits inside 3 to 20 ms: with only the first pulse named it sets the limit
    assert plots.response_limit(pair) == pytest.approx(100.0)
    #named, the samples from 1 ms before it to 3 ms after it (6.69 to 10.69 ms) are left out
    assert plots.response_limit(pair, pulses_ms=(0, 7.69)) == pytest.approx(0.10)
    #the window then runs to 20 ms after the last pulse: 35.38 ms for a second pulse at 15.38, short of the 0.5 at
    #40 ms, and 41 ms for one at 21, which takes it in
    late = wave("pp23_3", second_ms=15.38)
    assert plots.response_limit(late, pulses_ms=(0, 15.38)) == pytest.approx(0.10)
    assert plots.response_limit(wave(), pulses_ms=(0, 21.0)) == pytest.approx(0.5)
    #a pulse named on top of the -0.10 (12 to 13 ms) leaves the +0.08 as the largest
    assert plots.response_limit(wave(), pulses_ms=(0, 12.4)) == pytest.approx(0.08)
    #the edges: a pulse at 13.9 leaves out 12.9 to 16.9 ms, so the -0.10 still counts up to 12.9. One at 9 leaves
    #out 8 to 12, and the -0.10 starts at 12, the first sample kept
    assert plots.response_limit(wave(), pulses_ms=(0, 13.9)) == pytest.approx(0.10)
    assert plots.response_limit(wave(), pulses_ms=(0, 9.0)) == pytest.approx(0.10)
    #one at 9.5 leaves out 8.5 to 12.5, and one at 14.1 leaves out 13.1 to 17.1: together with 12.5 to 13 kept
    assert plots.response_limit(wave(), pulses_ms=(0, 9.5, 14.1)) == pytest.approx(0.10)
    #one at 10.5 leaves out 9.5 to 13.5: the -0.10 is gone
    assert plots.response_limit(wave(), pulses_ms=(0, 10.5)) == pytest.approx(0.08)


def test_response_limit_with_nothing_in_the_window():
    short = wave()
    short = short[short["time_ms"] < 2.5]
    assert np.isnan(plots.response_limit(short))


def test_draw_waveforms_one_line_per_channel():
    data = lead_table()
    ax = new_axes()
    lines = plots.draw_waveforms(ax, data)
    assert len(lines) == 4 and lines == traces(ax)
    for line, pair in zip(lines, PAIRS):
        channel = f"lead1_c{pair[0]}-lead1_c{pair[1]}"
        mine = data[data["channel"] == channel]
        assert line.get_label() == channel
        np.testing.assert_array_equal(line.get_xdata(), mine["time_ms"].to_numpy())
        np.testing.assert_array_equal(line.get_ydata(), mine["value_mV"].to_numpy())
    assert len({line.get_color() for line in lines}) == 4
    #the whole trace is drawn and the limits do the cutting: the default window, and 10% over the largest response
    assert ax.get_xlim() == pytest.approx((-2, 25))
    assert ax.get_ylim() == pytest.approx((-0.11, 0.11))
    assert ax.get_xlabel() == "time after the pulse (ms)" and ax.get_ylabel() == "mV"
    #a zero line, and a mark at the pulse
    assert len(marks(ax, "zero")) == 1 and list(marks(ax, "zero")[0].get_ydata()) == [0, 0]
    assert [list(m.get_xdata()) for m in marks(ax, "pulse")] == [[0, 0]]


def test_draw_waveforms_limits_and_labels_given():
    data = lead_table()
    ax = new_axes()
    plots.draw_waveforms(ax, data, xlim=(0, 10), ylim=0.15, xlabel=None, ylabel="z")
    assert ax.get_xlim() == pytest.approx((0, 10)) and ax.get_ylim() == pytest.approx((-0.15, 0.15))
    assert ax.get_xlabel() == "" and ax.get_ylabel() == "z"
    ax = new_axes()
    plots.draw_waveforms(ax, data, ylim=(-0.05, 0.02))
    assert ax.get_ylim() == pytest.approx((-0.05, 0.02))


def test_draw_waveforms_order_colors_and_labels():
    data = lead_table()
    channels = [f"lead1_c{a}-lead1_c{b}" for a, b in PAIRS]
    ax = new_axes()
    lines = plots.draw_waveforms(ax, data, order=channels[::-1], colors={channels[0]: "#111111"},
                                 labels={c: plots.pair_name(c) for c in channels})
    assert [line.get_label() for line in lines] == ["c8-c567", "c5-c7", "c7-c6", "c6-c5"]
    assert lines[-1].get_color() == "#111111"
    #a value with no color given takes the fixed slots in the order drawn
    assert [line.get_color() for line in lines[:3]] == list(plots.CATEGORICAL[:3])
    #a line asked for that the table doesn't hold is an error, not a blank
    with pytest.raises(ValueError, match="lead1_c1-lead1_c8"):
        plots.draw_waveforms(new_axes(), data, order=channels + ["lead1_c1-lead1_c8"])


def test_draw_waveforms_by_another_column():
    #one channel, a line per condition
    data = pd.concat([wave(c, size=s) for c, s in CONDITION_SIZES.items()], ignore_index=True)
    ax = new_axes()
    lines = plots.draw_waveforms(ax, data, by="condition")
    assert [line.get_label() for line in lines] == ["single_1", "single_2", "single_5"]
    assert ax.get_ylim() == pytest.approx((-0.22, 0.22)) #single_5 is 2.0: 0.10 * 2.0 * 1.1


def test_draw_waveforms_marks_every_pulse():
    data = lead_table("pp20_3", second_ms=7.69)
    ax = new_axes()
    plots.draw_waveforms(ax, data, pulses_ms=(0, 7.69))
    assert [list(m.get_xdata()) for m in marks(ax, "pulse")] == [[0, 0], [7.69, 7.69]]
    assert ax.get_ylim() == pytest.approx((-0.11, 0.11)) #not the 100 mV second artifact


def test_draw_waveforms_refuses_two_traces_in_one_line():
    #two patients under one channel would be drawn as one zigzag line
    two = pd.concat([lead_table(study="s1"), lead_table(study="s2")], ignore_index=True)
    with pytest.raises(ValueError, match="study_id"):
        plots.draw_waveforms(new_axes(), two)
    #two pulses of a burst
    burst = pd.concat([lead_table("bursthf_1", pulse=1), lead_table("bursthf_1", pulse=2)], ignore_index=True)
    with pytest.raises(ValueError, match="pulse"):
        plots.draw_waveforms(new_axes(), burst)
    #a table that lost the column that told them apart: the times repeat
    with pytest.raises(ValueError, match="time"):
        plots.draw_waveforms(new_axes(), two.drop(columns="study_id"))
    #nothing was drawn by a refused call
    ax = new_axes()
    with pytest.raises(ValueError):
        plots.draw_waveforms(ax, two)
    assert not ax.lines


def test_draw_waveforms_refuses_what_it_cannot_draw():
    data = lead_table()
    with pytest.raises(ValueError, match="no rows"):
        plots.draw_waveforms(new_axes(), data.iloc[:0])
    with pytest.raises(ValueError, match="value_z"):
        plots.draw_waveforms(new_axes(), data, value="value_z")
    with pytest.raises(ValueError, match="depth"):
        plots.draw_waveforms(new_axes(), data, by="depth")
    #no sample in the response window: the limits have to be given
    early = data[data["time_ms"] < 2.5]
    with pytest.raises(ValueError, match="ylim"):
        plots.draw_waveforms(new_axes(), early)
    assert len(plots.draw_waveforms(new_axes(), early, ylim=1.0)) == 4
    #more lines than fixed colors
    many = pd.concat([wave(f"single_{k}", size=1.0) for k in (1, 2, 3, 4, 5)]
                     + [wave(f"pp1_{k}", size=1.0) for k in (1, 2, 3, 4)], ignore_index=True)
    with pytest.raises(ValueError, match="colors"):
        plots.draw_waveforms(new_axes(), many, by="condition")


def panel(fig, row, column, columns=3):
    return fig.axes[row * columns + column]


def test_crosstalk_grid_is_recording_lead_by_condition():
    data = singles_table()
    fig = plots.crosstalk_grid(data)
    assert isinstance(fig, Figure) and len(fig.axes) == 6
    for r, lead in enumerate(("lead1", "lead2")):
        for c, condition in enumerate(("single_1", "single_2", "single_5")):
            ax = panel(fig, r, c)
            lines = traces(ax)
            assert [line.get_label() for line in lines] == ["c6-c5", "c7-c6", "c5-c7", "c8-c567"]
            for line, pair in zip(lines, PAIRS):
                mine = data[(data["channel"] == f"{lead}_c{pair[0]}-{lead}_c{pair[1]}")
                            & (data["condition"] == condition)]
                np.testing.assert_array_equal(line.get_ydata(), mine["value_mV"].to_numpy())
                np.testing.assert_array_equal(line.get_xdata(), mine["time_ms"].to_numpy())
            assert ax.get_xlim() == pytest.approx((-2, 25))
    #a pair keeps its color on both leads and in every condition
    colors = [[line.get_color() for line in traces(ax)] for ax in fig.axes]
    assert all(c == colors[0] for c in colors) and len(set(colors[0])) == 4


def test_crosstalk_grid_rows_share_their_y_limits():
    fig = plots.crosstalk_grid(singles_table())
    #a row's limit is 10% over its largest response: single_5 (2.0) on c6-c5 (1.0), times the lead's size
    for c in range(3):
        assert panel(fig, 0, c).get_ylim() == pytest.approx((-0.22, 0.22))
        assert panel(fig, 1, c).get_ylim() == pytest.approx((-0.022, 0.022))


def test_crosstalk_grid_y_limits_of_its_own_or_given():
    data = singles_table()
    fig = plots.crosstalk_grid(data, sharey="none")
    assert panel(fig, 0, 0).get_ylim() == pytest.approx((-0.11, 0.11))
    assert panel(fig, 0, 1).get_ylim() == pytest.approx((-0.055, 0.055))
    assert panel(fig, 0, 2).get_ylim() == pytest.approx((-0.22, 0.22))
    assert panel(fig, 1, 1).get_ylim() == pytest.approx((-0.0055, 0.0055))
    fig = plots.crosstalk_grid(data, ylim={"lead1": 0.15, "lead2": 0.05})
    assert panel(fig, 0, 2).get_ylim() == pytest.approx((-0.15, 0.15))
    assert panel(fig, 1, 0).get_ylim() == pytest.approx((-0.05, 0.05))
    fig = plots.crosstalk_grid(data, ylim=0.3, xlim=(0, 15))
    assert all(ax.get_ylim() == pytest.approx((-0.3, 0.3)) for ax in fig.axes)
    assert all(ax.get_xlim() == pytest.approx((0, 15)) for ax in fig.axes)
    with pytest.raises(ValueError, match="sharey"):
        plots.crosstalk_grid(data, sharey="col")
    with pytest.raises(ValueError, match="lead2"):
        plots.crosstalk_grid(data, ylim={"lead1": 0.15})


def test_crosstalk_grid_says_who_fired_and_who_recorded():
    fig = plots.crosstalk_grid(singles_table())
    titles = [panel(fig, 0, c).get_title() for c in range(3)]
    assert titles[0].startswith("single_1") and "lead 1 (STN) fires" in titles[0]
    assert titles[1].startswith("single_2") and "lead 2 (GPi) fires" in titles[1]
    assert titles[2].startswith("single_5") and "both leads fire" in titles[2]
    assert all("n = 15" in title for title in titles)
    assert all(panel(fig, 1, c).get_title() == "" for c in range(3)) #the columns are named once, on top
    assert "lead 1 (STN)" in panel(fig, 0, 0).get_ylabel() and "mV" in panel(fig, 0, 0).get_ylabel()
    assert "lead 2 (GPi)" in panel(fig, 1, 0).get_ylabel()
    assert panel(fig, 0, 1).get_ylabel() == ""
    assert fig.get_supxlabel() == "time after the pulse (ms)"
    assert "s1" in fig.get_suptitle() and "crosstalk" in fig.get_suptitle()
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["c6-c5", "c7-c6", "c5-c7", "c8-c567"]
    assert plots.crosstalk_grid(singles_table(), title="mine").get_suptitle() == "mine"


def test_crosstalk_grid_conditions_picked_and_ordered():
    data = singles_table()
    fig = plots.crosstalk_grid(data, conditions=["single_5", "single_1"])
    assert len(fig.axes) == 4
    assert panel(fig, 0, 0, 2).get_title().startswith("single_5")
    assert panel(fig, 0, 1, 2).get_title().startswith("single_1")
    #the rows share limits over the conditions shown only: single_5 sets it
    assert panel(fig, 0, 1, 2).get_ylim() == pytest.approx((-0.22, 0.22))
    assert plots.crosstalk_grid(data, conditions=["single_1"]).axes[0].get_ylim() == pytest.approx((-0.11, 0.11))
    with pytest.raises(ValueError, match="single_3"):
        plots.crosstalk_grid(data, conditions=["single_1", "single_3"])


def test_crosstalk_grid_default_order_is_the_protocols():
    names = ["bursthf_1", "pp10_2", "single_5", "pp5_3", "pp10_1", "single_1", "burstlf_2"]
    data = pd.concat([wave(n, pulse=10 if n.startswith("burst") else None) for n in names], ignore_index=True)
    fig = plots.crosstalk_grid(data, ylim=1.0)
    assert [ax.get_title().split()[0] for ax in fig.axes] == ["single_1", "single_5", "pp5_3", "pp10_1", "pp10_2",
                                                              "bursthf_1", "burstlf_2"]
    #a burst's panel names its pulse
    assert "pulse 10" in fig.axes[5].get_title()


def test_crosstalk_grid_one_patient_at_a_time():
    two = pd.concat([singles_table("s1"), singles_table("s2")], ignore_index=True)
    with pytest.raises(ValueError, match="one block"):
        plots.crosstalk_grid(two)
    with pytest.raises(ValueError, match="no rows"):
        plots.crosstalk_grid(two.iloc[:0])


def test_crosstalk_grid_a_missing_panel_says_so():
    data = singles_table()
    data = data[~((data["lead"] == "lead2") & (data["condition"] == "single_2"))]
    fig = plots.crosstalk_grid(data)
    empty = panel(fig, 1, 1)
    assert not traces(empty) and [t.get_text() for t in empty.texts] == ["no waveform"]
    assert len(traces(panel(fig, 1, 0))) == 4
    #a pair left out on one lead: the others keep their colors
    data = singles_table()
    data = data[data["channel"] != "lead1_c6-lead1_c5"]
    fig = plots.crosstalk_grid(data)
    top, bottom = traces(panel(fig, 0, 0)), traces(panel(fig, 1, 0))
    assert [line.get_label() for line in top] == ["c7-c6", "c5-c7", "c8-c567"]
    assert [line.get_color() for line in top] == [line.get_color() for line in bottom[1:]]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["c6-c5", "c7-c6", "c5-c7", "c8-c567"]


def test_crosstalk_grid_pairs_mark_both_pulses():
    gap = crosstalk.PAIR_GAPS_MS[20]
    assert gap == 7.69
    data = pd.concat([wave("pp20_3", lead, pair, PAIR_SIZES[pair], second_ms=gap)
                      for lead in SIZES for pair in PAIRS]
                     + [wave("single_1", lead, pair, PAIR_SIZES[pair]) for lead in SIZES for pair in PAIRS],
                     ignore_index=True)
    fig = plots.crosstalk_grid(data)
    single, pair = panel(fig, 0, 0, 2), panel(fig, 0, 1, 2)
    assert [list(m.get_xdata()) for m in marks(single, "pulse")] == [[0, 0]]
    assert [list(m.get_xdata()) for m in marks(pair, "pulse")] == [[0, 0], [gap, gap]]
    #the second artifact (100 mV) doesn't set the limits
    assert pair.get_ylim() == pytest.approx((-0.11, 0.11))
    #the time window grows by the longest gap shown, the same for every panel
    assert all(ax.get_xlim() == pytest.approx((-2, 25 + gap)) for ax in fig.axes)
    assert "7.69 ms" in pair.get_title() and "lead 1 (STN), then lead 2 (GPi)" in pair.get_title()
    #the pairs one voice gives say so
    twice = pd.concat([wave(f"pp5_{v}", second_ms=0.96) for v in (1, 2, 4, 5)], ignore_index=True)
    titles = [ax.get_title().split("\n")[1] for ax in plots.crosstalk_grid(twice, ylim=1.0).axes]
    assert titles == ["lead 1 (STN) fires twice", "lead 2 fires twice", "lead 2, then lead 1 (STN)",
                      "both leads fire twice"]
    assert fig.get_supxlabel() == "time after the first pulse (ms)"


def test_figures_leave_the_callers_settings_alone(tmp_path):
    before = dict(matplotlib.rcParams)
    fig = plots.crosstalk_grid(singles_table())
    assert dict(matplotlib.rcParams) == before
    #the caller saves it, and closes it: until then it is one of pyplot's figures (a notebook shows it by itself)
    fig.savefig(tmp_path / "grid.png")
    assert (tmp_path / "grid.png").stat().st_size > 10_000
    assert plt.fignum_exists(fig.number)
    plt.close(fig)
    assert not plt.get_fignums()
    #the style is the module's, whatever the caller's settings are
    assert not panel(fig, 0, 0).spines["top"].get_visible()
    with matplotlib.rc_context(plots.STYLE):
        pass #the settings are all real rcParams (an unknown name raises here)


def test_a_setting_the_backend_changes_is_not_undone(monkeypatch):
    #in a notebook the first figure loads the backend, which turns interactive mode on. Made under STYLE, that was
    #undone when STYLE came off, and later figures neither showed nor closed. Here a stand-in turns it on
    made = plt.figure

    def figure_that_loads_a_backend(*args, **kwargs):
        plt.ion()
        return made(*args, **kwargs)

    monkeypatch.setattr(plt, "figure", figure_that_loads_a_backend)
    assert not matplotlib.is_interactive()
    try:
        plots.crosstalk_grid(singles_table())
        assert matplotlib.is_interactive()
    finally:
        plt.ioff()


def test_crosstalk_grid_on_a_block_from_preprocess_dbs(tmp_path):
    #the table crosstalk_waveforms gives is the table the figure reads
    block_file = pytest.importorskip("preprocess_dbs.block_file")
    pp_crosstalk = pytest.importorskip("preprocess_dbs.crosstalk")
    import warnings

    from preprocess_dbs.pipeline import run_block
    from preprocess_dbs.testing import make_crosstalk_block

    conditions = ["single_1", "single_2", "single_5"]
    cases = tmp_path / "cases"
    cases.mkdir()
    pd.DataFrame([{"study_id": "synthetic", "block": "crosstalk", "stage": "stage1", "target": "STN+GPi",
                   "leads_in_place": "2", "stim_contacts": pp_crosstalk.STIM_CONTACTS, "status": "match"}]
                 ).to_csv(cases / "blocks.csv", index=False)
    pd.DataFrame([{"study_id": "synthetic", "target1": "STN", "target2": "GPi",
                   "lead_model": "medtronic_directional_8"}]).to_csv(cases / "cases.csv", index=False)
    make_crosstalk_block(tmp_path / "crosstalk.h5", conditions, repeats=2)
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp.setattr(pp_crosstalk, "SEQUENCE", conditions * 2)
        result = run_block(tmp_path / "crosstalk.h5", cases, profile="crosstalk")
    path = block_file.write_block(result, tmp_path / "out" / "crosstalk.h5")
    waves = crosstalk.crosstalk_waveforms([path], conditions=conditions)
    fig = plots.crosstalk_grid(waves)
    assert len(fig.axes) == 6 and all(len(traces(ax)) == 4 for ax in fig.axes)
    assert "synthetic" in fig.get_suptitle() and "n = 2" in fig.axes[0].get_title()
    ax = fig.axes[0]
    mine = waves[(waves["channel"] == "lead1_c6-lead1_c5") & (waves["condition"] == "single_1")]
    np.testing.assert_array_equal(traces(ax)[0].get_ydata(), mine["value_mV"].to_numpy())
    #the limits come from the response, far under the artifact
    assert ax.get_ylim()[1] < mine["value_mV"].abs().max() / 10


#from the outside check (Codex, 2026-12-17)

def exact_table():
    #a sample on every half millisecond from -2 to 45 ms, each with its own size: the value at t ms is 1 + t / 100,
    #so the largest sample kept is the latest one kept
    t = np.arange(-4, 91) / 2
    return pd.DataFrame({"channel": "a", "time_ms": t, "value_mV": 1 + t / 100})


def test_response_limit_edges_are_exact():
    data = exact_table()
    #one pulse: 3 to 20 ms, both ends in. The latest sample kept is at 20
    assert plots.response_limit(data) == pytest.approx(1.20)
    assert plots.response_limit(data, window_ms=(3, 19.75)) == pytest.approx(1.195)
    #the start is in too: turned upside down, the largest is the earliest sample kept, at 3 ms
    down = data.assign(value_mV=2 - data["value_mV"])
    assert plots.response_limit(down) == pytest.approx(0.97)
    #a second pulse at 17.5 leaves out the samples after 16.5 and before 20.5 (both of those kept), and the window
    #runs to 37.5: the latest sample kept is at 37.5, and the earliest for the upside-down table is still at 3
    assert plots.response_limit(data, pulses_ms=(0, 17.5)) == pytest.approx(1.375)
    #a second pulse at 34 moves the end to 54, past the table (45). The samples at 33 and 37 are kept, the ones
    #between are not: cut the table at 36.5 and the latest kept is at 33
    assert plots.response_limit(data[data["time_ms"] <= 36.5], pulses_ms=(0, 34)) == pytest.approx(1.33)
    assert plots.response_limit(data[data["time_ms"] <= 37.0], pulses_ms=(0, 34)) == pytest.approx(1.37)
    #pulses in any order, and from an iterator
    assert plots.response_limit(data, pulses_ms=iter((17.5, 0))) == pytest.approx(1.375)


def test_response_limit_passes_over_what_is_not_a_number():
    data = exact_table()
    data.loc[data["time_ms"] == 20.0, "value_mV"] = np.nan
    data.loc[data["time_ms"] == 19.5, "value_mV"] = np.inf
    assert plots.response_limit(data) == pytest.approx(1.19) #the sample at 19 ms
    data.loc[(data["time_ms"] >= 3) & (data["time_ms"] <= 20), "value_mV"] = np.nan
    assert np.isnan(plots.response_limit(data))


def test_draw_waveforms_reads_labels_of_any_type():
    #a table read back from a CSV: pulse is a float column (blank for singles). Two pulses whose times don't
    #overlap would join into one line with no time twice
    one, two = lead_table("bursthf_1", pulse=1), lead_table("bursthf_1", pulse=2)
    joined = pd.concat([one[one["time_ms"] < 4], two[two["time_ms"] >= 4]], ignore_index=True)
    joined["pulse"] = joined["pulse"].astype(float)
    with pytest.raises(ValueError, match="pulse"):
        plots.draw_waveforms(new_axes(), joined)
    #patients named by a number
    a, b = lead_table(study="s1"), lead_table(study="s2")
    numbered = pd.concat([a[a["time_ms"] < 4], b[b["time_ms"] >= 4]], ignore_index=True)
    numbered["study_id"] = numbered["study_id"].map({"s1": 3008.0, "s2": 3009.0})
    with pytest.raises(ValueError, match="study_id"):
        plots.draw_waveforms(new_axes(), numbered)


def test_draw_waveforms_takes_one_trace_however_it_is_written():
    data = lead_table()
    #a blank written two ways in one trace is one value
    mixed = data.copy()
    mixed["pulse"] = pd.Series([None, np.nan] * (len(mixed) // 2), dtype=object)
    assert len(plots.draw_waveforms(new_axes(), mixed)) == 4
    #a column that counts the rows doesn't label a trace, and columns named value... or time... are samples
    extra = data.reset_index().assign(value_z=lambda d: d["value_mV"] / 0.01, time_s=lambda d: d["time_ms"] / 1000)
    lines = plots.draw_waveforms(new_axes(), extra, value="value_z", ylim=20)
    assert len(lines) == 4 and lines[0].get_ydata().max() == pytest.approx(15000)
    #iterators are read once
    channels = [f"lead1_c{a}-lead1_c{b}" for a, b in PAIRS]
    ax = new_axes()
    lines = plots.draw_waveforms(ax, lead_table("pp20_3", second_ms=7.69), order=iter(channels[:2]),
                                 pulses_ms=iter((0, 7.69)))
    assert len(lines) == 2 and [list(m.get_xdata()) for m in marks(ax, "pulse")] == [[0, 0], [7.69, 7.69]]
    assert ax.get_ylim() == pytest.approx((-0.11, 0.11))


def test_draw_waveforms_limits_only_from_the_lines_drawn():
    #two channels asked for: the limits come from them (c7-c6 0.5 and c5-c7 0.25), not from c6-c5 (1.0)
    data = lead_table()
    channels = [f"lead1_c{a}-lead1_c{b}" for a, b in PAIRS]
    ax = new_axes()
    plots.draw_waveforms(ax, data, order=channels[1:3])
    assert ax.get_ylim() == pytest.approx((-0.055, 0.055))
    with pytest.raises(ValueError, match="twice"):
        plots.draw_waveforms(new_axes(), data, order=[channels[1], channels[1]])


def test_draw_waveforms_a_color_given_is_not_given_again():
    data = lead_table()
    channels = [f"lead1_c{a}-lead1_c{b}" for a, b in PAIRS]
    lines = plots.draw_waveforms(new_axes(), data, colors={channels[1]: plots.CATEGORICAL[0]})
    colors = [line.get_color() for line in lines]
    assert colors[1] == plots.CATEGORICAL[0] and len(set(colors)) == 4
    assert colors[0] == plots.CATEGORICAL[1] and colors[2] == plots.CATEGORICAL[2]


def test_draw_waveforms_checks_limits_and_colors_before_drawing():
    data = lead_table()
    for bad in (0, np.nan, np.inf, (0.1, -0.1), (0.0, 0.0), (-np.inf, 1.0)):
        ax = new_axes()
        with pytest.raises(ValueError, match="ylim"):
            plots.draw_waveforms(ax, data, ylim=bad)
        assert not ax.lines
    ax = new_axes()
    with pytest.raises(ValueError, match="not-a-color"):
        plots.draw_waveforms(ax, data, colors={"lead1_c6-lead1_c5": "not-a-color"})
    assert not ax.lines


def test_crosstalk_grid_refuses_names_that_are_not_the_protocols():
    for name in ("nonsense_1", "single_3", "pp20_3_4", "pp50_1", "burstxf_2"):
        with pytest.raises(ValueError, match=name):
            plots.crosstalk_grid(wave("single_1").assign(condition=name), ylim=1.0)
        assert not plt.get_fignums()


def test_crosstalk_grid_one_pulse_of_a_burst():
    #pulse 1 on one lead and pulse 2 on the other: no line holds two traces, and the column would still be two pulses
    data = pd.concat([wave("bursthf_1", "lead1", pulse=1), wave("bursthf_1", "lead2", pulse=2)], ignore_index=True)
    with pytest.raises(ValueError, match="pulse"):
        plots.crosstalk_grid(data)
    assert not plt.get_fignums()


def test_crosstalk_grid_says_whose_pulse_a_burst_pulse_is():
    #in a burst where the leads take turns (_3: lead 1 first, _4: lead 2 first) the odd pulses are the first lead's
    def second_line(condition, pulse):
        data = pd.concat([wave(condition, lead, pulse=pulse) for lead in ("lead1", "lead2")], ignore_index=True)
        return plots.crosstalk_grid(data).axes[0].get_title().split("\n")[1:]

    assert second_line("bursthf_1", 10) == ["lead 1 (STN) fires"]
    assert second_line("burstlf_5", 10) == ["both leads fire"]
    assert second_line("bursthf_3", 20) == ["lead 1 (STN) and lead 2 (GPi) in turn", "pulse 20 is lead 2 (GPi)'s"]
    assert second_line("burstlf_3", 1) == ["lead 1 (STN) and lead 2 (GPi) in turn", "pulse 1 is lead 1 (STN)'s"]
    assert second_line("bursthf_4", 20) == ["lead 2 (GPi) and lead 1 (STN) in turn", "pulse 20 is lead 1 (STN)'s"]
    assert second_line("burstlf_4", 3) == ["lead 2 (GPi) and lead 1 (STN) in turn", "pulse 3 is lead 2 (GPi)'s"]


def test_crosstalk_grid_a_refused_figure_is_not_left_open():
    #the last panel's rows twice over: nothing says which is which, so its times repeat and drawing it is refused
    data = singles_table()
    last = data[(data["lead"] == "lead2") & (data["condition"] == "single_5")]
    with pytest.raises(ValueError, match="time"):
        plots.crosstalk_grid(pd.concat([data, last], ignore_index=True), ylim=1.0)
    assert not plt.get_fignums()


def test_crosstalk_grid_a_target_left_blank():
    data = singles_table()
    for blank in (np.nan, None, ""):
        fig = plots.crosstalk_grid(data.assign(target=blank))
        assert fig.axes[0].get_title().split("\n")[1] == "lead 1 fires"
        assert fig.axes[0].get_ylabel() == "recorded on lead 1\nmV"


def test_crosstalk_grid_sharey_all_links_every_panel():
    fig = plots.crosstalk_grid(singles_table(), sharey="all")
    assert all(ax.get_ylim() == pytest.approx((-0.22, 0.22)) for ax in fig.axes)
    assert fig.axes[0].get_shared_y_axes().joined(fig.axes[0], fig.axes[5])
    fig = plots.crosstalk_grid(singles_table())
    assert fig.axes[0].get_shared_y_axes().joined(fig.axes[0], fig.axes[2])
    assert not fig.axes[0].get_shared_y_axes().joined(fig.axes[0], fig.axes[5])


#measures: per-patient values joined by lines, and the group mean

MEASURE_CONDITIONS = ["single_1", "single_2", "single_5"]
MEAN_LABEL = "mean of the patients\nwith a value there" #the legend says whose mean it is


def measure_table(patients=("p1", "p2", "p3")):
    """
    A made-up crosstalk measure table, one row per (patient, lead, pair, condition), as crosstalk_erna_mV.csv has:
        rms = patient number + 10 * condition number + 100 * pair number (+ 1000 on lead 2)
    so for 3 patients the mean over patients is the middle patient's value
    """
    rows = []
    for p, patient in enumerate(patients, start=1):
        for lead in ("lead1", "lead2"):
            for k, pair in enumerate(PAIRS, start=1):
                for c, condition in enumerate(MEASURE_CONDITIONS, start=1):
                    variant = int(condition.split("_")[1])
                    rows.append({"study_id": patient, "block": "crosstalk", "condition": condition, "pulse": np.nan,
                                 "channel": f"{lead}_c{pair[0]}-{lead}_c{pair[1]}", "lead": lead,
                                 "target": {"lead1": "stn", "lead2": "gpi"}[lead], "voices": VOICES[variant],
                                 "lead_fires": lead in FIRING[variant], "nave": 15,
                                 "rms": float(p + 10 * c + 100 * k + (1000 if lead == "lead2" else 0)),
                                 "n_peaks": float(c)})
    return pd.DataFrame(rows)


def one_panel_table():
    #one lead and one pair: one row per (patient, condition)
    m = measure_table()
    return m[(m["lead"] == "lead1") & (m["channel"] == "lead1_c6-lead1_c5")]


def patient_lines(ax):
    return [line for line in ax.lines if line.get_gid() == "patient"]


def counts(ax):
    #the counts written at the foot of a panel as {x position: text}, with their one "n" checked on the way
    held = {text.xy[0]: text.get_text() for text in ax.texts if text.get_gid() == "count"}
    assert [text.get_text() for text in ax.texts if text.get_gid() == "count_name"] == (["n"] if held else [])
    return held


def test_draw_patient_lines_a_line_per_patient_and_the_mean():
    data = one_panel_table()
    ax = new_axes()
    drawn = plots.draw_patient_lines(ax, data, "condition", "rms")
    assert list(drawn["patients"]) == ["p1", "p2", "p3"]
    #pair 1 on lead 1: patient number + 10 * condition number + 100
    for p, (patient, line) in enumerate(drawn["patients"].items(), start=1):
        assert line.get_label() == patient and line.get_gid() == "patient"
        assert list(line.get_xdata()) == [0, 1, 2]
        assert list(line.get_ydata()) == [p + 110, p + 120, p + 130]
    assert list(drawn["mean"].get_ydata()) == [112, 122, 132] and drawn["mean"].get_label() == "mean"
    assert list(drawn["mean"].get_xdata()) == [0, 1, 2] and drawn["mean"].get_gid() == "mean"
    assert [tick.get_text() for tick in ax.get_xticklabels()] == MEASURE_CONDITIONS
    assert list(ax.get_xticks()) == [0, 1, 2] and ax.get_xlim() == (-0.5, 2.5)
    assert ax.get_ylabel() == "rms"
    #every patient the same quiet color unless colors are given, and the mean on top of them
    assert len({line.get_color() for line in drawn["patients"].values()}) == 1
    assert drawn["mean"].get_zorder() > max(line.get_zorder() for line in drawn["patients"].values())
    assert drawn["mean"].get_linewidth() > max(line.get_linewidth() for line in drawn["patients"].values())
    assert counts(ax) == {} #every patient has a value everywhere: nothing to say


def test_draw_patient_lines_order_labels_colors():
    data = one_panel_table()
    ax = new_axes()
    drawn = plots.draw_patient_lines(ax, data, "condition", "rms", order=iter(["single_5", "single_1"]),
                                     labels={"single_5": "both", "single_1": "lead 1"},
                                     colors={"p1": "#111111", "p2": "#222222", "p3": "#333333"}, mean=False,
                                     ylabel="RMS (mV)")
    assert drawn["mean"] is None and not [line for line in ax.lines if line.get_gid() == "mean"]
    assert list(drawn["patients"]["p2"].get_ydata()) == [132, 112]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["both", "lead 1"]
    assert [line.get_color() for line in drawn["patients"].values()] == ["#111111", "#222222", "#333333"]
    assert ax.get_ylabel() == "RMS (mV)"
    #a patient with no color given keeps the quiet one
    ax = new_axes()
    drawn = plots.draw_patient_lines(ax, data, "condition", "rms", colors={"p2": "#222222"})
    assert drawn["patients"]["p2"].get_color() == "#222222"
    assert drawn["patients"]["p1"].get_color() == drawn["patients"]["p3"].get_color() == plots.PATIENT_COLOR


def test_draw_patient_lines_a_missing_value_is_a_gap_not_a_zero():
    data = one_panel_table().copy()
    #p1 has no value at single_2 (NaN), and p3 has no row at single_5
    data.loc[(data["study_id"] == "p1") & (data["condition"] == "single_2"), "rms"] = np.nan
    data = data[~((data["study_id"] == "p3") & (data["condition"] == "single_5"))]
    ax = new_axes()
    drawn = plots.draw_patient_lines(ax, data, "condition", "rms")
    np.testing.assert_array_equal(drawn["patients"]["p1"].get_ydata(), [111, np.nan, 131])
    np.testing.assert_array_equal(drawn["patients"]["p3"].get_ydata(), [113, 123, np.nan])
    #the mean is over the patients that have a value: (122 + 123) / 2 and (131 + 132) / 2
    assert list(drawn["mean"].get_ydata()) == [112, 122.5, 131.5]
    #and the panel says how many that is where it isn't everyone
    assert counts(ax) == {1: "2", 2: "2"}
    #the counts get a band of their own under the values, so one never sits on a point: the values run from 111
    #to 132, so 16% of 21 below and 6% above
    assert ax.get_ylim() == pytest.approx((111 - 3.36, 132 + 1.26))
    #no patient has a value: no mean there, and the count says 0
    data.loc[data["condition"] == "single_1", "rms"] = np.nan
    ax = new_axes()
    drawn = plots.draw_patient_lines(ax, data, "condition", "rms")
    np.testing.assert_array_equal(drawn["mean"].get_ydata(), [np.nan, 122.5, 131.5])
    assert counts(ax) == {0: "0", 1: "2", 2: "2"}


def test_draw_patient_lines_one_value_per_patient():
    #four pairs under one condition: which one is the patient's value is the caller's choice, not an average here
    m = measure_table()
    lead = m[m["lead"] == "lead1"]
    ax = new_axes()
    with pytest.raises(ValueError, match="channel"):
        plots.draw_patient_lines(ax, lead, "condition", "rms")
    with pytest.raises(ValueError, match="no rows"):
        plots.draw_patient_lines(ax, lead.iloc[:0], "condition", "rms")
    with pytest.raises(ValueError, match="coastline"):
        plots.draw_patient_lines(ax, one_panel_table(), "condition", "coastline")
    with pytest.raises(ValueError, match="single_3"):
        plots.draw_patient_lines(ax, one_panel_table(), "condition", "rms", order=["single_1", "single_3"])
    with pytest.raises(ValueError, match="twice"):
        plots.draw_patient_lines(ax, one_panel_table(), "condition", "rms", order=["single_1", "single_1"])
    with pytest.raises(ValueError, match="not-a-color"):
        plots.draw_patient_lines(ax, one_panel_table(), "condition", "rms", colors={"p1": "not-a-color"})
    #a patient with no name can't be told from another
    blank = one_panel_table().copy()
    blank.loc[blank["study_id"] == "p2", "study_id"] = None
    with pytest.raises(ValueError, match="study_id"):
        plots.draw_patient_lines(ax, blank, "condition", "rms")
    #text where a number belongs
    words = one_panel_table().astype({"rms": object})
    words.iloc[0, words.columns.get_loc("rms")] = "big"
    with pytest.raises(ValueError, match="rms"):
        plots.draw_patient_lines(ax, words, "condition", "rms")
    assert not ax.lines and not ax.texts #nothing was drawn by any of the refused calls


def test_crosstalk_measure_grid_is_recording_lead_by_pair():
    m = measure_table()
    fig = plots.crosstalk_measure_grid(m, "rms")
    assert len(fig.axes) == 8
    for r, lead in enumerate(("lead1", "lead2")):
        for k in range(4):
            ax = panel(fig, r, k, 4)
            lines = patient_lines(ax)
            assert [line.get_label() for line in lines] == ["p1", "p2", "p3"]
            base = 100 * (k + 1) + (1000 if lead == "lead2" else 0)
            assert list(lines[0].get_ydata()) == [base + 11, base + 21, base + 31]
            mean = [line for line in ax.lines if line.get_gid() == "mean"]
            assert len(mean) == 1 and list(mean[0].get_ydata()) == [base + 12, base + 22, base + 32]
    assert [panel(fig, 0, k, 4).get_title() for k in range(4)] == ["c6-c5", "c7-c6", "c5-c7", "c8-c567"]
    assert panel(fig, 0, 0, 4).get_ylabel() == "recorded on lead 1 (STN)\nrms"
    assert panel(fig, 1, 0, 4).get_ylabel() == "recorded on lead 2 (GPi)\nrms"
    ticks = [tick.get_text() for tick in panel(fig, 1, 0, 4).get_xticklabels()]
    assert ticks == ["single_1\nSTN fires", "single_2\nGPi fires", "single_5\nboth fire"]
    #a patient keeps its color in every panel, and the legend names the patients and the mean
    colors = [[line.get_color() for line in patient_lines(ax)] for ax in fig.axes]
    assert all(c == colors[0] for c in colors) and len(set(colors[0])) == 3
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["p1", "p2", "p3", MEAN_LABEL]
    assert fig.get_suptitle() == "crosstalk rms: 3 patients"
    #a lead's panels share their y axis, so the pairs compare along a row. The leads don't
    assert panel(fig, 0, 0, 4).get_ylim() == panel(fig, 0, 3, 4).get_ylim()
    assert panel(fig, 0, 0, 4).get_ylim() != panel(fig, 1, 0, 4).get_ylim()
    assert panel(fig, 0, 0, 4).get_shared_y_axes().joined(panel(fig, 0, 0, 4), panel(fig, 0, 3, 4))
    assert not panel(fig, 0, 0, 4).get_shared_y_axes().joined(panel(fig, 0, 0, 4), panel(fig, 1, 0, 4))
    #sharey="none": every panel its own
    fig = plots.crosstalk_measure_grid(m, "rms", sharey="none")
    assert panel(fig, 0, 0, 4).get_ylim() != panel(fig, 0, 3, 4).get_ylim()


def test_crosstalk_measure_grid_picks_and_refuses():
    m = measure_table()
    fig = plots.crosstalk_measure_grid(m, "n_peaks", conditions=["single_5", "single_1"], ylabel="peaks",
                                       title="mine", colors={"p1": "#111111", "p2": "#222222", "p3": "#333333"})
    ax = fig.axes[0]
    assert list(patient_lines(ax)[0].get_ydata()) == [3, 1]
    assert ax.get_ylabel() == "recorded on lead 1 (STN)\npeaks" and fig.get_suptitle() == "mine"
    assert [line.get_color() for line in patient_lines(ax)] == ["#111111", "#222222", "#333333"]
    for wrong, said in [({"conditions": ["single_3"]}, "single_3"), ({"conditions": ["pp20_1"]}, "pp20_1"),
                        ({"value": "amplitudes_1"}, "amplitudes_1"), ({"sharey": "all"}, "sharey"),
                        ({"colors": {"p1": "not-a-color"}}, "not-a-color")]:
        with pytest.raises(ValueError, match=said):
            plots.crosstalk_measure_grid(m, **{"value": "rms", **wrong})
    #one patient picked out by color: the others stay quiet, and the legend says which is which
    picked = plots.crosstalk_measure_grid(m, "rms", colors={"p2": "#ec4647"})
    assert [line.get_color() for line in patient_lines(picked.axes[0])] == [plots.PATIENT_COLOR, "#ec4647",
                                                                           plots.PATIENT_COLOR]
    assert [text.get_text() for text in picked.legends[0].get_texts()] == ["p2", "another patient", MEAN_LABEL]
    plt.close(picked)
    with pytest.raises(ValueError, match="no rows"):
        plots.crosstalk_measure_grid(m.iloc[:0], "rms")
    #two tables stacked (mV and z, or two blocks of one patient) are two values per patient: refused
    both = pd.concat([m.assign(units="V"), m.assign(units="z")], ignore_index=True)
    with pytest.raises(ValueError, match="units"):
        plots.crosstalk_measure_grid(both, "rms")
    #so are several pulses of a burst
    burst = m[m["condition"] == "single_1"].assign(condition="bursthf_1")
    burst = pd.concat([burst.assign(pulse=float(k)) for k in (9, 10)])
    with pytest.raises(ValueError, match="pulse"):
        plots.crosstalk_measure_grid(burst, "rms")
    assert plt.get_fignums() == [fig.number] #no refused figure is left open
    #more patients than fixed colors: every patient the same quiet color, and the legend says so
    many = measure_table(tuple(f"p{k}" for k in range(1, 10)))
    fig = plots.crosstalk_measure_grid(many, "rms")
    assert {line.get_color() for line in patient_lines(fig.axes[0])} == {plots.PATIENT_COLOR}
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["a patient", MEAN_LABEL]


def test_crosstalk_measure_grid_a_value_missing_keeps_its_place():
    #p3 has no single_2 on lead 1 c6-c5 at all, and nobody has single_5 on lead 2 c7-c6
    m = measure_table()
    gone = (m["study_id"] == "p3") & (m["condition"] == "single_2") & (m["channel"] == "lead1_c6-lead1_c5")
    nobody = (m["condition"] == "single_5") & (m["channel"] == "lead2_c7-lead2_c6")
    fig = plots.crosstalk_measure_grid(m[~gone & ~nobody], "rms")
    ax = panel(fig, 0, 0, 4)
    np.testing.assert_array_equal(patient_lines(ax)[2].get_ydata(), [113, np.nan, 133])
    assert counts(ax) == {1: "2"}
    #lead 1's panels share the band: its values run from 111 (p1, pair 1, single_1) to 433 (p3, pair 4, single_5)
    assert ax.get_ylim() == panel(fig, 0, 3, 4).get_ylim() == pytest.approx((111 - 0.16 * 322, 433 + 0.06 * 322))
    #the condition nobody has stays on the axis, empty: the other conditions don't move over
    ax = panel(fig, 1, 1, 4)
    np.testing.assert_array_equal(patient_lines(ax)[0].get_ydata(), [1211, 1221, np.nan])
    assert counts(ax) == {2: "0"}
    assert counts(panel(fig, 1, 0, 4)) == {}
    ticks = [tick.get_text() for tick in panel(fig, 1, 1, 4).get_xticklabels()]
    assert ticks == ["single_1\nSTN fires", "single_2\nGPi fires", "single_5\nboth fire"]
    #a patient with no rows on one lead is still a line in the legend, and a gap in that lead's panels
    fig = plots.crosstalk_measure_grid(m[~((m["study_id"] == "p2") & (m["lead"] == "lead2"))], "rms")
    assert [line.get_label() for line in patient_lines(panel(fig, 1, 0, 4))] == ["p1", "p2", "p3"]
    assert np.isnan(patient_lines(panel(fig, 1, 0, 4))[1].get_ydata()).all()
    #and the mean is the other two's: (1111 + 1113) / 2, and so on
    mean = next(line for line in panel(fig, 1, 0, 4).lines if line.get_gid() == "mean")
    assert list(mean.get_ydata()) == [1112, 1122, 1132]
    assert counts(panel(fig, 1, 0, 4)) == {0: "2", 1: "2", 2: "2"}
    assert counts(panel(fig, 0, 0, 4)) == {}


def test_crosstalk_measure_grid_one_pulse_of_a_burst():
    #a burst pulse is a condition like any other once one pulse is picked, and the title says which
    m = measure_table()
    last = m[m["condition"] == "single_1"].assign(condition="burstlf_3", pulse=20.0)
    whole = m[m["condition"] == "single_2"].assign(condition="bursthf_1", pulse=10.0)
    pair = m[m["condition"] == "single_5"].assign(condition="pp17_4")
    fig = plots.crosstalk_measure_grid(pd.concat([last, whole, pair]), "rms")
    ticks = [tick.get_text() for tick in panel(fig, 1, 0, 4).get_xticklabels()] #the bottom row carries the ticks
    assert ticks == ["pp17_4\n4.81 ms\nGPi, then STN", "bursthf_1\npulse 10\nSTN fires",
                     "burstlf_3\npulse 20\nGPi's turn"]
    assert list(patient_lines(fig.axes[0])[0].get_ydata()) == [131, 121, 111]
    #with no targets in the table the leads go by number
    fig = plots.crosstalk_measure_grid(m.drop(columns="target"), "rms")
    ticks = [tick.get_text() for tick in panel(fig, 1, 0, 4).get_xticklabels()]
    assert ticks == ["single_1\nlead 1 fires", "single_2\nlead 2 fires", "single_5\nboth fire"]
    assert fig.axes[0].get_ylabel() == "recorded on lead 1\nrms"


#from the outside check of the measure figures (Codex, 2026-12-18)

def small(x, y, patient=None, **more):
    #a little measure table: one row per value given
    return pd.DataFrame({"study_id": patient if patient is not None else ["a"] * len(x), "x": x, "y": y, **more})


def test_draw_patient_lines_matches_labels_by_one_rule():
    #true/false and 1/0 are equal in Python, and so they are here, the same way at every step
    drawn = plots.draw_patient_lines(new_axes(), small([True, False], [9.0, 13.0]), "x", "y", order=[1, 0])
    assert list(drawn["patients"]["a"].get_ydata()) == [9, 13]
    drawn = plots.draw_patient_lines(new_axes(), small([1, 0], [9.0, 13.0]), "x", "y", order=[True, False])
    assert list(drawn["patients"]["a"].get_ydata()) == [9, 13]
    #whole numbers read from a CSV as pandas' own integers
    table = small(pd.array([1, 2, 3], dtype="Int64"), [9.0, 13.0, 17.0])
    drawn = plots.draw_patient_lines(new_axes(), table, "x", "y", order=[3, 1])
    assert list(drawn["patients"]["a"].get_ydata()) == [17, 9]
    #a row with no x, or labels of two kinds, could be matched one way here and another there: refused
    ax = new_axes()
    for x in ([1, None], [1.0, np.nan], pd.array([1, pd.NA], dtype="Int64"), ["a", ""]):
        with pytest.raises(ValueError, match="have no x"):
            plots.draw_patient_lines(ax, small(x, [9.0, 13.0]), "x", "y")
    for x in ([1, "B"], [True, 2]):
        with pytest.raises(ValueError, match="more than one kind"):
            plots.draw_patient_lines(ax, small(x, [9.0, 13.0]), "x", "y")
    with pytest.raises(ValueError, match="no value of x"):
        plots.draw_patient_lines(ax, small([1, 2], [9.0, 13.0]), "x", "y", order=[])
    assert not ax.lines


def test_draw_patient_lines_a_patient_is_one_name():
    #1, True and "1" would be one patient by one rule and two by another: a column of mixed kinds is refused
    ax = new_axes()
    for names, said in [([1, True], "more than one kind"), ([1, "1"], "more than one kind"),
                        (["a", ""], "have no study_id"), (["a", None], "have no study_id")]:
        with pytest.raises(ValueError, match=said):
            plots.draw_patient_lines(ax, small([1, 2], [9.0, 13.0], patient=names), "x", "y")
    assert not ax.lines
    #numbers as patients sort as numbers, and the patient column can have another name
    table = small([1, 1, 1], [5.0, 6.0, 7.0], patient=[2, 10, 1]).rename(columns={"study_id": "subject"})
    drawn = plots.draw_patient_lines(new_axes(), table, "x", "y", patient="subject")
    assert list(drawn["patients"]) == [1, 2, 10]
    assert [line.get_label() for line in drawn["patients"].values()] == ["1", "2", "10"]
    assert list(drawn["mean"].get_ydata()) == [6]
    #one patient: the mean is that patient, and no count is written
    ax = new_axes()
    drawn = plots.draw_patient_lines(ax, small([1, 2], [9.0, 13.0]), "x", "y")
    assert list(drawn["mean"].get_ydata()) == [9, 13] and counts(ax) == {}
    #the patients are the ones with a row at an x that is drawn: b has none at x 1
    ax = new_axes()
    drawn = plots.draw_patient_lines(ax, small([1, 2], [9.0, 13.0], patient=["a", "b"]), "x", "y", order=[1])
    assert list(drawn["patients"]) == ["a"] and counts(ax) == {}


def test_draw_patient_lines_values_are_numbers():
    ax = new_axes()
    with pytest.raises(ValueError, match="infinite"):
        plots.draw_patient_lines(ax, small([1, 2], [9.0, np.inf]), "x", "y")
    with pytest.raises(ValueError, match="isn't a column of numbers"):
        plots.draw_patient_lines(ax, small([1, 2], pd.to_datetime(["2026-01-01", "2026-01-02"])), "x", "y")
    with pytest.raises(ValueError, match="isn't a column of numbers"):
        plots.draw_patient_lines(ax, small([1, 2], [True, False]), "x", "y")
    assert not ax.lines
    #a value at an x that isn't drawn is not read, so it can't stop the panel
    drawn = plots.draw_patient_lines(ax, small([1, 2], [9.0, np.inf]), "x", "y", order=[1])
    assert list(drawn["patients"]["a"].get_ydata()) == [9]
    #two rows at one x that differ only in a number with a fraction: the message still names the column
    twice = small([1, 1], [9.0, 13.0], depth=[1.5, 2.5])
    with pytest.raises(ValueError, match="depth"):
        plots.draw_patient_lines(new_axes(), twice, "x", "y")


def test_a_count_never_sits_on_a_point():
    #drawn for real: the count's box is under the lowest point of the panel
    data = one_panel_table()
    data = data[~((data["study_id"] == "p3") & (data["condition"] == "single_5"))]
    fig = plt.figure(figsize=(3, 2.2))
    ax = fig.subplots()
    plots.draw_patient_lines(ax, data, "condition", "rms")
    fig.canvas.draw()
    note = next(text for text in ax.texts if text.get_gid() == "count").get_window_extent()
    lowest = min(ax.transData.transform((x, y))[1] for line in ax.lines
                 for x, y in zip(line.get_xdata(), line.get_ydata()) if np.isfinite(y))
    assert note.y1 < lowest - 2 #pixels: clear of the marker's edge too


def burst_rows(condition, pulses):
    #a made-up burst: the single_1 rows of the measure table renamed, one copy per pulse value
    rows = measure_table()
    rows = rows[rows["condition"] == "single_1"].assign(condition=condition)
    return pd.concat([rows.assign(pulse=pulse) for pulse in pulses], ignore_index=True)


def test_a_burst_pulse_number_is_checked():
    #the number says whose pulse it is where the leads take turns, so a wrong or missing one is refused
    for condition, pulses, said in [("burstlf_3", [19.9], "19.9"), ("burstlf_3", [21.0], "1 to 20"),
                                    ("bursthf_1", [11.0], "1 to 10"), ("bursthf_1", [0.0], "1 to 10"),
                                    ("burstlf_3", [20.0, 19.0], "pick one pulse"),
                                    ("burstlf_3", ["twenty"], "isn't a number")]:
        with pytest.raises(ValueError, match=said):
            plots.crosstalk_measure_grid(burst_rows(condition, pulses), "rms")
    #half the patients' rows with no pulse: nothing says those are pulse 20
    rows = burst_rows("burstlf_3", [20.0])
    rows.loc[rows["study_id"] == "p2", "pulse"] = np.nan
    with pytest.raises(ValueError, match="no pulse"):
        plots.crosstalk_measure_grid(rows, "rms")
    with pytest.raises(ValueError, match="pulse"):
        plots.crosstalk_measure_grid(burst_rows("burstlf_3", [20.0]).drop(columns="pulse"), "rms")
    assert plt.get_fignums() == []

    def tick(condition, pulse):
        fig = plots.crosstalk_measure_grid(burst_rows(condition, [pulse]), "rms")
        return panel(fig, 1, 0, 4).get_xticklabels()[0].get_text()

    #a pulse written as text is still its number, and the odd pulses are the first lead's
    assert tick("burstlf_3", "20.0") == "burstlf_3\npulse 20\nGPi's turn"
    assert tick("burstlf_3", 19.0) == "burstlf_3\npulse 19\nSTN's turn"
    assert tick("burstlf_4", 3) == "burstlf_4\npulse 3\nGPi's turn"
    assert tick("bursthf_4", 20) == "bursthf_4\npulse 20\nSTN's turn"
    #a single or a pair has no pulse number: whatever its pulse column holds is passed over
    filled = measure_table().assign(pulse=0)
    fig = plots.crosstalk_measure_grid(filled, "rms")
    assert panel(fig, 1, 0, 4).get_xticklabels()[0].get_text() == "single_1\nSTN fires"
    waves = singles_table().assign(pulse=0)
    assert plots.crosstalk_grid(waves).axes[0].get_title() == "single_1 (n = 15)\nlead 1 (STN) fires"


def test_leads_are_named_only_when_every_patient_agrees():
    #one patient's leads sit the other way round: no lead is named for the whole figure, they go by number
    m = measure_table()
    swapped = m["study_id"] == "p3"
    m.loc[swapped, "target"] = m.loc[swapped, "target"].map({"stn": "gpi", "gpi": "stn"})
    fig = plots.crosstalk_measure_grid(m, "rms")
    assert panel(fig, 0, 0, 4).get_ylabel() == "recorded on lead 1\nrms"
    ticks = [tick.get_text() for tick in panel(fig, 1, 0, 4).get_xticklabels()]
    assert ticks == ["single_1\nlead 1 fires", "single_2\nlead 2 fires", "single_5\nboth fire"]
    #the same target written in another case, or left blank on some rows, is still one target
    m = measure_table()
    m.loc[m["study_id"] == "p3", "target"] = m.loc[m["study_id"] == "p3", "target"].str.upper()
    m.loc[m["study_id"] == "p2", "target"] = None
    assert panel(plots.crosstalk_measure_grid(m, "rms"), 0, 0, 4).get_ylabel() == "recorded on lead 1 (STN)\nrms"


def test_crosstalk_measure_grid_more_refusals_and_room_for_ticks(monkeypatch):
    m = measure_table()
    for wrong, said in [({"conditions": ["single_1", "single_1"]}, "twice"), ({"conditions": ["pp01_1"]}, "pp01_1")]:
        with pytest.raises(ValueError, match=said):
            plots.crosstalk_measure_grid(m, "rms", **wrong)
    for column in ("lead", "channel", "condition", "study_id"):
        blank = m.copy()
        blank.loc[blank.index[:3], column] = None
        with pytest.raises(ValueError, match=f"have no {column}"):
            plots.crosstalk_measure_grid(blank, "rms")
    assert plt.get_fignums() == []
    #a failure while the panels are being drawn doesn't leave the half-made figure open

    def broken(*args, **kwargs):
        raise RuntimeError("made up")

    with monkeypatch.context() as patch:
        patch.setattr(plots, "_draw_patient_table", broken)
        with pytest.raises(RuntimeError, match="made up"):
            plots.crosstalk_measure_grid(m, "rms")
    assert plt.get_fignums() == []
    #the panels are as wide as their ticks need: 0.85 inch a condition, and never under 2.3
    assert plots.crosstalk_measure_grid(m, "rms").get_figwidth() == pytest.approx(4 * 2.55 + 1.9)
    pairs = pd.concat([m[m["condition"] == "single_1"].assign(condition=f"pp17_{v}") for v in range(1, 6)])
    fig = plots.crosstalk_measure_grid(pairs, "rms")
    assert fig.get_figwidth() == pytest.approx(4 * 4.25 + 1.9)
    fig.canvas.draw()
    boxes = [tick.get_window_extent() for tick in panel(fig, 1, 0, 4).get_xticklabels()]
    assert [tick.get_text() for tick in panel(fig, 1, 0, 4).get_xticklabels()][2] == "pp17_3\n4.81 ms\nSTN, then GPi"
    assert all(boxes[k].x1 < boxes[k + 1].x0 for k in range(len(boxes) - 1)) #no tick label runs into the next


#the stacked crosstalk pages: one channel at a time, hidden around the pulses, pairs stacked by gap

STEP_MS = 1000 / FS #0.04096 ms: one sample


def hidden_patches(ax):
    #the pale bands of a panel as (from, to) in ms
    return [(patch.get_x(), patch.get_x() + patch.get_width()) for patch in ax.patches if patch.get_gid() == "hidden"]


def test_hide_pulses_hides_from_before_to_after_each_pulse_both_ends_in():
    t = np.array([-2, -1, -0.5, 0, 2.5, 2.6, 5, 6.5, 7, 9.5, 9.6])
    v = np.arange(11)
    #pulses at 0 and 7, hidden from 1 ms before to 2.5 ms after: -1 to 2.5 and 6 to 9.5
    hidden = plots.hide_pulses(t, v, (0.0, 7.0))
    np.testing.assert_array_equal(hidden, [0, np.nan, np.nan, np.nan, np.nan, 5, 6, np.nan, np.nan, np.nan, 10])
    assert list(v) == list(range(11)) #the values given are left as they were
    np.testing.assert_array_equal(plots.hide_pulses(t, v, (0.0,), hide_ms=(-0.5, 0.0)),
                                  [0, 1, np.nan, np.nan, 4, 5, 6, 7, 8, 9, 10])
    np.testing.assert_array_equal(plots.hide_pulses(t, v, ()), np.arange(11.0))
    assert plots.HIDE_MS == (-1.0, 2.5)


def test_typical_size_is_a_high_percentile_inside_the_window():
    lines = [(np.array([0, 1, 2, 3, 4.0]), np.array([1, -2, 3, np.nan, 100.0])),
             (np.array([1, 2.0]), np.array([-4, 5.0]))]
    #inside 0 to 3 ms the sizes are 1, 2, 3 (a hidden sample doesn't count) and 4, 5. The 100 is outside
    assert plots.typical_size(lines, (0, 3), percent=100) == 5
    assert plots.typical_size(lines, (0, 3), percent=50) == 3
    assert plots.typical_size(lines, (0, 3), percent=75) == 4
    assert plots.typical_size(lines, (0, 4), percent=100) == 100
    assert np.isnan(plots.typical_size([], (0, 3)))
    assert np.isnan(plots.typical_size([(np.array([1.0]), np.array([np.nan]))], (0, 3)))
    assert np.isnan(plots.typical_size(lines, (10, 20)))


def test_round_size():
    for size, rounded in [(0.1, 0.1), (0.26, 0.2), (0.5, 0.5), (0.0099, 0.005), (3, 2), (0.1 - 1e-17, 0.1),
                          (0.22 / 2.2, 0.1), (7e-4, 5e-4), (12.0, 10.0)]:
        assert plots._round_size(size) == pytest.approx(rounded, rel=1e-12)


def row_bands(ax):
    #the pale bands of single rows as (from ms, bottom, to ms, top)
    return [tuple(band.get_paths()[0].get_extents().extents) for band in ax.collections
            if band.get_gid() == "hidden row"]


def test_draw_stack_puts_each_row_a_step_under_the_one_above():
    t = np.array([0.0, 1, 2, 3])
    rows = [{"label": "single", "lines": [(t, np.array([0.1, -0.2, 0.9, np.nan]))]},
            {"label": 0.25, "lines": [(t, np.array([0.4, -0.8, 0.81, 0.0]))],
             "behind": [(np.array([1.0, 2]), np.array([0.2, 0.3]))], "marks": [0.25]}]
    ax = new_axes()
    drawn = plots.draw_stack(ax, rows, 0.4, xlim=(-2, 40), pulses_ms=(0.0, 10.0))
    assert [len(row["lines"]) for row in drawn] == [1, 1] and [len(row["behind"]) for row in drawn] == [0, 1]
    #row 0 sits on 0. It may run into the next row (0.5 would), and is cut only where it is more than two steps
    #(0.8) from its own zero: 0.9
    np.testing.assert_allclose(drawn[0]["lines"][0].get_ydata(), [0.1, -0.2, np.nan, np.nan])
    #row 1 sits on -0.4. Exactly two steps away (-0.8) is kept, 0.81 is cut
    np.testing.assert_allclose(drawn[1]["lines"][0].get_ydata(), [0.0, -1.2, np.nan, -0.4], atol=1e-15)
    np.testing.assert_allclose(drawn[1]["behind"][0].get_ydata(), [-0.2, -0.1])
    assert list(drawn[1]["behind"][0].get_xdata()) == [1, 2]
    assert [row["cut"] for row in drawn] == [1, 1] #one blue trace cut in each row
    #the mark is a short tick across row 1's zero line: 0.38 of a step either side. Its hidden span is a pale band
    #one row high, from 1 ms before it to 2.5 ms after
    mark = drawn[1]["marks"][0]
    assert list(mark.get_xdata()) == [0.25, 0.25]
    np.testing.assert_allclose(mark.get_ydata(), [-0.4 - 0.152, -0.4 + 0.152])
    assert row_bands(ax) == [pytest.approx((-0.75, -0.6, 2.75, -0.2))] and len(drawn[1]["bands"]) == 1
    #the data line is over the gray one, in the page's two colors
    assert drawn[1]["lines"][0].get_color() == plots.DATA_COLOR
    assert drawn[1]["behind"][0].get_color() == plots.BEHIND_COLOR
    assert drawn[1]["lines"][0].get_zorder() > drawn[1]["behind"][0].get_zorder()
    #the y axis names the rows and has no scale. Room for 1.5 steps under the last row, 1.3 over the first
    assert list(ax.get_yticks()) == [0, -0.4]
    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["single", "0.25"]
    assert ax.get_ylim() == pytest.approx((-0.4 - 0.6, 0.52)) and ax.get_xlim() == (-2, 40)
    assert [line.get_ydata()[0] for line in marks(ax, "zero")] == [0, -0.4]
    #a pale band down the panel for each pulse every row shares
    assert hidden_patches(ax) == pytest.approx([(-1.0, 2.5), (9.0, 12.5)])
    #a cut outside the time window isn't counted: nobody sees it. A gray trace's isn't either
    late = [{"label": "a", "lines": [(np.array([1.0, 50]), np.array([0.1, 9.0]))],
             "behind": [(np.array([1.0, 2]), np.array([9.0, 0.1]))]}]
    assert plots.draw_stack(new_axes(), late, 0.4, xlim=(-2, 40))[0]["cut"] == 0
    for wrong in (0, -1.0, np.nan, np.inf, None, "0.4", True):
        with pytest.raises(ValueError, match="step"):
            plots.draw_stack(new_axes(), rows, wrong, xlim=(-2, 40))
    with pytest.raises(ValueError, match="no rows"):
        plots.draw_stack(new_axes(), [], 0.4, xlim=(-2, 40))


def hidden_wave(table, condition, lead, pair=(6, 5), pulses=(0.0,)):
    #(times, values with the samples from 1 ms before each pulse to 2.5 ms after it hidden) of one made-up waveform
    rows = table[(table["condition"] == condition) & (table["channel"] == f"{lead}_c{pair[0]}-{lead}_c{pair[1]}")]
    t, v = rows["time_ms"].to_numpy(), rows["value_mV"].to_numpy().copy()
    for p in pulses:
        v[(t >= p - 1) & (t <= p + 2.5)] = np.nan
    return t, v


def test_crosstalk_singles_page_is_channel_by_who_fires():
    table = singles_table()
    fig = plots.crosstalk_singles_page(table)
    assert len(fig.axes) == 24 #8 channels (4 pairs on 2 leads) by 3 singles
    rows = [(lead, pair) for lead in ("lead1", "lead2") for pair in PAIRS]
    for r, (lead, pair) in enumerate(rows):
        for k, single in enumerate(("single_1", "single_2", "single_5")):
            ax = panel(fig, r, k)
            line, = traces(ax)
            t, v = hidden_wave(table, single, lead, pair)
            np.testing.assert_array_equal(line.get_xdata(), t)
            np.testing.assert_array_equal(line.get_ydata(), v) #the wave itself, a gap from -1 to 2.5 ms
            assert hidden_patches(ax) == pytest.approx([(-1.0, 2.5)]) and ax.get_xlim() == (-2, 30)
            #a row shares its limits: a quarter over its largest response, which is single_5's (twice single_1's)
            largest = 0.10 * SIZES[lead] * PAIR_SIZES[pair] * 2.0
            assert ax.get_ylim() == pytest.approx((-1.25 * largest, 1.25 * largest))
            said = [text.get_text() for text in ax.texts if text.get_gid() == "stimulated"]
            assert said == (["this lead is stimulated"] if lead in FIRING[int(single[-1])] else [])
    assert [panel(fig, 0, k).get_title() for k in range(3)] == ["STN fires", "GPi fires", "both fire"]
    assert panel(fig, 0, 0).get_ylabel() == "STN lead\n6-5 (mV)"
    assert panel(fig, 3, 0).get_ylabel() == "STN lead\n8-567 (mV)"
    assert panel(fig, 4, 0).get_ylabel() == "GPi lead\n6-5 (mV)"
    assert [panel(fig, 7, k).get_xlabel() for k in range(3)] == ["time after the pulse (ms)"] * 3
    assert panel(fig, 0, 0).get_xlabel() == ""
    assert fig.get_suptitle() == "s1 crosstalk: single pulses"
    small_print, = [text.get_text() for text in fig.texts if text.get_gid() == "small print"]
    assert small_print.startswith("s1. Average of 15 runs, not de-artifacted. Pale bands: each trace is hidden "
                                  "from 1 ms before a pulse to 2.5 ms after it.")
    assert fig.get_figwidth() == 13 and fig.get_figheight() == pytest.approx(8 * 1.8)


def test_crosstalk_singles_page_picks_names_and_gaps():
    table = singles_table()
    fig = plots.crosstalk_singles_page(table, ["c8-c567"], xlim=(-2, 20), title="mine")
    assert len(fig.axes) == 6 and fig.get_suptitle() == "mine" and fig.axes[0].get_xlim() == (-2, 20)
    assert panel(fig, 1, 0).get_ylabel() == "GPi lead\n8-567 (mV)"
    #a single one channel doesn't have: its panel says so, and the row's limits come from the other two
    gone = (table["condition"] == "single_5") & (table["channel"] == "lead1_c6-lead1_c5")
    fig = plots.crosstalk_singles_page(table[~gone], ["c6-c5"])
    assert not traces(panel(fig, 0, 2)) and "no waveform" in [text.get_text() for text in panel(fig, 0, 2).texts]
    assert panel(fig, 0, 0).get_ylim() == pytest.approx((-0.125, 0.125)) #single_1's 0.10 is now the largest
    #other conditions in the table are passed over, and with no targets the leads go by number
    more = pd.concat([table, wave("pp17_3", second_ms=4.81)], ignore_index=True).drop(columns="target")
    fig = plots.crosstalk_singles_page(more)
    assert len(fig.axes) == 24
    assert [panel(fig, 0, k).get_title() for k in range(3)] == ["lead 1 fires", "lead 2 fires", "both fire"]
    assert panel(fig, 4, 0).get_ylabel() == "lead 2\n6-5 (mV)"
    #a hidden span of another length
    fig = plots.crosstalk_singles_page(table, ["c6-c5"], hide_ms=(-0.5, 4.0))
    assert hidden_patches(fig.axes[0]) == pytest.approx([(-0.5, 4.0)])
    t = traces(fig.axes[0])[0].get_xdata()
    np.testing.assert_array_equal(np.isnan(traces(fig.axes[0])[0].get_ydata()), (t >= -0.5) & (t <= 4.0))
    #a channel that only a pair or a burst has is passed over with its condition: it is no row of the page. The
    #small print counts the runs of what is drawn, not of a burst pulse elsewhere in the table
    extra = pd.concat([table, wave("pp17_3", "lead1", (9, 1), second_ms=4.81),
                       wave("burstlf_1", pulse=3).assign(nave=1)], ignore_index=True)
    fig = plots.crosstalk_singles_page(extra)
    assert len(fig.axes) == 24
    assert next(text.get_text() for text in fig.texts if text.get_gid() == "small print").startswith(
        "s1. Average of 15 runs, not de-artifacted.")
    #a pair on one lead only is a row on that lead only
    fig = plots.crosstalk_singles_page(table[(table["lead"] == "lead1") | ~table["channel"].str.endswith("c6-lead2_c5")])
    assert len(fig.axes) == 21 and panel(fig, 4, 0).get_ylabel() == "GPi lead\n7-6 (mV)"


def test_crosstalk_singles_page_row_with_no_response_still_shares_its_limits():
    #nothing 3 to 20 ms after the pulse (flat there): the row takes the largest size it shows, here the 0.5 from 40
    #to 41 ms of a longer window, a quarter over it. Flat everywhere it shows: -1 to 1
    table = singles_table()
    flat = table.copy()
    flat.loc[(flat["time_ms"] >= 3) & (flat["time_ms"] <= 20), "value_mV"] = 0.0
    fig = plots.crosstalk_singles_page(flat, ["c6-c5"], xlim=(-2, 45))
    assert [ax.get_ylim() for ax in fig.axes] == [pytest.approx((-0.625, 0.625))] * 6
    fig = plots.crosstalk_singles_page(flat, ["c6-c5"])
    assert [ax.get_ylim() for ax in fig.axes] == [(-1.0, 1.0)] * 6


def test_crosstalk_singles_page_refuses():
    table = singles_table()
    for wrong, said in [(pd.concat([table, singles_table("s2")]), "one block"), (table.iloc[:0], "no rows"),
                        #another patient's rows are refused whatever they hold: here a pair, which the page passes over
                        (pd.concat([table, wave("pp17_3", second_ms=4.81, study="s2")]), "one block"),
                        (table.drop(columns="lead"), "lead"), (pd.concat([table, table]), "more than once"),
                        (table[table["condition"] == "nothing"], "no rows"),
                        (wave("pp17_3", second_ms=4.81), "single_1")]:
        with pytest.raises(ValueError, match=said):
            plots.crosstalk_singles_page(wrong)
    with pytest.raises(ValueError, match="c1-c2"):
        plots.crosstalk_singles_page(table, ["c1-c2"])
    assert plt.get_fignums() == []


#the made-up pairs: one channel on both leads, the three singles and the five variants of each gap. Every single and
#every variant has a size of its own, so a waveform drawn in another's place is seen
PAIR_SINGLE_SIZES = {"single_1": 1.0, "single_2": 0.5, "single_5": 0.75}
VARIANT_SIZES = {1: 1.0, 2: 0.9, 3: 0.8, 4: 0.7, 5: 0.6}
#the sample each made-up channel was lined up on, per first voice: voice B's clock is 5 samples later than A's on
#lead 1 and 4 earlier on lead 2
CLOCKS = {"single_1": {"lead1": 100, "lead2": 100}, "single_2": {"lead1": 105, "lead2": 96},
          "single_5": {"lead1": 100, "lead2": 100}}
FIRST_SINGLE = {1: "single_1", 2: "single_2", 3: "single_1", 4: "single_2", 5: "single_5"}
SECOND_SINGLE = {1: "single_1", 2: "single_2", 3: "single_2", 4: "single_1", 5: "single_5"}
#where the second pulse lands, in samples after the gap: (the second voice's clock - the pair's). 5 later on lead 1
#when B follows A, 5 earlier when A follows B. 4 the other way on lead 2. 0 when one voice fires twice
MOVED = {("lead1", 3): 5, ("lead1", 4): -5, ("lead2", 3): -4, ("lead2", 4): 4}


def pairs_table(gaps=(1, 17)):
    parts = [wave(single, lead, (6, 5), SIZES[lead] * size) for single, size in PAIR_SINGLE_SIZES.items()
             for lead in SIZES]
    for n in gaps:
        parts += [wave(f"pp{n}_{v}", lead, (6, 5), SIZES[lead] * VARIANT_SIZES[v],
                       second_ms=crosstalk.PAIR_GAPS_MS[n]) for v in range(1, 6) for lead in SIZES]
    return pd.concat(parts, ignore_index=True)


def clocks_table(table):
    #crosstalk_clocks' table for a made-up waveform table: a waveform's clock is its first voice's single's
    rows = table[["study_id", "block", "condition", "pulse", "channel", "lead"]].drop_duplicates()
    first = rows["condition"].map(lambda c: FIRST_SINGLE[int(c.split("_")[1])])
    samples = [float(CLOCKS[single][lead]) for single, lead in zip(first, rows["lead"])]
    return rows.assign(clock_sample=samples, fs=FS).reset_index(drop=True)


def expected_step(table, lead, gaps=(1, 17), xlim=(-2, 40), spread=2.2):
    #the step of a lead, by a second route: spread times the 98th percentile of |value| over what its five panels
    #show in blue inside the window: the first voice's single on top of each (so single_1 and single_2 count twice
    #and single_5 once) and every pair, hidden around their pulses
    shown = []
    for variant in range(1, 6):
        t, v = hidden_wave(table, FIRST_SINGLE[variant], lead)
        shown.append(v[(t >= xlim[0]) & (t <= xlim[1])])
        for n in gaps:
            lands = crosstalk.PAIR_GAPS_MS[n] + MOVED.get((lead, variant), 0) * STEP_MS
            t, v = hidden_wave(table, f"pp{n}_{variant}", lead, pulses=(0.0, lands))
            shown.append(v[(t >= xlim[0]) & (t <= xlim[1])])
    values = np.abs(np.concatenate(shown))
    return spread * float(np.percentile(values[np.isfinite(values)], 98))


def test_crosstalk_pairs_page_stacks_the_gaps_under_the_single():
    table = pairs_table()
    fig = plots.crosstalk_pairs_page(table, "c6-c5", clocks_table(table))
    assert len(fig.axes) == 10 #2 recording leads by 5 variants
    for r, lead in enumerate(("lead1", "lead2")):
        step = expected_step(table, lead)
        assert 0.05 * SIZES[lead] < step < 0.25 * SIZES[lead] #a couple of typical sizes, never the artifact's
        for k, variant in enumerate((1, 2, 3, 4, 5)):
            ax = panel(fig, r, k, 5)
            #three rows in every panel, named in the first column only (matplotlib lists the labels that show)
            names = [tick.get_text() for tick in ax.get_yticklabels()]
            assert names == (["single", "0.25", "4.81"] if k == 0 else [])
            np.testing.assert_allclose(ax.get_yticks(), [0, -step, -2 * step])
            assert ax.get_ylim() == pytest.approx((-2 * step - 1.5 * step, 1.3 * step))
            assert ax.get_xlim() == (-2, 40) and hidden_patches(ax) == pytest.approx([(-1.0, 2.5)])
            blue, gray, ticks = traces(ax), marks(ax, "behind"), marks(ax, "pulse")
            assert len(blue) == 3 and len(gray) == 2 and len(ticks) == 2 and len(row_bands(ax)) == 2
            #the top row: the single of the voice that fires first, hidden around its pulse
            t, v = hidden_wave(table, FIRST_SINGLE[variant], lead)
            v[np.abs(v) > 2 * step] = np.nan #cut past two rows: the 0.5 at 40 ms, which the window doesn't show
            np.testing.assert_array_equal(blue[0].get_xdata(), t)
            np.testing.assert_allclose(blue[0].get_ydata(), v, atol=1e-15)
            for row, n in enumerate((1, 17), start=1):
                lands = crosstalk.PAIR_GAPS_MS[n] + MOVED.get((lead, variant), 0) * STEP_MS
                assert list(ticks[row - 1].get_xdata()) == pytest.approx([lands, lands])
                #the second pulse's hidden span is a pale band over its own row: half a step either side of its zero
                assert row_bands(ax)[row - 1] == pytest.approx(
                    (lands - 1.0, -row * step - 0.5 * step, lands + 2.5, -row * step + 0.5 * step))
                #blue: the pair of this variant and gap, hidden around both its pulses, on its row's zero line
                t, v = hidden_wave(table, f"pp{n}_{variant}", lead, pulses=(0.0, lands))
                v[np.abs(v) > 2 * step] = np.nan
                np.testing.assert_array_equal(blue[row].get_xdata(), t)
                np.testing.assert_allclose(blue[row].get_ydata(), v - row * step, atol=1e-15)
                #gray: the second voice's single from 2.5 ms after its own pulse, moved to the second pulse
                rows = table[(table["condition"] == SECOND_SINGLE[variant]) & (table["lead"] == lead)]
                ts, vs = rows["time_ms"].to_numpy(), rows["value_mV"].to_numpy().copy()
                vs[np.abs(vs) > 2 * step] = np.nan
                np.testing.assert_allclose(gray[row - 1].get_xdata(), ts[ts > 2.5] + lands, atol=1e-12)
                np.testing.assert_allclose(gray[row - 1].get_ydata(), vs[ts > 2.5] - row * step, atol=1e-15)
        #the last panel of a lead's row carries the scale bar: a round size, about the typical size
        bar, = [text.get_text() for text in panel(fig, r, 4, 5).texts if text.get_gid() == "scale"]
        assert bar == ("0.05 mV" if lead == "lead1" else "0.005 mV")
        line, = marks(panel(fig, r, 4, 5), "scale")
        np.testing.assert_allclose(line.get_ydata(), [0.7 * step, 0.7 * step + 0.05 * SIZES[lead]])
    assert [panel(fig, 0, k, 5).get_title() for k in range(5)] == [
        "STN, then STN", "GPi, then GPi", "STN, then GPi", "GPi, then STN", "both, then both"]
    assert panel(fig, 0, 0, 5).get_ylabel() == "recorded on the STN lead\ngap between the two pulses (ms)"
    assert panel(fig, 1, 0, 5).get_ylabel() == "recorded on the GPi lead\ngap between the two pulses (ms)"
    assert [panel(fig, 1, k, 5).get_xlabel() for k in range(5)] == ["time after the first pulse (ms)"] * 5
    assert fig.get_suptitle() == "s1 crosstalk: pairs, channel 6-5"
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "the pair", "the second pulse's single, alone, moved to the second pulse"]
    small_print, = [text.get_text() for text in fig.texts if text.get_gid() == "small print"]
    assert small_print.split("\n") == [
        ("s1. Average of 15 runs, not de-artifacted. Pale bands: each trace is hidden from 1 ms before a pulse to "
         "2.5 ms after it. Each average has its own baseline, so compare shape and timing, not height."),
        "After the second pulse, blue still carries the tail of the first pulse's response."] #nothing shown was cut


def test_crosstalk_pairs_page_step_counts_the_singles_on_top():
    #worked by hand. Every single is 0.3 from 5 to 25 ms and every pair 0.1, nothing else outside the hidden spans.
    #A lead's five panels show 5 singles and 10 pairs in blue, about 940 samples each, and the singles' 0.3 is some
    #2,400 of those 14,000: far more than the top 2%. So the typical size is 0.3 and the step 2.2 x 0.3. From the
    #pairs alone it would be 0.1
    table = pairs_table()
    inside = (table["time_ms"] >= 5) & (table["time_ms"] <= 25)
    hidden = (table["time_ms"] > 3) & ~inside #keep the artifacts, drop the response and the late bump
    table.loc[hidden, "value_mV"] = 0.0
    table.loc[inside, "value_mV"] = np.where(table.loc[inside, "condition"].str.startswith("single"), 0.3, 0.1)
    for n in (1, 17): #the second pulse of a pair is still there, and is hidden on the page
        at = crosstalk.PAIR_GAPS_MS[n]
        table.loc[table["condition"].str.startswith(f"pp{n}_") & ((table["time_ms"] - at).abs() < 0.3), "value_mV"] = 100.0
    fig = plots.crosstalk_pairs_page(table, "c6-c5", clocks_table(table))
    for ax in fig.axes:
        np.testing.assert_allclose(ax.get_yticks(), [0, -0.66, -1.32])
    #the spread is the caller's: one typical size between rows. The 0.2 mV scale bar would then end over the room
    #a stack leaves (0.7 + 0.2 / 0.3 steps against 1.3), so that panel's top limit is raised to hold it
    fig = plots.crosstalk_pairs_page(table, "c6-c5", clocks_table(table), spread=1)
    for r in range(2):
        np.testing.assert_allclose(panel(fig, r, 0, 5).get_yticks(), [0, -0.3, -0.6])
        assert panel(fig, r, 0, 5).get_ylim() == pytest.approx((-0.6 - 0.45, 0.39))
        last = panel(fig, r, 4, 5)
        line, = marks(last, "scale")
        np.testing.assert_allclose(line.get_ydata(), [0.21, 0.41])
        assert last.get_ylim() == pytest.approx((-0.6 - 0.45, 0.24 + 0.2))
    for wrong in (0, -2.2, np.nan, None, "2"):
        with pytest.raises(ValueError, match="spread"):
            plots.crosstalk_pairs_page(table, "c6-c5", clocks_table(table), spread=wrong)


def test_crosstalk_pairs_page_says_when_a_trace_is_cut():
    table = pairs_table()
    clocks = clocks_table(table)
    #a swing far past two rows, 20 to 20.2 ms into one pair on lead 1: the trace is cut there and the page says so
    spike = (table["time_ms"] >= 20) & (table["time_ms"] <= 20.2) & (table["lead"] == "lead1")
    one = table.copy()
    one.loc[spike & (one["condition"] == "pp17_3"), "value_mV"] = 5.0
    fig = plots.crosstalk_pairs_page(one, "c6-c5", clocks)
    small_print, = [text.get_text() for text in fig.texts if text.get_gid() == "small print"]
    assert small_print.split("\n")[1] == ("After the second pulse, blue still carries the tail of the first pulse's "
                                          "response. 1 blue trace is cut where it reaches more than 2 rows from its "
                                          "own zero line.")
    t, v = traces(panel(fig, 0, 2, 5))[2].get_xdata(), traces(panel(fig, 0, 2, 5))[2].get_ydata()
    assert np.isnan(v[(t >= 20) & (t <= 20.2)]).all() and np.isfinite(v[(t > 20.2) & (t < 21)]).all()
    two = one.copy()
    two.loc[spike & (two["condition"] == "pp1_5"), "value_mV"] = -5.0
    fig = plots.crosstalk_pairs_page(two, "c6-c5", clocks)
    small_print, = [text.get_text() for text in fig.texts if text.get_gid() == "small print"]
    assert small_print.endswith("2 blue traces are cut where they reach more than 2 rows from their own zero line.")


def test_crosstalk_pairs_page_what_is_missing_and_what_is_refused():
    table = pairs_table()
    clocks = clocks_table(table)
    before = plt.get_fignums()
    #a pair the block doesn't have keeps its row, empty. A second voice with no single has no gray
    gone = ((table["condition"] == "pp17_3") & (table["lead"] == "lead2")) | (table["condition"] == "single_5")
    fig = plots.crosstalk_pairs_page(table[~gone], "c6-c5", clocks, title="mine")
    ax = panel(fig, 1, 2, 5)
    assert [tick.get_text() for tick in panel(fig, 1, 0, 5).get_yticklabels()] == ["single", "0.25", "4.81"]
    assert len(ax.get_yticks()) == 3 #the row of the pair that is missing is still there
    assert len(traces(ax)) == 2 and len(marks(ax, "pulse")) == 1 and len(marks(ax, "behind")) == 1
    both = panel(fig, 0, 4, 5) #both leads fire: no single_5, so no top trace and nothing behind
    assert len(traces(both)) == 2 and not marks(both, "behind") and len(marks(both, "pulse")) == 2
    assert fig.get_suptitle() == "mine"
    #when one voice fires twice nothing has to be moved, so a table of those needs no clock at all
    same_voice = table[table["condition"].str.endswith(("_1", "_2", "_5"))]
    fig = plots.crosstalk_pairs_page(same_voice, "c6-c5", clocks.iloc[:0])
    assert list(marks(panel(fig, 0, 0, 5), "pulse")[1].get_xdata()) == [4.81, 4.81]
    #no STN-then-GPi pair in that table: its panel keeps the single on top and its rows are empty
    assert len(traces(panel(fig, 0, 2, 5))) == 1 and not marks(panel(fig, 0, 2, 5), "pulse")
    #other channels and bursts in the table are passed over: a channel only lead 1 has, and a burst pulse averaged
    #once, change nothing on the page, its small print included
    more = pd.concat([table, wave("pp17_3", "lead1", (9, 1), second_ms=4.81), wave("single_1", "lead1", (9, 1)),
                      wave("single_2", "lead1", (9, 1)), wave("burstlf_1", pulse=3).assign(nave=1)],
                     ignore_index=True)
    fig = plots.crosstalk_pairs_page(more, "c6-c5", clocks)
    assert len(fig.axes) == 10
    assert next(text.get_text() for text in fig.texts if text.get_gid() == "small print").startswith(
        "s1. Average of 15 runs, not de-artifacted.")
    #a channel on one lead only is a page of that lead only
    fig = plots.crosstalk_pairs_page(more, "c9-c1", clocks_table(more))
    assert len(fig.axes) == 5 and fig.get_figheight() == 5
    made = plt.get_fignums()
    assert len(made) == len(before) + 4
    #a clock that is needed and isn't there, or has no sampling rate: the gray single can't be put on its pulse
    unknown = clocks.copy()
    unknown.loc[(unknown["condition"] == "single_2") & (unknown["lead"] == "lead1"), "clock_sample"] = np.nan
    no_rate = clocks.copy()
    no_rate.loc[no_rate["condition"] == "single_2", "fs"] = np.nan
    #two channels of one lead that go by one pair name (a made-up name): their rows are two traces
    twin = wave("pp17_1").assign(channel="lead1_c6-lead2_c5")
    twin["time_ms"] += 0.01
    for wrong, said in [((table, "c6-c5", unknown), "clock_sample for single_2 on lead1"),
                        ((table, "c6-c5", no_rate), r"sampling rate \(fs\) for single_2"),
                        ((table, "c6-c5", clocks.assign(fs=np.where(clocks["condition"] == "single_2", 2 * FS, FS))),
                         "two sampling rates"),
                        ((table, "c6-c5", clocks[clocks["condition"] != "pp17_4"]), "pp17_4"),
                        ((table, "c6-c5", clocks.drop(columns="fs")), "fs"),
                        ((table, "c6-c5", clocks.assign(study_id="s9")), "clock_sample for single_2"),
                        ((table, "c6-c5", clocks.iloc[:0]), "clock_sample for single_2"),
                        ((table, "c6-c5", pd.concat([clocks, clocks])), "more than once"),
                        ((table, "c7-c6", clocks), "c7-c6"),
                        ((table[table["condition"].str.startswith("single")], "c6-c5", clocks), "no pair condition"),
                        ((table[table["condition"].str.startswith("burst")], "c6-c5", clocks), "no rows"),
                        ((pd.concat([table, table]), "c6-c5", clocks), "more than once"),
                        ((pd.concat([table, twin]), "c6-c5", clocks), "more than one channel named c6-c5"),
                        ((pd.concat([table, table.assign(study_id="s2")]), "c6-c5", clocks), "one block"),
                        #another patient's rows are refused whatever they hold: here a channel the page passes over
                        ((pd.concat([table, wave("single_1", "lead1", (7, 6), study="s2")]), "c6-c5", clocks),
                         "one block")]:
        with pytest.raises(ValueError, match=said):
            plots.crosstalk_pairs_page(*wrong)
    assert plt.get_fignums() == made #none left open by a refusal


def test_crosstalk_pages_close_their_figure_when_drawing_fails(monkeypatch):
    #something goes wrong after the figure is made: it is closed, and the caller's style is as it was
    table = pairs_table()
    before, size = plt.get_fignums(), matplotlib.rcParams["font.size"]

    def broken(*args, **kwargs):
        raise RuntimeError("the drawing broke")

    monkeypatch.setattr(plots, "draw_stack", broken)
    with pytest.raises(RuntimeError, match="the drawing broke"):
        plots.crosstalk_pairs_page(table, "c6-c5", clocks_table(table))
    monkeypatch.setattr(plots, "_finish_page", broken)
    with pytest.raises(RuntimeError, match="the drawing broke"):
        plots.crosstalk_singles_page(table)
    assert plt.get_fignums() == before and matplotlib.rcParams["font.size"] == size


def test_crosstalk_pages_keep_their_own_look_under_the_callers_style():
    #a caller with a dark style still gets the page's white paper, and keeps their own settings afterwards
    table = pairs_table()
    with matplotlib.rc_context({"figure.facecolor": "black", "axes.facecolor": "black", "figure.dpi": 50}):
        for fig in (plots.crosstalk_singles_page(table), plots.crosstalk_pairs_page(table, "c6-c5", clocks_table(table))):
            assert matplotlib.colors.to_hex(fig.get_facecolor()) == "#ffffff" and fig.dpi == 80
            assert matplotlib.colors.to_hex(fig.axes[0].get_facecolor()) == "#ffffff"
        assert matplotlib.rcParams["figure.facecolor"] == "black" and matplotlib.rcParams["figure.dpi"] == 50


#the burst pages: a low-frequency burst stacked cycle by cycle, a high-frequency burst joined pulse to pulse

BURST_LAST = {1: 10, 2: 10, 3: 20, 4: 20, 5: 10} #a burst's last pulse: 10 per voice, 20 where the leads take turns
BURST_TITLES = ["STN fires", "GPi fires", "taking turns, STN first", "taking turns, GPi first", "both fire together"]
LATE = {"lead1": 1.0, "lead2": 0.5} #how large a made-up burst pulse is 40 ms after it, by lead


def burst_waves(rate):
    """
    The made-up singles and the five variants of a burst, one channel on both leads. Every pulse has a size of its
    own (its variant's, 1% more per pulse number), so a pulse drawn in another's place is seen. From 40 to 41 ms a
    burst pulse holds 0.5 * (1 + variant / 10) * LATE[lead], so every panel's last pulse has its own largest value:
    limits read from one panel, from a lead's five, or from the largest sample all differ. As in the block files,
    a high-frequency burst that takes turns holds its last pulse only
    """
    parts = [wave(single, lead, (6, 5), SIZES[lead] * size) for single, size in PAIR_SINGLE_SIZES.items()
             for lead in SIZES]
    for v in range(1, 6):
        numbers = [20] if rate == "hf" and v in (3, 4) else range(1, BURST_LAST[v] + 1)
        for k in numbers:
            for lead, size in SIZES.items():
                w = wave(f"burst{rate}_{v}", lead, (6, 5), size * VARIANT_SIZES[v] * (1 + k / 100), pulse=k)
                w.loc[(w["time_ms"] >= 40) & (w["time_ms"] <= 41), "value_mV"] = 0.5 * (1 + v / 10) * LATE[lead]
                parts.append(w)
    return pd.concat(parts, ignore_index=True)


def burst_clocks(table):
    #crosstalk_clocks' table for made-up bursts: a pulse is lined up on the single of the voice that fired it, which
    #for an even pulse of a burst that takes turns is the second voice's
    rows = table[["study_id", "block", "condition", "pulse", "channel", "lead"]].drop_duplicates()
    samples = []
    for condition, pulse, lead in zip(rows["condition"], rows["pulse"], rows["lead"]):
        variant = int(condition.split("_")[1])
        second = condition.startswith("burst") and variant in (3, 4) and pulse % 2 == 0
        samples.append(float(CLOCKS[(SECOND_SINGLE if second else FIRST_SINGLE)[variant]][lead]))
    return rows.assign(clock_sample=samples, fs=FS).reset_index(drop=True)


def pulse_wave(table, condition, pulse, lead, hide=(-1.0, 2.5)):
    #(times, values hidden from 1 ms before the pulse to 2.5 ms after it) of one made-up waveform
    rows = table[(table["condition"] == condition) & (table["lead"] == lead)]
    rows = rows[rows["pulse"].isna()] if pulse is None else rows[rows["pulse"] == pulse]
    t, v = rows["time_ms"].to_numpy(), rows["value_mV"].to_numpy().copy()
    v[(t >= hide[0]) & (t <= hide[1])] = np.nan
    return t, v


def turn_delay(lead, variant):
    #where the second voice's pulse sits in a cycle: 11.54 ms after the first's, moved onto the first voice's clock
    return 11.54 + MOVED[lead, variant] * STEP_MS


def small_print_of(fig):
    text, = [text.get_text() for text in fig.texts if text.get_gid() == "small print"]
    return text.split("\n")


def says(ax):
    #what a panel says in words in its middle ("no waveform")
    return [text.get_text() for text in ax.texts if text.get_gid() is None]


def test_crosstalk_burst_lf_page_stacks_the_cycles():
    table = burst_waves("lf")
    fig = plots.crosstalk_burst_lf_page(table, "c6-c5", burst_clocks(table))
    assert len(fig.axes) == 20 and (fig.get_figwidth(), fig.get_figheight()) == (17, 13)
    for r, lead in enumerate(("lead1", "lead2")):
        #what each stacked panel shows in blue, worked out here: (times in the cycle, values) per row
        blue, gray = {}, {}
        for variant in range(1, 6):
            name, first, second = f"burstlf_{variant}", FIRST_SINGLE[variant], SECOND_SINGLE[variant]
            blue[variant], gray[variant] = [], []
            for k in range(1, 11):
                if variant in (3, 4):
                    #a cycle is a pulse of each voice. The first is drawn until the other's waveform starts, 2 ms
                    #before the other's pulse. The other is drawn until the next cycle's waveform starts, 2 ms
                    #before the first voice fires again at 23.07: on its own clock that is 23.07 - other - 2
                    other = turn_delay(lead, variant)
                    parts = [(2 * k - 1, 0.0, first, other - 2), (2 * k, other, second, 23.07 - other - 2)]
                else: #a cycle is one pulse, until the next one's waveform starts 2 ms before 23.07
                    parts = [(k, 0.0, first, 23.07 - 2)]
                for pulse, at, single, end in parts:
                    t, v = pulse_wave(table, name, pulse, lead)
                    blue[variant].append((k - 1, t[t <= end] + at, v[t <= end]))
                    ts, vs = pulse_wave(table, single, None, lead)
                    shown = (ts > 2.5) & (ts <= end)
                    gray[variant].append((k - 1, ts[shown] + at, vs[shown]))
        sizes = np.abs(np.concatenate([v for lines in blue.values() for _, _, v in lines]))
        step = 2.2 * float(np.percentile(sizes[np.isfinite(sizes)], 98))
        assert 0.05 * SIZES[lead] < step < 0.25 * SIZES[lead]
        for k, variant in enumerate(range(1, 6)):
            stack, strip = fig.axes[10 * r + 2 * k], fig.axes[10 * r + 2 * k + 1]
            np.testing.assert_allclose(stack.get_yticks(), [-row * step for row in range(10)])
            names = [tick.get_text() for tick in stack.get_yticklabels()]
            assert names == ([str(n) for n in range(1, 11)] if k == 0 else [])
            assert stack.get_ylim() == pytest.approx((-9 * step - 1.5 * step, 1.3 * step))
            assert stack.get_xlim() == pytest.approx((-2, 21.57))
            turns = variant in (3, 4)
            pulses = [(-1.0, 2.5)] + ([(turn_delay(lead, variant) - 1, turn_delay(lead, variant) + 2.5)] if turns else [])
            assert hidden_patches(stack) == pytest.approx(pulses) #a band for each pulse of the cycle
            drawn_blue, drawn_gray = traces(stack), marks(stack, "behind")
            assert len(drawn_blue) == len(drawn_gray) == (20 if turns else 10)
            for line, (row, t, v) in zip(drawn_blue, blue[variant]):
                np.testing.assert_allclose(line.get_xdata(), t, atol=1e-12)
                np.testing.assert_allclose(line.get_ydata(), v - row * step, atol=1e-15)
            for line, (row, t, v) in zip(drawn_gray, gray[variant]):
                np.testing.assert_allclose(line.get_xdata(), t, atol=1e-12)
                np.testing.assert_allclose(line.get_ydata(), v - row * step, atol=1e-15)
            #a row shows each moment of its cycle once: whatever the clocks, the last pulse of a row stops within a
            #sample of where the next row's waveform starts, 21.07 ms into the cycle (a row starts at -2)
            for line in (drawn_blue[1::2] if turns else drawn_blue):
                assert 21.07 - STEP_MS < line.get_xdata()[-1] <= 21.07 + 1e-9
            assert says(stack) == [] and stack.get_xlabel() == "time in the cycle (ms)"
            #the strip: the last pulse's whole waveform and the single of its voice, in mV. The largest thing a
            #lead's five strips show in blue is the both-together burst's 0.5 * 1.5 = 0.75 at 40 ms (half that on
            #lead 2). Every strip of the lead has limits 15% over it: 0.8625
            last, = traces(strip)
            t, v = pulse_wave(table, f"burstlf_{variant}", BURST_LAST[variant], lead)
            np.testing.assert_array_equal(last.get_xdata(), t)
            np.testing.assert_array_equal(last.get_ydata(), v)
            behind, = marks(strip, "behind")
            ts, vs = pulse_wave(table, SECOND_SINGLE[variant], None, lead)
            np.testing.assert_array_equal(behind.get_xdata(), ts[ts > 2.5])
            np.testing.assert_array_equal(behind.get_ydata(), vs[ts > 2.5])
            assert strip.get_xlim() == (-2, 60)
            assert strip.get_ylim() == pytest.approx((-0.8625 * LATE[lead], 0.8625 * LATE[lead]))
            assert hidden_patches(strip) == pytest.approx([(-1.0, 2.5)])
            assert strip.get_xlabel() == "time after the last pulse (ms)"
            assert strip.get_ylabel() == ("after the\nburst (mV)" if k == 0 else "")
            #gray sets no limit: on lead 2 the single's 0.5 at 40 ms is over the strip's 0.43
            assert (np.nanmax(behind.get_ydata()) > strip.get_ylim()[1]) == (lead == "lead2")
        bar, = [text.get_text() for text in fig.axes[10 * r + 8].texts if text.get_gid() == "scale"]
        assert bar == ("0.05 mV" if lead == "lead1" else "0.005 mV")
    assert [fig.axes[2 * k].get_title() for k in range(5)] == BURST_TITLES
    assert fig.axes[0].get_ylabel() == "recorded on the STN lead\ncycle of the burst"
    assert fig.axes[10].get_ylabel() == "recorded on the GPi lead\ncycle of the burst"
    assert fig.get_suptitle() == "s1 crosstalk: low-frequency bursts (43 Hz), channel 6-5"
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "the burst, pulse by pulse", "the single pulse of the same voice, alone"]
    assert small_print_of(fig)[0].startswith("s1. Average of 15 runs, not de-artifacted.")
    assert small_print_of(fig)[1] == "Each row is one cycle of the burst. The single's waveform ends at 48 ms."


def test_crosstalk_burst_lf_page_the_second_voice_stops_where_the_next_cycle_starts():
    #worked by hand for one panel. Lead 1 fires first (burstlf_3). On lead 1 the second voice's waveforms sit 5
    #samples later than the first voice's (MOVED), so its pulse is at 11.54 + 5 * 0.04096 = 11.7448 ms in the cycle
    table = burst_waves("lf")
    fig = plots.crosstalk_burst_lf_page(table, "c6-c5", burst_clocks(table))
    first, second = traces(fig.axes[4])[:2]
    assert turn_delay("lead1", 3) == pytest.approx(11.7448)
    #the first voice's pulse is drawn to 2 ms before that, 9.7448 ms: its last sample is number 237 (9.7075 ms)
    assert first.get_xdata()[-1] == pytest.approx(237 * STEP_MS)
    #the second voice's pulse has 23.07 - 11.7448 - 2 = 9.3252 ms on its own clock before the next cycle's waveform
    #starts: its last sample is number 227 (9.2979 ms), drawn at 11.7448 + 9.2979 = 21.0427 ms. Cut at the
    #programmed 11.54 - 2 = 9.54 ms it would run 5 samples on, to 21.25 ms, over the start of the next row
    assert second.get_xdata()[-1] == pytest.approx(11.7448 + 227 * STEP_MS)
    assert second.get_xdata()[0] == pytest.approx(11.7448 - 49 * STEP_MS) #a waveform starts 49 samples before
    #where the second voice comes first on this lead's clocks (burstlf_4: 5 samples the other way) it has more
    #room: 23.07 - (11.54 - 0.2048) - 2 = 9.7348 ms, sample 237
    second = traces(fig.axes[6])[1]
    assert second.get_xdata()[-1] == pytest.approx(11.54 - 5 * STEP_MS + 237 * STEP_MS)


def test_crosstalk_burst_lf_page_what_is_missing():
    table = burst_waves("lf")
    clocks = burst_clocks(table)
    #a pulse the block doesn't have leaves its place empty: cycle 2 of taking turns keeps its first voice's pulse
    gone = (table["condition"] == "burstlf_3") & (table["pulse"] == 4) & (table["lead"] == "lead1")
    fig = plots.crosstalk_burst_lf_page(table[~gone], "c6-c5", clocks, title="mine")
    stack = fig.axes[4]
    assert len(traces(stack)) == len(marks(stack, "behind")) == 19 and len(traces(fig.axes[14])) == 20
    assert fig.get_suptitle() == "mine"
    step = -stack.get_yticks()[1]
    other = turn_delay("lead1", 3)
    #rows 1 and 3 have both pulses. Row 2 has pulse 3 only, at the start of its cycle, and nothing after it
    for line, (pulse, at, row) in zip(traces(stack)[:5], [(1, 0, 0), (2, other, 0), (3, 0, 1), (5, 0, 2),
                                                           (6, other, 2)]):
        t, v = pulse_wave(table, "burstlf_3", pulse, "lead1")
        keep = t <= (other - 2 if pulse % 2 else 23.07 - other - 2)
        np.testing.assert_allclose(line.get_xdata(), t[keep] + at, atol=1e-12)
        np.testing.assert_allclose(line.get_ydata(), v[keep] - row * step, atol=1e-15)
    #with no last pulse a strip says so, and shows no single alone. The lead's other strips still share their
    #limits, now 15% over the next largest: taking turns with the GPi first, 0.5 * 1.4 = 0.70
    gone = (table["condition"] == "burstlf_5") & (table["pulse"] == 10)
    fig = plots.crosstalk_burst_lf_page(table[~gone], "c6-c5", clocks)
    assert not traces(fig.axes[9]) and not marks(fig.axes[9], "behind") and says(fig.axes[9]) == ["no waveform"]
    assert len(traces(fig.axes[8])) == 9 and says(fig.axes[8]) == [] and says(fig.axes[7]) == []
    assert fig.axes[9].get_ylim() == fig.axes[1].get_ylim() == pytest.approx((-0.805, 0.805))
    #a burst the table doesn't hold at all: its panel and its strip say so, with nothing gray in them
    fig = plots.crosstalk_burst_lf_page(table[table["condition"] != "burstlf_2"], "c6-c5", clocks)
    for ax in (fig.axes[2], fig.axes[3], fig.axes[12], fig.axes[13]):
        assert not traces(ax) and not marks(ax, "behind") and says(ax) == ["no waveform"]
    #a burst of one voice has nothing to put together, so a table of those needs no clock at all
    same_voice = table[table["condition"].str.endswith(("_1", "_2", "_5"))]
    for none in (clocks.iloc[:0], None):
        fig = plots.crosstalk_burst_lf_page(same_voice, "c6-c5", none)
        assert len(traces(fig.axes[0])) == 10 and not traces(fig.axes[4]) and says(fig.axes[4]) == ["no waveform"]
    #only the second voice's pulses of a burst that takes turns: they sit where they do on the whole page, because
    #the first voice's single has the clock its pulses would have
    evens = table[(table["condition"] != "burstlf_3") | (table["pulse"] % 2 == 0)]
    fig = plots.crosstalk_burst_lf_page(evens, "c6-c5", clocks)
    lines = traces(fig.axes[4])
    assert len(lines) == 10 and lines[0].get_xdata()[0] == pytest.approx(other - 49 * STEP_MS)
    assert hidden_patches(fig.axes[4]) == pytest.approx([(-1.0, 2.5), (other - 1, other + 2.5)])
    #one lead in the table is a page of that lead, and other conditions and channels are passed over
    more = pd.concat([table[table["lead"] == "lead2"], wave("pp17_3", second_ms=4.81),
                      wave("burstlf_1", "lead1", (7, 6), pulse=3)], ignore_index=True)
    fig = plots.crosstalk_burst_lf_page(more, "c6-c5", clocks)
    assert len(fig.axes) == 10 and fig.get_figheight() == 6.5
    assert fig.axes[0].get_ylabel() == "recorded on the GPi lead\ncycle of the burst"


def test_crosstalk_burst_lf_page_cuts_and_settings():
    table = burst_waves("lf")
    clocks = burst_clocks(table)
    #a swing far past two rows is cut, and the page says so. A single that ends sooner than the others is named
    spiked = table.copy()
    spike = ((spiked["condition"] == "burstlf_2") & (spiked["pulse"] == 7) & (spiked["lead"] == "lead1")
             & (spiked["time_ms"] >= 15) & (spiked["time_ms"] <= 15.2))
    spiked.loc[spike, "value_mV"] = 5.0
    spiked = spiked[(spiked["condition"] != "single_2") | (spiked["time_ms"] <= 40.01)]
    fig = plots.crosstalk_burst_lf_page(spiked, "c6-c5", clocks)
    assert small_print_of(fig)[1] == ("Each row is one cycle of the burst. The singles' waveforms end at 40 to 48 "
                                      "ms. 1 blue trace is cut where it reaches more than 2 rows from its own "
                                      "zero line.")
    line = traces(fig.axes[2])[6] #cycle 7 of the GPi firing alone, recorded on lead 1
    t, v = line.get_xdata(), line.get_ydata()
    inside = (t >= 15) & (t <= 15.2)
    assert inside.sum() == 5 and np.isnan(v[inside]).all() #the 5 samples of the swing are gone, and only they
    assert np.isfinite(v[(t > 2.5) & ~inside]).all()
    #tail_ms is how far the strips follow the last pulse. Nothing after 30 ms is shown, so the 0.75 at 40 ms no
    #longer sets a lead's limits: the largest response does, 0.10 * 1.0 * 1.1 (pulse 10 of the STN alone), and
    #nothing is said about where a single ends, because every single runs past the strip
    fig = plots.crosstalk_burst_lf_page(table, "c6-c5", clocks, tail_ms=30.0)
    strip = fig.axes[1]
    assert strip.get_xlim() == (-2, 30) and strip.get_ylim() == pytest.approx((-1.15 * 0.11, 1.15 * 0.11))
    assert traces(strip)[0].get_xdata()[-1] <= 30 and marks(strip, "behind")[0].get_xdata()[-1] <= 30
    assert small_print_of(fig)[1] == "Each row is one cycle of the burst."
    #spread is the step in typical sizes: half the spread, half the step, and the same scale bar
    whole = plots.crosstalk_burst_lf_page(table, "c6-c5", clocks)
    half = plots.crosstalk_burst_lf_page(table, "c6-c5", clocks, spread=1.1)
    assert -half.axes[0].get_yticks()[1] == pytest.approx(-whole.axes[0].get_yticks()[1] / 2)
    assert [text.get_text() for text in half.axes[8].texts if text.get_gid() == "scale"] == ["0.05 mV"]
    #hide_ms is the span hidden around every pulse: the bands, the blue samples and where gray starts follow it
    fig = plots.crosstalk_burst_lf_page(table, "c6-c5", clocks, hide_ms=(-0.5, 3.0))
    other = turn_delay("lead1", 3)
    assert hidden_patches(fig.axes[4]) == pytest.approx([(-0.5, 3.0), (other - 0.5, other + 3.0)])
    t, v = pulse_wave(table, "burstlf_3", 1, "lead1", hide=(-0.5, 3.0))
    np.testing.assert_allclose(traces(fig.axes[4])[0].get_ydata(), v[t <= other - 2], atol=1e-15)
    assert marks(fig.axes[4], "behind")[0].get_xdata()[0] == pytest.approx(74 * STEP_MS) #the first sample after 3.0
    assert small_print_of(fig)[0].count("from 0.5 ms before a pulse to 3 ms after it") == 1


def test_crosstalk_burst_lf_page_refuses():
    table = burst_waves("lf")
    clocks = burst_clocks(table)
    made = plt.get_fignums()
    #where the leads take turns a cycle is put together from two clocks: both have to be there, and one voice's
    #pulses can't sit on two
    odd_one = clocks.copy()
    odd_one.loc[(odd_one["condition"] == "burstlf_3") & (odd_one["pulse"] == 6) & (odd_one["lead"] == "lead1"),
                "clock_sample"] += 1
    other_patient = wave("single_1", "lead1", (7, 6), study="s2")
    for wrong, said in [((table, "c6-c5", clocks.iloc[:0]), "clock_sample for burstlf_3 pulse 2 on lead1"),
                        ((table, "c6-c5", clocks[clocks["pulse"] != 1]), "clock_sample for burstlf_3 pulse 1 on lead1"),
                        ((table, "c6-c5", odd_one), "more than one sample"),
                        ((table, "c6-c5", clocks.drop(columns="clock_sample")), "clock_sample"),
                        ((table, "c6-c5", None), "clocks must be the table"),
                        ((table, "c7-c6", clocks), "c7-c6"),
                        ((table[table["condition"].str.startswith("single")], "c6-c5", clocks), "no pulse of a burstlf"),
                        ((burst_waves("hf"), "c6-c5", clocks), "no pulse of a burstlf"),
                        ((table.iloc[:0], "c6-c5", clocks), "no rows"),
                        ((pd.concat([table, table]), "c6-c5", clocks), "more than once"),
                        ((pd.concat([table, table.assign(block="crosstalk2")]), "c6-c5", clocks), "one block"),
                        #another patient's rows are refused whatever they hold: here a channel the page passes over
                        ((pd.concat([table, other_patient]), "c6-c5", clocks), "one block"),
                        #a pulse number places a pulse, so it has to be one of the burst's
                        ((pd.concat([table, wave("burstlf_1", pulse=11)]), "c6-c5", clocks), "burstlf_1 pulse 11"),
                        ((pd.concat([table, wave("burstlf_3", pulse=21)]), "c6-c5", clocks), "burstlf_3 pulse 21"),
                        ((pd.concat([table, wave("burstlf_2", pulse=2.5)]), "c6-c5", clocks), "burstlf_2 pulse 2.5"),
                        ((pd.concat([table, wave("burstlf_2", pulse=None)]), "c6-c5", clocks), "not a pulse of")]:
        with pytest.raises(ValueError, match=said):
            plots.crosstalk_burst_lf_page(*wrong)
    for wrong in (0, np.nan, None):
        with pytest.raises(ValueError, match="spread"):
            plots.crosstalk_burst_lf_page(table, "c6-c5", clocks, spread=wrong)
    #a hidden span has to fit between where a waveform starts and where the next one does. From 3 ms before a
    #pulse, the last ms of the pulse before it would show inside the band. To 9.5 ms after, the other voice's
    #waveform (from 9.33 ms on lead 1, where it comes 11.33 ms after the first) would
    for wrong in ((-3.0, 2.5), (-1.0, 9.5), (2.5, -1.0)):
        with pytest.raises(ValueError, match="hide_ms"):
            plots.crosstalk_burst_lf_page(table, "c6-c5", clocks, hide_ms=wrong)
    assert plt.get_fignums() == made #none left open by a refusal


def test_crosstalk_burst_hf_page_joins_the_pulses():
    table = burst_waves("hf")
    fig = plots.crosstalk_burst_hf_page(table, "c6-c5")
    assert len(fig.axes) == 10 and (fig.get_figwidth(), fig.get_figheight()) == (17, 7.5)
    for r, lead in enumerate(("lead1", "lead2")):
        for k, variant in enumerate(range(1, 6)):
            ax = panel(fig, r, k, 5)
            name = f"bursthf_{variant}"
            #worked by hand: time 0 is the last pulse. The artifact is hidden, so the largest things a lead shows
            #in blue are the last pulses' values at 40 ms, 24 samples each: 0.75 (both together), 0.70 (taking
            #turns, GPi first), 0.65 ... A lead shows about 8,400 samples, so its top 0.5% is 42 of them: the 24 at
            #0.75 and 18 of the 24 at 0.70. The 99.5th percentile is 0.70, and the limits are 30% over it: 0.91
            #(half on lead 2). The largest sample, 0.75, would give 0.975
            assert ax.get_xlim() == (-76, 60)
            assert ax.get_ylim() == pytest.approx((-0.91 * LATE[lead], 0.91 * LATE[lead]))
            blue, pulses, absent = traces(ax), marks(ax, "pulse")[0], marks(ax, "absent")[0]
            note = [text.get_text() for text in ax.texts if text.get_gid() == "absent"]
            if variant in (3, 4): #taking turns: the last of the 20 pulses only, from time 0 on
                line, = blue
                t, v = pulse_wave(table, name, 20, lead)
                np.testing.assert_array_equal(line.get_xdata(), t[t > 0])
                np.testing.assert_array_equal(line.get_ydata(), v[t > 0])
                assert hidden_patches(ax) == pytest.approx([(-1.0, 2.5)]) and list(pulses.get_xdata()) == [0.0]
                #the 19 before it are marked in gray at their programmed times: the last pulse's own voice every
                #7.69 ms before it (pulses 18, 16 ... 2), and the other voice 3.85 ms before each of its pulses
                #(pulses 19, 17 ... 1), so 3.85 and 3.84 ms apart in turn. Pulse 1 is at -(9 * 7.69 + 3.85)
                own = [-7.69 * j for j in range(1, 10)]
                others = [-7.69 * j - 3.85 for j in range(10)]
                np.testing.assert_allclose(sorted(absent.get_xdata()), sorted(own + others), atol=1e-12)
                assert min(absent.get_xdata()) == pytest.approx(-73.06)
                assert note == ["earlier pulses are not in the block file"]
            else: #pulse n of 10 sits (n - 10) periods before 0, until the next one's waveform starts 2 ms before it
                assert len(blue) == 10 and len(absent.get_xdata()) == 0 and note == []
                for n, line in enumerate(blue, start=1):
                    at = (n - 10) * 7.69
                    t, v = pulse_wave(table, name, n, lead)
                    keep = t <= (60 if n == 10 else 7.69 - 2)
                    np.testing.assert_allclose(line.get_xdata(), t[keep] + at, atol=1e-12)
                    np.testing.assert_array_equal(line.get_ydata(), v[keep])
                np.testing.assert_allclose(pulses.get_xdata(), [(n - 10) * 7.69 for n in range(1, 11)])
                assert hidden_patches(ax) == pytest.approx([((n - 10) * 7.69 - 1, (n - 10) * 7.69 + 2.5)
                                                            for n in range(1, 11)])
            np.testing.assert_allclose(pulses.get_ydata(), 0.92 * 0.91 * LATE[lead])
            assert pulses.get_color() == plots.INK_COLOR and absent.get_color() == plots.BEHIND_COLOR
            #gray: the single of the voice that fired last, alone, at time 0, from the end of its hidden span
            behind, = marks(ax, "behind")
            ts, vs = pulse_wave(table, SECOND_SINGLE[variant], None, lead)
            np.testing.assert_array_equal(behind.get_xdata(), ts[ts > 2.5])
            np.testing.assert_array_equal(behind.get_ydata(), vs[ts > 2.5])
            assert says(ax) == []
    assert [panel(fig, 0, k, 5).get_title() for k in range(5)] == BURST_TITLES
    assert panel(fig, 0, 0, 5).get_ylabel() == "recorded on the STN lead (mV)"
    assert panel(fig, 1, 0, 5).get_ylabel() == "recorded on the GPi lead (mV)"
    assert [panel(fig, 1, k, 5).get_xlabel() for k in range(5)] == ["time after the last pulse (ms)"] * 5
    assert panel(fig, 0, 0, 5).get_xlabel() == ""
    assert fig.get_suptitle() == "s1 crosstalk: high-frequency bursts (130 Hz), channel 6-5"
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "the burst and what follows it", "the single pulse alone, at the last pulse"]
    assert small_print_of(fig)[1] == ("Marks along the top are the pulses. Pulses are joined in the order "
                                      "delivered, so steps can appear at the joins. The single's waveform ends "
                                      "at 48 ms.")


def test_crosstalk_burst_hf_page_what_is_missing_and_what_is_refused():
    table = burst_waves("hf")
    before = plt.get_fignums()
    #a pulse with no waveform is a gray mark and a gap, and the panel says what a gray mark is
    gone = (table["condition"] == "bursthf_1") & (table["pulse"] == 4) & (table["lead"] == "lead1")
    fig = plots.crosstalk_burst_hf_page(table[~gone], "c6-c5", title="mine")
    ax = panel(fig, 0, 0, 5)
    assert len(traces(ax)) == 9 and list(marks(ax, "absent")[0].get_xdata()) == pytest.approx([-6 * 7.69])
    assert len(marks(ax, "pulse")[0].get_xdata()) == 9 and len(hidden_patches(ax)) == 9
    assert [text.get_text() for text in ax.texts if text.get_gid() == "absent"] == [
        "a gray mark: that pulse has no waveform here"]
    assert traces(ax)[3].get_xdata()[0] == pytest.approx(-5 * 7.69 - 49 * STEP_MS) #pulse 5 comes after pulse 3
    assert fig.get_suptitle() == "mine"
    #a table that does hold an earlier pulse of a burst that takes turns: still only the last is drawn, and the
    #panel doesn't say the block file lacks them
    more = pd.concat([table, wave("bursthf_3", pulse=19, size=7.0)], ignore_index=True)
    fig = plots.crosstalk_burst_hf_page(more, "c6-c5")
    ax = panel(fig, 0, 2, 5)
    line, = traces(ax)
    t, v = pulse_wave(table, "bursthf_3", 20, "lead1")
    np.testing.assert_array_equal(line.get_ydata(), v[t > 0])
    assert len(marks(ax, "absent")[0].get_xdata()) == 19
    assert [text.get_text() for text in ax.texts if text.get_gid() == "absent"] == ["earlier pulses are not drawn"]
    #a burst with no pulse this page draws (none at all, or where the leads take turns no last pulse): its panel
    #says so, with no marks and no single in it
    none = table[(table["condition"] != "bursthf_2") & ((table["condition"] != "bursthf_4") | (table["lead"] != "lead2"))]
    fig = plots.crosstalk_burst_hf_page(pd.concat([none, wave("bursthf_4", "lead2", pulse=19)]), "c6-c5")
    for ax in (panel(fig, 0, 1, 5), panel(fig, 1, 1, 5), panel(fig, 1, 3, 5)):
        assert not traces(ax) and not marks(ax, "behind") and says(ax) == ["no waveform"]
        assert len(marks(ax, "pulse")[0].get_xdata()) == len(marks(ax, "absent")[0].get_xdata()) == 0
        assert hidden_patches(ax) == [] and not [text for text in ax.texts if text.get_gid() == "absent"]
    assert says(panel(fig, 0, 3, 5)) == [] and len(traces(panel(fig, 0, 3, 5))) == 1
    #no single, no gray. One lead, one row of panels. tail_ms is how far the last pulse is followed
    one = table[(table["lead"] == "lead2") & (table["condition"] != "single_2")]
    fig = plots.crosstalk_burst_hf_page(one, "c6-c5", tail_ms=30.0)
    assert len(fig.axes) == 5 and fig.get_figheight() == 3.75 and fig.axes[0].get_xlim() == (-76, 30)
    assert not marks(fig.axes[1], "behind") and len(marks(fig.axes[0], "behind")) == 1
    assert max(traces(fig.axes[0])[-1].get_xdata()) <= 30
    #nothing after 30 ms is shown, so the late values no longer set the limits: the response does (0.10 x 0.1 x 1.1),
    #and nothing is said about where a single ends
    assert fig.axes[0].get_ylim()[1] < 0.05
    assert small_print_of(fig)[1].endswith("so steps can appear at the joins.")
    #hide_ms moves the bands, the hidden samples and where gray starts
    fig = plots.crosstalk_burst_hf_page(table, "c6-c5", hide_ms=(-0.5, 3.0))
    ax = panel(fig, 0, 0, 5)
    assert hidden_patches(ax)[-1] == pytest.approx((-0.5, 3.0))
    t, v = pulse_wave(table, "bursthf_1", 10, "lead1", hide=(-0.5, 3.0))
    np.testing.assert_array_equal(traces(ax)[-1].get_ydata(), v)
    assert marks(ax, "behind")[0].get_xdata()[0] == pytest.approx(74 * STEP_MS)
    made = plt.get_fignums()
    assert len(made) == len(before) + 5
    other_patient = wave("single_1", "lead1", (7, 6), study="s2")
    for wrong, said in [((table[table["condition"].str.startswith("single")], "c6-c5"), "no pulse of a bursthf"),
                        ((burst_waves("lf"), "c6-c5"), "no pulse of a bursthf"),
                        #a burst that takes turns with only an earlier pulse: nothing of it is drawn
                        ((pd.concat([table[table["condition"].str.startswith("single")],
                                     wave("bursthf_3", pulse=19)]), "c6-c5"), "that this page draws"),
                        ((table, "c7-c6"), "c7-c6"), ((table.iloc[:0], "c6-c5"), "no rows"),
                        ((table.drop(columns="time_ms"), "c6-c5"), "time_ms"),
                        ((pd.concat([table, table]), "c6-c5"), "more than once"),
                        ((pd.concat([table, table.assign(study_id="s2")]), "c6-c5"), "one block"),
                        ((pd.concat([table, other_patient]), "c6-c5"), "one block"),
                        ((pd.concat([table, wave("bursthf_3", pulse=21)]), "c6-c5"), "bursthf_3 pulse 21"),
                        ((pd.concat([table, wave("bursthf_5", pulse=11)]), "c6-c5"), "bursthf_5 pulse 11"),
                        ((pd.concat([table, wave("bursthf_1", pulse=1.5)]), "c6-c5"), "bursthf_1 pulse 1.5")]:
        with pytest.raises(ValueError, match=said):
            plots.crosstalk_burst_hf_page(*wrong)
    #a hidden span has to fit between where a waveform starts (2 ms before its pulse) and where the next one
    #does (7.69 - 2 = 5.69 ms after it)
    for wrong in ((-3.0, 2.5), (-1.0, 6.0)):
        with pytest.raises(ValueError, match="hide_ms"):
            plots.crosstalk_burst_hf_page(table, "c6-c5", hide_ms=wrong)
    assert plt.get_fignums() == made #none left open by a refusal


def test_burst_pages_close_their_figure_and_keep_their_own_look(monkeypatch):
    lf, hf = burst_waves("lf"), burst_waves("hf")
    #a caller with a dark style still gets the page's white paper, and keeps their own settings afterwards
    with matplotlib.rc_context({"figure.facecolor": "black", "axes.facecolor": "black", "figure.dpi": 50}):
        for fig in (plots.crosstalk_burst_lf_page(lf, "c6-c5", burst_clocks(lf)),
                    plots.crosstalk_burst_hf_page(hf, "c6-c5")):
            assert matplotlib.colors.to_hex(fig.get_facecolor()) == "#ffffff" and fig.dpi == 80
            assert matplotlib.colors.to_hex(fig.axes[0].get_facecolor()) == "#ffffff"
        assert matplotlib.rcParams["figure.facecolor"] == "black" and matplotlib.rcParams["figure.dpi"] == 50
    #something goes wrong after the figure is made: it is closed, and the caller's style is as it was
    before, size = plt.get_fignums(), matplotlib.rcParams["font.size"]

    def broken(*args, **kwargs):
        raise RuntimeError("the drawing broke")

    monkeypatch.setattr(plots, "_finish_page", broken)
    with pytest.raises(RuntimeError, match="the drawing broke"):
        plots.crosstalk_burst_lf_page(lf, "c6-c5", burst_clocks(lf))
    with pytest.raises(RuntimeError, match="the drawing broke"):
        plots.crosstalk_burst_hf_page(hf, "c6-c5")
    assert plt.get_fignums() == before and matplotlib.rcParams["font.size"] == size


#the increment figures: one patient's waveforms depth by depth, and a measure across patients by depth

LOWER_PAIR = {"stim2": (4, 3), "stim3": (2, 4), "stim4": (3, 2)} #the lower ring's pair a stim contact leaves to record
STIM_SIZES = {"stim2": 1.0, "stim3": 0.5, "stim4": 0.25}
DEPTH_SIZES = {"depth1": 1.0, "depth2": 2.0, "depth3": 3.0}
INCREMENT_PAIR_SIZES = {**PAIR_SIZES, (4, 3): 0.1, (2, 4): 0.1, (3, 2): 0.1}
HER_PAIRS = [(3, 2), (4, 3), (2, 4), (6, 5), (7, 6), (5, 7), (8, 567)] #her order: the columns of a figure
CONTACTS = ["contact 2", "contact 3", "contact 4"]


def increment_wave(depth="depth1", stim="stim2", pair=(6, 5), size=None, block=None, retake="", **labels):
    """
    One made-up increment waveform, as merge.increment_waveforms gives it: wave's shape (150 mV within 1 ms of the
    pulse, then a response whose largest size is 0.10 * size, and 0.5 at 40 ms), with the increment table's labels
    size: by default the depth's times the stim contact's times the pair's (DEPTH_SIZES, STIM_SIZES,
    INCREMENT_PAIR_SIZES); labels: any label column to set another value in (study_id="s2", condition="burst_10")
    """
    size = DEPTH_SIZES[depth] * STIM_SIZES[stim] * INCREMENT_PAIR_SIZES[pair] if size is None else size
    w = wave("single_1", "lead1", pair, size)
    table = pd.DataFrame({"study_id": "s1", "stage": "stage1", "increment": 1, "depth": depth, "retake": retake,
                          "block": f"increment1_{depth}" if block is None else block, "stim_contact": stim,
                          "lead": "lead1", "branch": "deartifacted", "condition": "single",
                          "channel": f"lead1_c{pair[0]}-lead1_c{pair[1]}", "target": "stn", "stimulating": True,
                          "nave": 20, "time_ms": w["time_ms"].to_numpy(), "value_mV": w["value_mV"].to_numpy()})
    return table.assign(**labels)


def increment_table(depths=("depth1", "depth2", "depth3"), **kwargs):
    #one patient's singles on the lead that stimulates: at each depth and stim contact, the lower ring's pair that
    #contact leaves and the four pairs above it. 45 waveforms for three depths
    return pd.concat([increment_wave(depth, stim, pair, **kwargs) for depth in depths for stim in STIM_SIZES
                      for pair in [LOWER_PAIR[stim], *PAIRS]], ignore_index=True)


def test_increment_grid_is_depth_by_channel():
    data = increment_table()
    fig = plots.increment_grid(data)
    assert isinstance(fig, Figure) and len(fig.axes) == 21
    assert [panel(fig, 0, k, 7).get_title() for k in range(7)] == ["c3-c2", "c4-c3", "c2-c4", "c6-c5", "c7-c6",
                                                                   "c5-c7", "c8-c567"]
    colors = {}
    for r, depth in enumerate(DEPTH_SIZES):
        assert panel(fig, r, 0, 7).get_ylabel() == f"depth {r + 1}\nmV" and panel(fig, r, 1, 7).get_ylabel() == ""
        for k, pair in enumerate(HER_PAIRS):
            ax = panel(fig, r, k, 7)
            #a pair of the upper ring is recorded whichever contact stimulates. One of the lower ring only when
            #the contact that isn't in it does
            stims = [stim for stim in STIM_SIZES if pair in PAIRS or LOWER_PAIR[stim] == pair]
            lines = traces(ax)
            assert [line.get_label() for line in lines] == [stim.replace("stim", "contact ") for stim in stims]
            for line, stim in zip(lines, stims):
                mine = data[(data["depth"] == depth) & (data["stim_contact"] == stim)
                            & (data["channel"] == f"lead1_c{pair[0]}-lead1_c{pair[1]}")]
                np.testing.assert_array_equal(line.get_ydata(), mine["value_mV"].to_numpy())
                np.testing.assert_array_equal(line.get_xdata(), mine["time_ms"].to_numpy())
                colors.setdefault(line.get_label(), set()).add(line.get_color())
            assert ax.get_xlim() == pytest.approx((-2, 25))
            assert [line.get_xdata()[0] for line in marks(ax, "pulse")] == [0]
    #a stim contact keeps its color in every panel, alone in it or not
    assert list(colors) == ["contact 4", "contact 2", "contact 3"] #the order they are first met in: c3-c2 is stim4's
    assert all(len(held) == 1 for held in colors.values()) and len(set.union(*colors.values())) == 3
    legend = fig.legends[0]
    assert [text.get_text() for text in legend.get_texts()] == CONTACTS
    assert [handle.get_color() for handle in legend.legend_handles] == [colors[name].copy().pop() for name in CONTACTS]
    assert legend.get_title().get_text() == "stimulating"
    assert fig.get_suptitle() == "s1 increment 1, single: recorded on lead 1 (STN), the lead that stimulates"
    assert fig.get_supxlabel() == "time after the pulse (ms)"


def test_increment_grid_a_channel_shares_its_y_limits_down_the_depths():
    data = increment_table()
    #a column's limit is 10% over its largest response: depth 3 (3.0), the largest stim contact recorded on it and
    #the pair's size, times 0.10. c3-c2 is recorded only when contact 4 stimulates (0.25), c4-c3 only with
    #contact 2 (1.0), c2-c4 only with contact 3 (0.5), and both sizes of 0.1 are the lower ring's
    largest = [3 * 0.25 * 0.1, 3 * 1.0 * 0.1, 3 * 0.5 * 0.1, 3 * 1.0, 3 * 0.5, 3 * 0.25, 3 * 0.75]
    fig = plots.increment_grid(data)
    for k, size in enumerate(largest):
        for r in range(3):
            assert panel(fig, r, k, 7).get_ylim() == pytest.approx((-0.11 * size, 0.11 * size))
    joined = panel(fig, 0, 3, 7).get_shared_y_axes()
    assert joined.joined(panel(fig, 0, 3, 7), panel(fig, 2, 3, 7))
    assert not joined.joined(panel(fig, 0, 3, 7), panel(fig, 0, 4, 7))
    #sharey="all": one limit for the figure, from c6-c5 at depth 3 (0.30). "none": every panel its own
    fig = plots.increment_grid(data, sharey="all")
    assert all(ax.get_ylim() == pytest.approx((-0.33, 0.33)) for ax in fig.axes)
    fig = plots.increment_grid(data, sharey="none")
    for r in range(3):
        for k, size in enumerate(largest):
            limit = 0.11 * size * (r + 1) / 3
            assert panel(fig, r, k, 7).get_ylim() == pytest.approx((-limit, limit))
    #limits given: one size or (low, high) for every panel, or one per channel
    assert {ax.get_ylim() for ax in plots.increment_grid(data, ylim=0.5).axes} == {(-0.5, 0.5)}
    assert {ax.get_ylim() for ax in plots.increment_grid(data, ylim=(-0.1, 0.3)).axes} == {(-0.1, 0.3)}
    every = {"c3-c2": 1, "c4-c3": 2, "c2-c4": 3, "c6-c5": 4, "c7-c6": 5, "c5-c7": 6, "c8-c567": (-7, 8)}
    fig = plots.increment_grid(data, ylim=every)
    assert [panel(fig, 2, k, 7).get_ylim() for k in range(7)] == [(-1, 1), (-2, 2), (-3, 3), (-4, 4), (-5, 5),
                                                                  (-6, 6), (-7, 8)]
    del every["c5-c7"]
    with pytest.raises(ValueError, match="no limit for c5-c7"):
        plots.increment_grid(data, ylim=every)
    with pytest.raises(ValueError, match="sharey"):
        plots.increment_grid(data, sharey="row")


def test_increment_grid_depths_go_by_their_numbers_or_as_asked():
    #depth 10 comes after depth 2: by number, not by name
    data = pd.concat([increment_wave(depth, size=size, block=depth) for depth, size in
                      (("depth10", 1.0), ("depth2", 2.0), ("depth0", 3.0))], ignore_index=True)
    fig = plots.increment_grid(data)
    assert [ax.get_ylabel() for ax in fig.axes] == ["depth 0\nmV", "depth 2\nmV", "depth 10\nmV"]
    assert all(ax.get_ylim() == pytest.approx((-0.33, 0.33)) for ax in fig.axes)
    #depths picks and orders the rows, and only the depths drawn set a limit: without depth 0, depth 2's 0.20 does
    fig = plots.increment_grid(data, depths=["depth10", "depth2"])
    assert [ax.get_ylabel() for ax in fig.axes] == ["depth 10\nmV", "depth 2\nmV"]
    assert all(ax.get_ylim() == pytest.approx((-0.22, 0.22)) for ax in fig.axes)
    assert [traces(ax)[0].get_ydata().min() for ax in fig.axes] == pytest.approx([-0.10, -0.20]) #each row its depth
    with pytest.raises(ValueError, match="no rows for depth7"):
        plots.increment_grid(data, depths=["depth2", "depth7"])
    with pytest.raises(ValueError, match="depth2 is asked for twice"):
        plots.increment_grid(data, depths=["depth2", "depth2"])
    #a depth with another kind of name keeps it, after the numbered ones
    named = pd.concat([data, increment_wave("depth1", size=1.0).assign(depth="target", block="target")])
    assert plots.increment_grid(named).axes[3].get_ylabel() == "target\nmV"


def test_increment_grid_one_patient_one_lead_one_condition_one_take():
    data = increment_table(depths=("depth1",))
    for column, other in (("study_id", "s2"), ("stage", "stage2"), ("increment", 2), ("lead", "lead2"),
                          ("branch", "not_deartifacted"), ("condition", "burst_10"), ("stimulating", False)):
        with pytest.raises(ValueError, match=f"one {column}, and this table holds 2"):
            plots.increment_grid(pd.concat([data, data.assign(**{column: other})]))
    #a stim contact taken twice at one depth (two blocks hold it): its line would be two waveforms. The message
    #names the blocks to pick from
    again = increment_table(depths=("depth1",), block="increment1_depth1_v2", retake="v2")
    with pytest.raises(ValueError, match="depth1 contact 2 has 2 blocks .increment1_depth1, increment1_depth1_v2."):
        plots.increment_grid(pd.concat([data, again]))
    with pytest.raises(ValueError, match="no rows"):
        plots.increment_grid(data.iloc[:0])
    for column in ("depth", "block", "time_ms", "value_mV", "stim_contact", "channel", "study_id"):
        with pytest.raises(ValueError, match=f"no '{column}' column"):
            plots.increment_grid(data.drop(columns=column))
    #a label nobody filled in is refused, not drawn under "None"
    for column in ("study_id", "condition"):
        with pytest.raises(ValueError, match=f"the rows have no {column}"):
            plots.increment_grid(data.assign(**{column: None}))
    for column in ("stim_contact", "channel"): #every sample is a row: 15 waveforms of 1,222 samples here
        with pytest.raises(ValueError, match=f"18330 rows have no {column}"):
            plots.increment_grid(data.assign(**{column: None}))
    with pytest.raises(ValueError, match="rows have no depth"):
        plots.increment_grid(data.assign(depth=None))
    with pytest.raises(ValueError, match="same time_ms more than once"): #the same rows twice: no label tells them apart
        plots.increment_grid(pd.concat([data, data]))
    #two depths with one number would be two rows both called depth 1
    with pytest.raises(ValueError, match="depth01, depth1 have the same number"):
        plots.increment_grid(pd.concat([data, data.assign(depth="depth01", block="increment1_depth01")]))
    assert plt.get_fignums() == [] #none left open by a refusal
    #either take alone is a figure, and the row says which block it is by what the block's name adds to its depth
    assert plots.increment_grid(again).axes[0].get_ylabel() == "depth 1 (v2)\nmV"
    fig = plots.increment_grid(data)
    assert len(fig.axes) == 7 and fig.axes[0].get_ylabel() == "depth 1\nmV"
    #a depth spread over two blocks that hold different stim contacts (the recording went on in a second file) is
    #one row, and the row says which contacts come from the block named v2
    spread = pd.concat([data[data["stim_contact"] == "stim2"], again[again["stim_contact"] != "stim2"]])
    fig = plots.increment_grid(spread)
    assert fig.axes[0].get_ylabel() == "depth 1\nv2: contact 3, contact 4\nmV"
    assert [line.get_label() for line in traces(fig.axes[3])] == CONTACTS
    #the name is read off the block, so a block that isn't marked as a retake still says what sets it apart
    #(uh3001's increment1_depth3_c4, uh3019's increment1_depth5_moveDBS_target), with or without a retake column
    noted = increment_table(depths=("depth1",), block="increment1_depth1_moveDBS_target")
    assert plots.increment_grid(noted).axes[0].get_ylabel() == "depth 1 (moveDBS_target)\nmV"
    assert plots.increment_grid(noted.drop(columns="retake")).axes[0].get_ylabel() == "depth 1 (moveDBS_target)\nmV"
    contact = pd.concat([data[data["stim_contact"] != "stim4"],
                         increment_table(depths=("depth1",), block="increment1_depth1_c4")
                         .query("stim_contact == 'stim4'")])
    assert plots.increment_grid(contact).axes[0].get_ylabel() == "depth 1\nc4: contact 4\nmV"
    #a block named some other way goes by its retake mark, and by nothing when it has none
    other = data.assign(block="monday")
    assert plots.increment_grid(other).axes[0].get_ylabel() == "depth 1\nmV"
    assert plots.increment_grid(other.assign(retake="v3")).axes[0].get_ylabel() == "depth 1 (v3)\nmV"


def test_increment_grid_says_what_it_shows():
    data = increment_table(depths=("depth1",))
    #the lead that records while the other stimulates, another branch, a lead with no target, a title given
    other = data.assign(stimulating=False, increment=2)
    assert plots.increment_grid(other).get_suptitle() == ("s1 increment 2, single: recorded on lead 1 (STN) while "
                                                          "the other lead stimulates")
    raw = data.assign(branch="not_deartifacted")
    assert plots.increment_grid(raw).get_suptitle() == ("s1 increment 1, single, not de-artifacted: recorded on "
                                                        "lead 1 (STN), the lead that stimulates")
    bare = data.drop(columns=["target", "stimulating", "stage"])
    assert plots.increment_grid(bare).get_suptitle() == "s1 increment 1, single: recorded on lead 1"
    assert plots.increment_grid(data, title="mine").get_suptitle() == "mine"
    #a stim contact by any other name is drawn under it, in a color no known contact has
    odd = pd.concat([data, increment_wave("depth1", "stim2", (6, 5), size=1.0).assign(stim_contact="ring")])
    fig = plots.increment_grid(odd)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [*CONTACTS, "ring"]
    assert len({handle.get_color() for handle in fig.legends[0].legend_handles}) == 4
    #xlim and panel_size are the caller's
    fig = plots.increment_grid(data, xlim=(-1, 30), panel_size=(2.0, 1.0))
    assert fig.axes[0].get_xlim() == (-1, 30) and fig.get_figheight() == pytest.approx(1.0 + 1.1)


def test_increment_grid_a_missing_panel_says_so():
    data = increment_table()
    gone = (data["depth"] == "depth2") & (data["channel"] == "lead1_c6-lead1_c5")
    fig = plots.increment_grid(data[~gone])
    ax = panel(fig, 1, 3, 7)
    assert traces(ax) == [] and [text.get_text() for text in ax.texts] == ["no waveform"]
    assert ax.get_ylim() == pytest.approx((-0.33, 0.33)) and ax.get_xlim() == pytest.approx((-2, 25))
    #a stim contact with no waveform in one panel: the others keep their colors there
    gone = (data["depth"] == "depth1") & (data["stim_contact"] == "stim2") & (data["channel"] == "lead1_c7-lead1_c6")
    fig = plots.increment_grid(data[~gone])
    here = {line.get_label(): line.get_color() for line in traces(panel(fig, 0, 4, 7))}
    full = {line.get_label(): line.get_color() for line in traces(panel(fig, 1, 4, 7))}
    assert list(here) == ["contact 3", "contact 4"] and list(full) == CONTACTS
    assert all(here[name] == full[name] for name in here)
    #a panel whose waveforms are flat in the response window can't set a limit: with sharey="none" that is said
    flat = data.copy()
    flat.loc[(flat["depth"] == "depth1") & (flat["channel"] == "lead1_c6-lead1_c5")
             & (flat["time_ms"] > 2), "value_mV"] = 0.0
    assert panel(plots.increment_grid(flat), 0, 3, 7).get_ylim() == pytest.approx((-0.33, 0.33))
    with pytest.raises(ValueError, match="depth1 c6-c5 has no response"):
        plots.increment_grid(flat, sharey="none")
    assert len(plt.get_fignums()) == 3


def test_increment_grid_draws_a_pair_as_one_pulse_and_says_it_is_the_second():
    #preprocess_dbs takes the single off a pair and moves the pair back by its gap, in both branches. So a pair's
    #waveform has one pulse in it, its second, at time 0, and the gap in its name is not a time in the waveform.
    #That is preprocess_dbs's doing and is checked there and on the real blocks. This checks only what the figure
    #does with it: one pulse mark, no time taken from the name, and the axis says whose pulse time 0 is
    data = pd.concat([increment_wave("depth1", stim, (6, 5), condition="paired_7.70_1") for stim in STIM_SIZES],
                     ignore_index=True)
    fig = plots.increment_grid(data)
    ax = fig.axes[0]
    assert [line.get_xdata()[0] for line in marks(ax, "pulse")] == [0.0]
    assert ax.get_ylim() == pytest.approx((-0.11, 0.11)) and ax.get_xlim() == pytest.approx((-2, 25))
    assert fig.get_supxlabel() == "time after the second pulse (ms)"
    assert " ".join(fig.get_suptitle().split()) == ("s1 increment 1, paired_7.70_1: recorded on lead 1 (STN), the "
                                                    "lead that stimulates")
    assert plots.increment_grid(data.assign(condition="burst_10")).get_supxlabel() == "time after the pulse (ms)"


def title_box(fig):
    #where a figure's title is once it is drawn, in pixels
    fig.canvas.draw()
    return next(text for text in fig.texts if text.get_text() == fig.get_suptitle()).get_window_extent()


def boxes_overlap(a, b) -> bool:
    #whether two boxes of a drawn figure share any area
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def test_increment_figures_fit_their_title_on_a_narrow_figure():
    #one column: the title is longer than the figure is wide, so it is broken into lines, every word kept
    data = pd.concat([increment_wave("depth1", stim, (6, 5)) for stim in STIM_SIZES], ignore_index=True)
    wide = "s1 increment 1, single: recorded on lead 1 (STN), the lead that stimulates"
    for fig in (plots.increment_grid(data), plots.increment_grid(data, title=wide)):
        assert "\n" in fig.get_suptitle() and " ".join(fig.get_suptitle().split()) == wide
        box = title_box(fig)
        assert 0 <= box.x0 and box.x1 <= fig.bbox.width
        #the legend is beside the panels at the top: the title stops before it
        assert not boxes_overlap(box, fig.legends[0].get_window_extent())
    m = increment_measures()
    m = m[m["channel"] == "lead1_c6-lead1_c5"]
    fig = plots.increment_measure_grid(m, "rms")
    assert " ".join(fig.get_suptitle().split()) == ("increment 1 rms, single: recorded on lead 1 (STN), the lead "
                                                    "that stimulates. 3 patients")
    box = title_box(fig)
    assert "\n" in fig.get_suptitle() and 0 <= box.x0 and box.x1 <= fig.bbox.width
    #a narrower panel still, where the legend takes much of the figure's width: the title stays left of it
    for title in (None, "STN DBS, GPi DBS, ERNA RMS in the stimulating lead at all sites"):
        fig = plots.increment_measure_grid(m, "rms", panel_size=(1.2, 1.5), title=title)
        box = title_box(fig)
        assert 0 <= box.x0 and box.x1 <= fig.bbox.width
        assert not boxes_overlap(box, fig.legends[0].get_window_extent())
    #a title that fits is left on one line
    assert "\n" not in plots.increment_grid(increment_table(depths=("depth1",))).get_suptitle()
    assert "\n" not in plots.increment_measure_grid(increment_measures(), "rms").get_suptitle()


def test_increment_grid_closes_its_figure_and_keeps_the_callers_settings(monkeypatch):
    data = increment_table(depths=("depth1",))
    before, size = plt.get_fignums(), matplotlib.rcParams["font.size"]

    def broken(*args, **kwargs):
        raise RuntimeError("the drawing broke")

    monkeypatch.setattr(plots, "draw_waveforms", broken)
    with pytest.raises(RuntimeError, match="the drawing broke"):
        plots.increment_grid(data)
    assert plt.get_fignums() == before and matplotlib.rcParams["font.size"] == size


def increment_measures(patients=("p1", "p2", "p3"), depths=("depth1", "depth2", "depth3")):
    """
    A made-up increment measure table, one row per (patient, depth, stim contact, channel), as the release's
    erna_mV.csv has them for one increment, recording lead, branch and condition (the lead that stimulates):
        rms = patient number + 10 * depth number + 100 * stim contact number + 1000 * the pair's place in her order
    so for 3 patients the mean over patients is the middle patient's value
    """
    rows = []
    for p, patient in enumerate(patients, start=1):
        for depth in depths:
            for stim in STIM_SIZES:
                for pair in [LOWER_PAIR[stim], *PAIRS]:
                    rows.append({"study_id": patient, "stage": "stage1", "increment": 1, "depth": depth,
                                 "retake": np.nan, "block": f"increment1_{depth}", "stim_contact": stim,
                                 "lead": "lead1", "branch": "deartifacted", "condition": "single",
                                 "channel": f"lead1_c{pair[0]}-lead1_c{pair[1]}", "target": "stn",
                                 "stimulating": True, "nave": 20,
                                 "rms": float(p + 10 * int(depth[5:]) + 100 * int(stim[4:])
                                              + 1000 * (HER_PAIRS.index(pair) + 1)),
                                 "n_peaks": float(depth[5:])})
    return pd.DataFrame(rows)


def test_increment_measure_grid_is_stim_contact_by_pair():
    m = increment_measures()
    fig = plots.increment_measure_grid(m, "rms")
    assert len(fig.axes) == 21
    for r, stim in enumerate((2, 3, 4)):
        for k, pair in enumerate(HER_PAIRS):
            ax = panel(fig, r, k, 7)
            if pair in PAIRS or LOWER_PAIR[f"stim{stim}"] == pair:
                lines = patient_lines(ax)
                assert [line.get_label() for line in lines] == ["p1", "p2", "p3"]
                base = 100 * stim + 1000 * (k + 1)
                for p, line in enumerate(lines, start=1):
                    assert list(line.get_xdata()) == [0, 1, 2]
                    assert list(line.get_ydata()) == [base + p + 10, base + p + 20, base + p + 30]
                mean, = marks(ax, "mean")
                assert list(mean.get_ydata()) == [base + 12, base + 22, base + 32]
                assert [text.get_text() for text in ax.texts] == []
            else: #a lower-ring pair with the contact in it stimulating: not recorded
                assert len(ax.lines) == 0 and [text.get_text() for text in ax.texts] == ["no values"]
            assert list(ax.get_xticks()) == [0, 1, 2] and ax.get_xlim() == (-0.7, 2.7)
    assert [panel(fig, 0, k, 7).get_title() for k in range(7)] == ["c3-c2", "c4-c3", "c2-c4", "c6-c5", "c7-c6",
                                                                   "c5-c7", "c8-c567"]
    assert [panel(fig, r, 0, 7).get_ylabel() for r in range(3)] == [f"stim contact {n}\nrms" for n in (2, 3, 4)]
    assert [tick.get_text() for tick in panel(fig, 2, 0, 7).get_xticklabels()] == ["1", "2", "3"]
    assert fig.get_supxlabel() == "depth"
    assert fig.get_suptitle() == ("increment 1 rms, single: recorded on lead 1 (STN), the lead that stimulates. "
                                  "3 patients")
    #a patient keeps its color in every panel, and the legend names the patients and the mean
    colors = [[line.get_color() for line in patient_lines(ax)] for ax in fig.axes if patient_lines(ax)]
    assert all(c == colors[0] for c in colors) and len(set(colors[0])) == 3
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["p1", "p2", "p3", MEAN_LABEL]
    #a stim contact's panels share their y axis, so the pairs compare along a row. The contacts don't
    assert panel(fig, 0, 3, 7).get_ylim() == panel(fig, 0, 6, 7).get_ylim()
    assert panel(fig, 0, 3, 7).get_ylim() != panel(fig, 1, 3, 7).get_ylim()
    assert panel(fig, 0, 3, 7).get_shared_y_axes().joined(panel(fig, 0, 3, 7), panel(fig, 0, 6, 7))
    assert not panel(fig, 0, 3, 7).get_shared_y_axes().joined(panel(fig, 0, 3, 7), panel(fig, 1, 3, 7))
    fig = plots.increment_measure_grid(m, "rms", sharey="none")
    assert panel(fig, 0, 3, 7).get_ylim() != panel(fig, 0, 6, 7).get_ylim()


def test_increment_measure_grid_picks_and_says():
    m = increment_measures(depths=("depth10", "depth2", "depth0"))
    #depths go by their numbers, or as asked
    fig = plots.increment_measure_grid(m, "n_peaks")
    assert [tick.get_text() for tick in fig.axes[-1].get_xticklabels()] == ["0", "2", "10"]
    assert list(patient_lines(panel(fig, 0, 3, 7))[0].get_ydata()) == [0, 2, 10]
    assert panel(fig, 0, 0, 7).get_ylabel() == "stim contact 2\nn_peaks"
    fig = plots.increment_measure_grid(m, "n_peaks", depths=["depth10", "depth0"], ylabel="peaks", title="mine")
    assert [tick.get_text() for tick in fig.axes[-1].get_xticklabels()] == ["10", "0"]
    assert list(patient_lines(panel(fig, 0, 3, 7))[0].get_ydata()) == [10, 0]
    assert panel(fig, 1, 0, 7).get_ylabel() == "stim contact 3\npeaks" and fig.get_suptitle() == "mine"
    #a table cut down to the upper ring's pairs is a grid of those
    upper = m[m["channel"].map(plots.pair_name).isin(["c6-c5", "c7-c6", "c5-c7", "c8-c567"])]
    fig = plots.increment_measure_grid(upper, "rms")
    assert len(fig.axes) == 12 and [panel(fig, 0, k, 4).get_title() for k in range(4)] == ["c6-c5", "c7-c6", "c5-c7",
                                                                                           "c8-c567"]
    #where the patients' leads sit in different targets, the title counts them, so a mean isn't read as one target's
    mixed = m.assign(target=m["study_id"].map({"p1": "stn", "p2": "stn", "p3": "gpi"}))
    assert plots.increment_measure_grid(mixed, "rms").get_suptitle() == (
        "increment 1 rms, single: recorded on lead 1 (GPi in 1 patient, STN in 2), the lead that stimulates. "
        "3 patients")
    blank = m.assign(target=m["study_id"].map({"p1": "stn", "p2": "stn", "p3": None}))
    assert plots.increment_measure_grid(blank, "rms").get_suptitle() == (
        "increment 1 rms, single: recorded on lead 1 (STN in 2 patients, no target given for 1), the lead that "
        "stimulates. 3 patients")
    other = m.assign(stimulating=False, branch="not_deartifacted", increment=2).drop(columns="target")
    assert plots.increment_measure_grid(other, "rms").get_suptitle() == (
        "increment 2 rms, single, not de-artifacted: recorded on lead 1 while the other lead stimulates. 3 patients")
    #colors: a dict picks patients out, and more than 8 patients are all one gray
    fig = plots.increment_measure_grid(m, "rms", colors={"p2": "red"})
    assert [line.get_color() for line in patient_lines(panel(fig, 0, 3, 7))] == [plots.PATIENT_COLOR, "red",
                                                                                 plots.PATIENT_COLOR]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["p2", "another patient", MEAN_LABEL]
    many = increment_measures(patients=[f"p{n}" for n in range(1, 10)], depths=("depth1",))
    fig = plots.increment_measure_grid(many, "rms")
    assert {line.get_color() for line in patient_lines(panel(fig, 0, 3, 7))} == {plots.PATIENT_COLOR}
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["a patient", MEAN_LABEL]


def test_increment_measure_grid_a_value_missing_keeps_its_place():
    m = increment_measures()
    #p3 has no value at depth 2 on c6-c5 with contact 2 (NaN: not measured), and no row at all at depth 3 there
    here = (m["study_id"] == "p3") & (m["stim_contact"] == "stim2") & (m["channel"] == "lead1_c6-lead1_c5")
    m.loc[here & (m["depth"] == "depth2"), "rms"] = np.nan
    m = m[~(here & (m["depth"] == "depth3"))]
    fig = plots.increment_measure_grid(m, "rms")
    ax = panel(fig, 0, 3, 7)
    line = patient_lines(ax)[2]
    assert line.get_label() == "p3" and line.get_ydata()[0] == 4213 and np.isnan(line.get_ydata()[1:]).all()
    #the mean is over the patients with a value: p1 and p2, 4221.5 and 4231.5, and the panel says how many
    mean, = marks(ax, "mean")
    assert list(mean.get_ydata()) == [4212, 4221.5, 4231.5]
    assert counts(ax) == {1: "2", 2: "2"} and counts(panel(fig, 0, 4, 7)) == {}
    #a depth nobody has a value at in one panel keeps its place on the axis
    m.loc[(m["depth"] == "depth1") & (m["stim_contact"] == "stim3") & (m["channel"] == "lead1_c7-lead1_c6"),
          "rms"] = np.nan
    fig = plots.increment_measure_grid(m, "rms")
    ax = panel(fig, 1, 4, 7)
    assert np.isnan(marks(ax, "mean")[0].get_ydata()[0]) and counts(ax) == {0: "0"}
    assert [tick.get_text() for tick in panel(fig, 2, 4, 7).get_xticklabels()] == ["1", "2", "3"]


def test_increment_measure_grid_counts_have_room_at_seven_depths():
    #drawn for real, at the size the figure is made: 12 patients over 7 depths, and on c6-c5 with contact 2 one
    #patient has no value at any depth, so every depth says 11. The numbers stand clear of each other, and the "n"
    #that names their row sits between the panel's left edge and the first of them
    m = increment_measures(patients=[f"p{n:02d}" for n in range(1, 13)], depths=[f"depth{n}" for n in range(7)])
    m = m[~((m["study_id"] == "p12") & (m["stim_contact"] == "stim2") & (m["channel"] == "lead1_c6-lead1_c5"))]
    fig = plots.increment_measure_grid(m, "rms")
    ax = panel(fig, 0, 3, 7)
    assert counts(ax) == {k: "11" for k in range(7)}
    fig.canvas.draw()
    boxes = [text.get_window_extent() for text in ax.texts if text.get_gid() == "count"]
    assert all(boxes[k].x1 < boxes[k + 1].x0 for k in range(len(boxes) - 1)) #no count runs into the next
    name = next(text for text in ax.texts if text.get_gid() == "count_name").get_window_extent()
    assert ax.get_window_extent().x0 <= name.x0 and name.x1 < boxes[0].x0
    #and a count stays under the lowest point of all the panels that share its y axis (the stim contact's row)
    row = [panel(fig, 0, k, 7) for k in range(7)]
    lowest = min(other.transData.transform((x, y))[1] for other in row for line in other.lines
                 for x, y in zip(line.get_xdata(), line.get_ydata()) if np.isfinite(y))
    assert max(box.y1 for box in boxes) < lowest - 2


def test_increment_measure_grid_refuses():
    m = increment_measures()
    for column, other in (("stage", "stage2"), ("increment", 2), ("lead", "lead2"), ("branch", "not_deartifacted"),
                          ("condition", "burst_10"), ("stimulating", False)):
        with pytest.raises(ValueError, match=f"one {column}, and this table holds 2"):
            plots.increment_measure_grid(pd.concat([m, m.assign(**{column: other})]), "rms")
    #a depth taken twice by one patient. The message names the two blocks, and how many more cases there are
    again = m[(m["study_id"] == "p2") & (m["depth"] == "depth2")].assign(retake="v2", block="increment1_depth2_v2")
    with pytest.raises(ValueError, match=r"p2 depth2 contact 2 has 2 blocks \(increment1_depth2, "
                                         r"increment1_depth2_v2\), and 2 more like it"):
        plots.increment_measure_grid(pd.concat([m, again]), "rms")
    #also when the second take holds other channels than the first, so that no point would have two rows: one
    #contact's panels would mix the two takes
    here = (m["study_id"] == "p2") & (m["depth"] == "depth2") & (m["stim_contact"] == "stim3")
    mixed = m.copy()
    mixed.loc[here & (m["channel"] == "lead1_c6-lead1_c5"), "block"] = "increment1_depth2_v2"
    with pytest.raises(ValueError, match=r"p2 depth2 contact 3 has 2 blocks \(increment1_depth2, "
                                         r"increment1_depth2_v2\): a patient's values"):
        plots.increment_measure_grid(mixed, "rms")
    #a depth spread over two blocks with different stim contacts is one take of each, and is drawn
    spread = m.copy()
    spread.loc[(m["depth"] == "depth2") & (m["stim_contact"] == "stim4"), "block"] = "increment1_depth2_v2"
    assert len(plots.increment_measure_grid(spread, "rms").axes) == 21
    plt.close("all")
    #with no block column only two rows for one point can be seen, and the message names what tells them apart
    with pytest.raises(ValueError, match="p2 has 2 rows at depth 'depth2', which differ in 'retake'"):
        plots.increment_measure_grid(pd.concat([m, again]).drop(columns="block"), "rms")
    with pytest.raises(ValueError, match="depth01, depth1 have the same number"):
        plots.increment_measure_grid(pd.concat([m, m[m["depth"] == "depth1"].assign(depth="depth01")]), "rms")
    for wrong, said in [((m.iloc[:0], "rms"), "no rows"), ((m, "coastline"), "'coastline'"),
                        ((m.drop(columns="stim_contact"), "rms"), "'stim_contact'"),
                        ((m.assign(study_id=None), "rms"), "no study_id"),
                        ((m.assign(rms="big"), "rms"), "isn't a number")]:
        with pytest.raises(ValueError, match=said):
            plots.increment_measure_grid(*wrong)
    for wrong, said in [({"depths": ["depth9"]}, "no rows for depth9"), ({"depths": ["depth1", "depth1"]}, "twice"),
                        ({"depths": []}, "no depth"), ({"sharey": "all"}, "sharey"),
                        ({"colors": {"p1": "no such color"}}, "not a color")]:
        with pytest.raises(ValueError, match=said):
            plots.increment_measure_grid(m, "rms", **wrong)
    assert plt.get_fignums() == [] #none left open by a refusal


#the stage 2 figure: one lead's channels laid out as the lead

#her 12 stage 2 pairs and where the figure puts each: (row, column), row 0 at the top of the lead (contact 8)
STAGE2_PLACES = {"c8-c567": (0, 1),
                 "c5-c6": (1, 0), "c6-c7": (1, 1), "c7-c5": (1, 2),
                 "c2-c5": (2, 0), "c3-c6": (2, 1), "c4-c7": (2, 2), "c567-c234": (2, 3),
                 "c2-c3": (3, 0), "c3-c4": (3, 1), "c4-c2": (3, 2),
                 "c1-c234": (4, 1)}
#the 7 pairs left on the lead that stimulates while its contact 3 does: the ones contact 3 is not in
WITHOUT_3 = ["c8-c567", "c5-c6", "c6-c7", "c7-c5", "c2-c5", "c4-c7", "c4-c2"]
#the size of each made-up response: 1 for the first pair of STAGE2_PLACES, 2 for the second ... 12 for the last
STAGE2_SIZES = {pair: float(n) for n, pair in enumerate(STAGE2_PLACES, start=1)}
ROW_NAMES = ["8 and the dorsal ring", "dorsal ring", "dorsal to ventral", "ventral ring", "1 and the ventral ring"]


def stage2_wave(pair="c5-c6", condition="single", lead="lead1", size=None, second_ms=None, **labels):
    """
    One made-up stage 2 waveform, as stage2.stage2_waveforms gives it: wave's shape (150 mV within 1 ms of the
    pulse, then a response whose largest size is 0.10 * size, and 0.5 at 40 ms), with the stage 2 table's labels
    size: by default the pair's (STAGE2_SIZES); labels: any label column to set another value in
    """
    w = wave("single_1", "lead1", (6, 5), STAGE2_SIZES[pair] if size is None else size, second_ms=second_ms)
    first, second = pair.split("-")
    table = pd.DataFrame({"study_id": "s1", "block": "dbs1_3", "stim_lead": "lead1", "stim": "stim3",
                          "output": "dbs_bipolar", "branch": "deartifacted", "condition": condition, "nave": 15,
                          "channel": f"{lead}_{first}-{lead}_{second}", "time_ms": w["time_ms"].to_numpy(),
                          "value_mV": w["value_mV"].to_numpy()})
    return table.assign(**labels)


def stage2_table(pairs=tuple(STAGE2_PLACES), conditions=("single",), **kwargs):
    #one lead's waveforms for one run: every pair asked for, for every condition asked for
    return pd.concat([stage2_wave(pair, condition, **kwargs) for pair in pairs for condition in conditions],
                     ignore_index=True)


def said(fig):
    #a figure's title on one line, however it was broken to fit
    return " ".join(fig.get_suptitle().split())


def place(ax):
    #where a panel sits in its figure's grid: (row, column), and the grid's (rows, columns)
    spec = ax.get_subplotspec()
    return (spec.rowspan.start, spec.colspan.start), spec.get_gridspec().get_geometry()


def lead_place(pair):
    #where a pair belongs on the lead, worked out from its contacts and not read off a table. The row is from the
    #rings its contacts are in: 8 is above the dorsal ring (5, 6, 7), the ventral ring (2, 3, 4) is under it, 1 is
    #the tip. The column is the first contact's place in its ring. 8 and 1 are single contacts and sit in the
    #middle, and the pair of the two whole rings has a column of its own
    first, second = (name[1:] for name in pair.split("-"))
    dorsal, ventral = "567", "234"
    if first == "8":
        return (0, 1)
    if first == "1":
        return (4, 1)
    if (first, second) == (dorsal, ventral):
        return (2, 3)
    row = 1 if first in dorsal and second in dorsal else 3 if first in ventral and second in ventral else 2
    return (row, (dorsal if first in dorsal else ventral).index(first))


def test_stage2_lead_grid_lays_the_pairs_out_as_the_lead():
    assert {pair: lead_place(pair) for pair in STAGE2_PLACES} == STAGE2_PLACES
    #the lead that does not stimulate records all 12 pairs: every one is at its own place, in a grid of 5 rows
    #(8 at the top, 1 at the tip) and 4 columns (the fourth holds only the pair of the two whole rings)
    data = stage2_table(lead="lead2")
    fig = plots.stage2_lead_grid(data)
    assert len(fig.axes) == 12
    by_title = {ax.get_title(): ax for ax in fig.axes}
    assert sorted(by_title) == sorted(STAGE2_PLACES)
    for pair, where in STAGE2_PLACES.items():
        assert place(by_title[pair]) == (where, (5, 4))
        line, = traces(by_title[pair])
        mine = data[data["channel"] == f"lead2_{pair.split('-')[0]}-lead2_{pair.split('-')[1]}"]
        np.testing.assert_array_equal(line.get_ydata(), mine["value_mV"])
        np.testing.assert_array_equal(line.get_xdata(), mine["time_ms"])
        assert [m.get_xdata()[0] for m in marks(by_title[pair], "pulse")] == [0.0]
    #the lead that stimulates has no pair with the stimulating contact in it. The seven left keep their places,
    #and the grid keeps its five rows, so the same pair is in the same spot whichever contact stimulates. With no
    #pair of the two whole rings there is no fourth column
    fig = plots.stage2_lead_grid(stage2_table(WITHOUT_3))
    by_title = {ax.get_title(): ax for ax in fig.axes}
    assert sorted(by_title) == sorted(WITHOUT_3)
    for pair in WITHOUT_3:
        assert place(by_title[pair]) == (STAGE2_PLACES[pair], (5, 3))
    #each row is named once, on its first panel from the left
    assert by_title["c8-c567"].get_ylabel() == "8 and the dorsal ring\nmV"
    assert by_title["c5-c6"].get_ylabel() == "dorsal ring\nmV" and by_title["c6-c7"].get_ylabel() == ""
    assert by_title["c2-c5"].get_ylabel() == "dorsal to ventral\nmV" and by_title["c4-c7"].get_ylabel() == ""
    assert by_title["c4-c2"].get_ylabel() == "ventral ring\nmV" #the only pair of its row that is left
    assert fig.get_supxlabel() == "time after the pulse (ms)"
    assert said(fig) == ("s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. single, recorded on lead 1, the lead "
                         "that stimulates")
    assert fig.legends == [] #one condition: the title names it
    #with places left empty, the ticks are labeled on the lowest panel of each column and the first of each row
    shown = {pair: (ax.xaxis.get_tick_params()["labelbottom"], ax.yaxis.get_tick_params()["labelleft"])
             for pair, ax in by_title.items()}
    assert shown == {"c8-c567": (False, True), "c5-c6": (False, True), "c6-c7": (True, False),
                     "c7-c5": (False, False), "c2-c5": (True, True), "c4-c7": (False, False),
                     "c4-c2": (True, True)}


def test_stage2_lead_grid_limits():
    #by default every panel shares one limit, 10% over the largest response of the figure: c1-c234 here, the 12th
    #pair, 0.10 * 12 = 1.2 mV. The artifact (150 mV) and the bump at 40 ms (0.5 mV) never set it
    data = stage2_table(lead="lead2")
    fig = plots.stage2_lead_grid(data)
    assert all(ax.get_ylim() == pytest.approx((-1.32, 1.32)) for ax in fig.axes)
    assert all(ax.get_xlim() == pytest.approx((-1, 25)) for ax in fig.axes)
    first = fig.axes[0]
    assert all(first.get_shared_y_axes().joined(first, ax) for ax in fig.axes)
    #sharey="none": every panel its own, 0.11 * its pair's size
    fig = plots.stage2_lead_grid(data, sharey="none")
    for ax in fig.axes:
        assert ax.get_ylim() == pytest.approx((-0.11 * STAGE2_SIZES[ax.get_title()],
                                               0.11 * STAGE2_SIZES[ax.get_title()]))
    assert not fig.axes[0].get_shared_y_axes().joined(fig.axes[0], fig.axes[1])
    #limits given: one size, or (low, high), for every panel. And the time window
    assert {ax.get_ylim() for ax in plots.stage2_lead_grid(data, ylim=0.5).axes} == {(-0.5, 0.5)}
    assert {ax.get_ylim() for ax in plots.stage2_lead_grid(data, ylim=(-0.2, 0.4)).axes} == {(-0.2, 0.4)}
    short = plots.stage2_lead_grid(data, xlim=(-1, 8))
    assert {ax.get_xlim() for ax in short.axes} == {(-1, 8)}
    #the limits are read over what is shown: to 8 ms the largest is the 5 to 6 ms response, 0.08 * 12
    assert all(ax.get_ylim() == pytest.approx((-1.056, 1.056)) for ax in short.axes)
    with pytest.raises(ValueError, match="sharey"):
        plots.stage2_lead_grid(data, sharey="row")
    #a figure with nothing in the response window can't set a limit, and says so
    flat = data.assign(value_mV=np.where(data["time_ms"] > 2, 0.0, data["value_mV"]))
    with pytest.raises(ValueError, match="no response"):
        plots.stage2_lead_grid(flat)
    assert len(plt.get_fignums()) == 5


def test_stage2_lead_grid_limits_of_a_burst_pulse():
    #a pulse of a burst is cut where the next pulse comes (7.7 ms here), and its last samples already hold the start
    #of that pulse (50 mV from 6.8 ms on). They never set the limit: the last 1 ms of a waveform that stops inside
    #the response window is left out. What comes before it counts: 2 mV from 6.2 to 6.6 ms is the largest there
    data = stage2_table(WITHOUT_3, ("burstNoProbe_3",))
    data = data[data["time_ms"] <= 7.7].copy()
    data.loc[data["time_ms"].between(6.2, 6.6), "value_mV"] = 2.0
    data.loc[data["time_ms"] >= 6.8, "value_mV"] = 50.0
    fig = plots.stage2_lead_grid(data, xlim=(-1, 7.7))
    assert all(ax.get_ylim() == pytest.approx((-2.2, 2.2)) for ax in fig.axes)
    #without the 2 mV the largest left is each pair's own response at 5 to 6 ms, 0.08 * its size: 0.88 for c4-c2
    data.loc[data["time_ms"].between(6.2, 6.6), "value_mV"] = 0.0
    assert plots.stage2_lead_grid(data).axes[0].get_ylim() == pytest.approx((-0.968, 0.968))
    own = plots.stage2_lead_grid(data, sharey="none")
    assert {ax.get_title(): ax.get_ylim()[1] for ax in own.axes} == pytest.approx(
        {pair: 0.088 * STAGE2_SIZES[pair] for pair in WITHOUT_3})
    #next to a waveform that runs on (the last pulse of the burst), each is read by its own length: the long one's
    #response at 12 to 13 ms counts, 0.10 * 11, and the short one's end still does not
    long = stage2_table(WITHOUT_3, ("burstNoProbe_10",))
    both = plots.stage2_lead_grid(pd.concat([data, long], ignore_index=True))
    assert both.axes[0].get_ylim() == pytest.approx((-1.21, 1.21))


def test_stage2_lead_grid_fits_a_long_legend():
    #68 conditions on one pair: the legend takes as many columns as it needs to stay inside the figure, and the
    #figure grows wider for the extra columns, so the panels keep their room
    conditions = [f"probe_{k}" for k in range(1, 69)]
    data = pd.concat([stage2_wave("c5-c6", condition) for condition in conditions], ignore_index=True)
    fig = plots.stage2_lead_grid(data)
    fig.canvas.draw()
    legend = fig.legends[0]
    box = legend.get_window_extent()
    assert 0 <= box.y0 and box.y1 <= fig.bbox.height and box.x1 <= fig.bbox.width
    assert [entry.get_text() for entry in legend.get_texts()] == conditions
    assert len({round(entry.get_window_extent().x0) for entry in legend.get_texts()}) > 1 #more than one column
    assert fig.get_figwidth() > 3 * 2.4 + 1.6
    #ten conditions fit in one column, and the figure keeps its width
    ten = plots.stage2_lead_grid(data[data["condition"].isin(conditions[:10])])
    assert len({round(entry.get_window_extent().x0) for entry in ten.legends[0].get_texts()}) == 1
    assert ten.get_figwidth() == pytest.approx(3 * 2.4 + 1.6)


def test_stage2_lead_grid_a_line_per_condition():
    #three conditions: a line each in every panel, the same color for a condition everywhere, named in the legend
    conditions = ("single", "probe_1", "probe_2")
    data = pd.concat([stage2_wave(pair, condition, size=STAGE2_SIZES[pair] * (k + 1))
                      for pair in WITHOUT_3 for k, condition in enumerate(conditions)], ignore_index=True)
    fig = plots.stage2_lead_grid(data)
    for ax in fig.axes:
        lines = traces(ax)
        assert [line.get_label() for line in lines] == ["probe_1", "probe_2", "single"] #sorted: as they are named
        assert [line.get_color() for line in lines] == list(plots.CATEGORICAL[:3])
        first, second = ax.get_title().split("-")
        for line in lines: #each line is its own condition's waveform (the three differ in size)
            mine = data[(data["channel"] == f"lead1_{first}-lead1_{second}")
                        & (data["condition"] == line.get_label())]
            np.testing.assert_array_equal(line.get_ydata(), mine["value_mV"])
    #c4-c2 is the largest pair left (11), and probe_2 is three times it: 0.10 * 11 * 3 = 3.3, and 10% over
    assert fig.axes[0].get_ylim() == pytest.approx((-3.63, 3.63))
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["probe_1", "probe_2", "single"]
    assert said(fig) == ("s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. 3 conditions, recorded on lead 1, "
                         "the lead that stimulates")
    #the conditions asked for, in the order asked, with colors and labels given
    fig = plots.stage2_lead_grid(data, ["single", "probe_2"], colors={"single": "black"},
                                 labels={"probe_2": "second probe"})
    assert [line.get_label() for line in traces(fig.axes[0])] == ["single", "second probe"]
    assert traces(fig.axes[0])[0].get_color() == "black"
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["single", "second probe"]
    #only the single asked for: the limit is the single's, 0.10 * 11 and 10% over
    fig = plots.stage2_lead_grid(data, ["single"])
    assert fig.axes[0].get_ylim() == pytest.approx((-1.21, 1.21))
    with pytest.raises(ValueError, match="no rows for probe_9"):
        plots.stage2_lead_grid(data, ["single", "probe_9"])
    #a pair that lacks one of the conditions draws the ones it has
    part = data[~((data["channel"] == "lead1_c5-lead1_c6") & (data["condition"] == "probe_2"))]
    fig = plots.stage2_lead_grid(part)
    assert [line.get_label() for line in traces({ax.get_title(): ax for ax in fig.axes}["c5-c6"])] == ["probe_1",
                                                                                                      "single"]
    #the pulses of a burst go by their numbers (2 before 10), and more lines than there are fixed colors are drawn
    #light to dark in one hue, in that order
    burst = pd.concat([stage2_wave("c5-c6", f"burstNoProbe_{k}", size=k) for k in range(1, 11)],
                      ignore_index=True)
    fig = plots.stage2_lead_grid(burst)
    lines = traces(fig.axes[0])
    assert [line.get_label() for line in lines] == [f"burstNoProbe_{k}" for k in range(1, 11)]
    for k, line in enumerate(lines, start=1): #pulse k is k times the first
        np.testing.assert_array_equal(line.get_ydata(),
                                      burst.loc[burst["condition"] == f"burstNoProbe_{k}", "value_mV"])
    shades = [matplotlib.colors.to_rgb(line.get_color()) for line in lines]
    light = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in shades]
    assert len(set(shades)) == 10 and all(light[k] > light[k + 1] for k in range(9))
    #rest has no pulse: alone it is drawn with no mark, and with another condition it is refused
    rest = stage2_table(WITHOUT_3, ("rest",))
    fig = plots.stage2_lead_grid(rest)
    assert marks(fig.axes[0], "pulse") == [] and fig.get_supxlabel() == "time (ms)"
    #the title does not say that a contact stimulates, the whole waveform is shown (-2 to 48 ms made up here), and
    #with no pulse there is no response window: the limit is 10% over the largest value shown, 150
    assert said(fig) == ("s1 stage 2, dbs1_3, the run of contact 3 of lead 1: rest, with no stimulation, recorded "
                         "on lead 1")
    assert fig.axes[0].get_xlim() == pytest.approx((rest["time_ms"].min(), rest["time_ms"].max()))
    assert fig.axes[0].get_ylim() == pytest.approx((-165, 165))
    assert plots.stage2_lead_grid(rest, xlim=(10, 30)).axes[0].get_ylim() == pytest.approx((-0.11 * 11, 0.11 * 11))
    with pytest.raises(ValueError, match="rest has no pulse"):
        plots.stage2_lead_grid(pd.concat([rest, stage2_table(WITHOUT_3)]))


def test_stage2_lead_grid_a_pair_of_pulses():
    #not de-artifacted, a pair's waveform starts at its conditioning pulse and holds both: the test pulse is marked
    #at the gap its name gives, and its artifact (100 mV here) is left out of the limits
    raw = stage2_table(WITHOUT_3, ("pair_isi5",), branch="not_deartifacted", second_ms=5.0)
    fig = plots.stage2_lead_grid(raw)
    ax = fig.axes[0]
    assert [m.get_xdata()[0] for m in marks(ax, "pulse")] == [0.0, 5.0]
    #the response window runs from 3 ms after the first pulse to 20 ms after the last, the artifacts left out: the
    #bump at 12 to 13 ms is the largest there, 0.10 * 11 for c4-c2
    assert ax.get_ylim() == pytest.approx((-1.21, 1.21))
    assert fig.get_supxlabel() == "time after the conditioning pulse (ms)"
    #the window shown runs to 25 ms after the last pulse, and the limits stop 20 ms after it: 5 mV from 26 to 27
    #ms is on the figure and does not set them
    assert ax.get_xlim() == pytest.approx((-1, 30))
    late = raw.copy()
    late.loc[late["time_ms"].between(26, 27), "value_mV"] = 5.0
    assert plots.stage2_lead_grid(late).axes[0].get_ylim() == pytest.approx((-1.21, 1.21))
    short = plots.stage2_lead_grid(stage2_table(WITHOUT_3, ("pair_isi0dot3",), branch="not_deartifacted"))
    assert [m.get_xdata()[0] for m in marks(short.axes[0], "pulse")] == [0.0, 0.3]
    #de-artifacted, a pair's waveform is its test pulse's: one pulse, at time 0
    fig = plots.stage2_lead_grid(stage2_table(WITHOUT_3, ("pair_isi5",)))
    assert [m.get_xdata()[0] for m in marks(fig.axes[0], "pulse")] == [0.0]
    assert fig.get_supxlabel() == "time after the test pulse (ms)"
    #pairs of two gaps in one not de-artifacted figure: both test pulses are marked
    two = pd.concat([stage2_wave("c5-c6", "pair_isi5", branch="not_deartifacted", second_ms=5.0),
                     stage2_wave("c5-c6", "pair_isi8", branch="not_deartifacted", second_ms=8.0)])
    assert [m.get_xdata()[0] for m in marks(plots.stage2_lead_grid(two).axes[0], "pulse")] == [0.0, 5.0, 8.0]
    #each waveform is read around its own pulses. pair_isi12's test pulse is at 12 ms, where pair_isi5's response
    #is largest (12 to 13 ms, 0.10 * 2 for c5-c6): that response still sets the limit
    two = pd.concat([stage2_wave("c5-c6", "pair_isi5", branch="not_deartifacted", second_ms=5.0),
                     stage2_wave("c5-c6", "pair_isi12", branch="not_deartifacted", second_ms=12.0)])
    fig = plots.stage2_lead_grid(two)
    assert fig.axes[0].get_ylim() == pytest.approx((-0.22, 0.22))
    assert fig.axes[0].get_xlim() == pytest.approx((-1, 37)) #25 ms after the last pulse marked
    #a panel is marked with the pulses of its own waveforms: a single in one, a pair in the next
    sparse = pd.concat([stage2_wave("c5-c6", "single", branch="not_deartifacted"),
                        stage2_wave("c6-c7", "pair_isi5", branch="not_deartifacted", second_ms=5.0)])
    by_title = {ax.get_title(): ax for ax in plots.stage2_lead_grid(sparse).axes}
    assert [m.get_xdata()[0] for m in marks(by_title["c5-c6"], "pulse")] == [0.0]
    assert [m.get_xdata()[0] for m in marks(by_title["c6-c7"], "pulse")] == [0.0, 5.0]
    #a pair next to a single, de-artifacted: time 0 is each waveform's own pulse
    mixed = pd.concat([stage2_wave("c5-c6", "pair_isi5"), stage2_wave("c5-c6", "single")])
    assert plots.stage2_lead_grid(mixed).get_supxlabel() == "time after the pulse (ms)"


def test_stage2_lead_grid_says_what_it_shows():
    #the lead that records while the other stimulates, the other branch, a run with a name of its own
    other = stage2_table(lead="lead2")
    assert said(plots.stage2_lead_grid(other)) == (
        "s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. single, recorded on lead 2 while lead 1 stimulates")
    raw = stage2_table(WITHOUT_3, branch="not_deartifacted")
    assert said(plots.stage2_lead_grid(raw)) == (
        "s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. single, not de-artifacted, recorded on lead 1, the "
        "lead that stimulates")
    again = stage2_table(WITHOUT_3, stim="stim2_run9")
    assert said(plots.stage2_lead_grid(again)) == (
        "s1 stage 2, dbs1_3: contact 2 (run 9) of lead 1 stimulates. single, recorded on lead 1, the lead that "
        "stimulates")
    odd = stage2_table(WITHOUT_3, stim="second go") #a run named some other way is said as it is named
    assert said(plots.stage2_lead_grid(odd)).startswith("s1 stage 2, dbs1_3: second go of lead 1 stimulates.")
    #a table that doesn't say which lead stimulates
    bare = stage2_table(WITHOUT_3).drop(columns="stim_lead")
    assert said(plots.stage2_lead_grid(bare)) == "s1 stage 2, dbs1_3: contact 3 stimulates. single, recorded on lead 1"
    assert plots.stage2_lead_grid(bare, title="mine").get_suptitle() == "mine"
    blank = stage2_table(WITHOUT_3, stim_lead="")
    assert said(plots.stage2_lead_grid(blank)) == "s1 stage 2, dbs1_3: contact 3 stimulates. single, recorded on lead 1"
    padded = stage2_table(WITHOUT_3, stim_lead="lead1 ")
    assert said(plots.stage2_lead_grid(padded)) == (
        "s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. single, recorded on lead 1, the lead that stimulates")
    #a narrow figure's title is broken into lines that fit
    fig = plots.stage2_lead_grid(stage2_table(["c8-c567"]), panel_size=(1.6, 1.4))
    fig.canvas.draw()
    box = next(text for text in fig.texts if text.get_text() == fig.get_suptitle()).get_window_extent()
    assert "\n" in fig.get_suptitle() and 0 <= box.x0 and box.x1 <= fig.bbox.width
    fig = plots.stage2_lead_grid(stage2_table(WITHOUT_3), panel_size=(2.0, 1.0))
    assert fig.get_figheight() == pytest.approx(5 * 1.0 + 1.1)
    #a title is broken between words only, at any width: never inside "de-artifacted"
    for width in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4):
        fig = plots.stage2_lead_grid(raw, panel_size=(width, 1.2))
        assert said(fig) == ("s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. single, not de-artifacted, "
                             "recorded on lead 1, the lead that stimulates"), width


def test_stage2_lead_grid_keeps_its_title_clear_of_the_legend():
    #ten conditions on the lead that doesn't stimulate: the legend is beside the panels at the top, and the title,
    #centered on the figure, would run into it. It is centered on the panels, left of the legend
    conditions = [f"burstNoProbe_{k}" for k in range(1, 11)]
    data = stage2_table(conditions=conditions, lead="lead2", study_id="study0001")
    fig = plots.stage2_lead_grid(data)
    title, legend = title_box(fig), fig.legends[0].get_window_extent()
    assert said(fig) == ("study0001 stage 2, dbs1_3: contact 3 of lead 1 stimulates. 10 conditions, recorded on "
                         "lead 2 while lead 1 stimulates")
    assert not boxes_overlap(title, legend)
    assert 0 <= title.x0 and title.x1 <= legend.x0
    assert (title.x0 + title.x1) / 2 == pytest.approx(legend.x0 / 2, abs=1) #in the middle of the room left of it
    #a title too wide for that room is broken into lines that fit it
    fig = plots.stage2_lead_grid(data, title="a long title " * 12)
    title, legend = title_box(fig), fig.legends[0].get_window_extent()
    assert "\n" in fig.get_suptitle() and said(fig) == ("a long title " * 12).strip()
    assert 0 <= title.x0 and title.x1 <= legend.x0
    #wide letters after narrow ones: the lines are shortened until the widest fits
    fig = plots.stage2_lead_grid(data, title=("iiii " * 40 + "WWWW " * 40).strip())
    title, legend = title_box(fig), fig.legends[0].get_window_extent()
    assert said(fig) == ("iiii " * 40 + "WWWW " * 40).strip()
    assert 0 <= title.x0 and title.x1 <= legend.x0
    #a short title is clear of the legend where it is, and stays in the middle of the figure
    fig = plots.stage2_lead_grid(data, title="s1")
    box = title_box(fig)
    assert (box.x0 + box.x1) / 2 == pytest.approx(fig.bbox.width / 2, abs=1)
    #no legend (one condition): a title wider than the figure is still broken to fit the figure
    fig = plots.stage2_lead_grid(stage2_table(), title="a long title " * 25)
    box = title_box(fig)
    assert "\n" in fig.get_suptitle() and 0 <= box.x0 and box.x1 <= fig.bbox.width


def test_stage2_lead_grid_refuses(monkeypatch):
    data = stage2_table(WITHOUT_3)
    for column, other in (("study_id", "s2"), ("block", "dbs1_4"), ("stim", "stim4"), ("stim_lead", "lead2"),
                          ("output", "dbs_commonavg"), ("branch", "not_deartifacted")):
        with pytest.raises(ValueError, match=f"one {column}, and this table holds 2"):
            plots.stage2_lead_grid(pd.concat([data, data.assign(**{column: other})]))
    #both leads' channels: a figure is one lead
    with pytest.raises(ValueError, match="channels of 2 leads .lead1, lead2.: pick one"):
        plots.stage2_lead_grid(pd.concat([data, stage2_table(lead="lead2")]))
    #a channel that is not one of her 12 pairs has no place on the lead
    with pytest.raises(ValueError, match="lead1_c1 has no place"):
        plots.stage2_lead_grid(pd.concat([data, stage2_wave().assign(channel="lead1_c1")]))
    for column in ("study_id", "block", "stim", "output", "branch", "condition", "channel", "time_ms", "value_mV"):
        with pytest.raises(ValueError, match=f"no '{column}' column"):
            plots.stage2_lead_grid(data.drop(columns=column))
    with pytest.raises(ValueError, match="no rows"):
        plots.stage2_lead_grid(data.iloc[:0])
    with pytest.raises(ValueError, match="the rows have no study_id"):
        plots.stage2_lead_grid(data.assign(study_id=None))
    for column in ("study_id", "block", "stim", "output", "branch"): #blank, as a block file with no label gives
        for nothing in ("", "  "):
            with pytest.raises(ValueError, match=f"the rows have no {column}"):
                plots.stage2_lead_grid(data.assign(**{column: nothing}))
    #common-average rows, even under channel names that look bipolar
    with pytest.raises(ValueError, match="output dbs_bipolar.*dbs_commonavg"):
        plots.stage2_lead_grid(data.assign(output="dbs_commonavg"))
    with pytest.raises(ValueError, match="same time_ms more than once"): #the same rows twice
        plots.stage2_lead_grid(pd.concat([data, data]))
    with pytest.raises(ValueError, match="pair_isiX"): #a pair whose gap can't be read off its name
        plots.stage2_lead_grid(stage2_table(WITHOUT_3, ("pair_isiX",), branch="not_deartifacted"))
    assert plt.get_fignums() == [] #none left open by a refusal

    def broken(*args, **kwargs):
        raise RuntimeError("made up")

    before = dict(matplotlib.rcParams)
    with monkeypatch.context() as patch:
        patch.setattr(plots, "draw_waveforms", broken)
        with pytest.raises(RuntimeError, match="made up"):
            plots.stage2_lead_grid(data)
    assert plt.get_fignums() == []
    plots.stage2_lead_grid(data)
    assert dict(matplotlib.rcParams) == before #the caller's settings are as they were


#the heatmaps: a row of color per waveform, and the stage 2 lead laid out with one in every panel

def heat(ax):
    #the heatmap of a panel: the mesh, and its values as (rows, times) with the cells that hold no sample masked
    mesh, = [c for c in ax.collections if c.get_gid() == "heat"]
    return mesh, np.ma.masked_invalid(np.ma.asarray(mesh.get_array(), float))


def probes(pairs=("c5-c6",), numbers=(1, 2, 3), **kwargs):
    #probes on the pairs asked for: probe k is k times its pair's size, so every row of a heatmap is its own
    return pd.concat([stage2_wave(pair, f"probe_{k}", size=STAGE2_SIZES[pair] * k, **kwargs)
                      for pair in pairs for k in numbers], ignore_index=True)


def test_draw_heatmap_a_row_per_waveform():
    data = probes()
    ax = new_axes()
    mesh = plots.draw_heatmap(ax, data, xlim=(-1, 25), vlim=0.5)
    found, array = heat(ax)
    assert found is mesh
    #a row per condition in the order of the table, the first at the bottom, and a column per sample shown
    one = data[(data["condition"] == "probe_1") & data["time_ms"].between(-1, 25)]
    t = one["time_ms"].to_numpy()
    step = 1000 / FS
    assert array.shape == (3, len(t)) and not np.ma.getmaskarray(array).any()
    for row, k in enumerate((1, 2, 3)):
        mine = data[(data["condition"] == f"probe_{k}") & data["time_ms"].between(-1, 25)]
        np.testing.assert_array_equal(array[row], mine["value_mV"])
    corners = mesh.get_coordinates()
    assert corners.shape == (4, len(t) + 1, 2)
    np.testing.assert_allclose(corners[:, 0, 1], [-0.5, 0.5, 1.5, 2.5]) #row k is centered on y = k
    #a cell is centered on its sample: the first starts half a step before the first sample shown
    assert corners[0, 0, 0] == pytest.approx(t[0] - step / 2) and corners[0, -1, 0] == pytest.approx(t[-1] + step / 2)
    assert mesh.get_clim() == (-0.5, 0.5) and mesh.get_cmap().name == "RdBu_r"
    assert ax.get_xlim() == (-1, 25) and ax.get_ylim() == (-0.5, 2.5)
    assert [m.get_xdata()[0] for m in marks(ax, "pulse")] == [0.0]
    assert list(ax.get_yticks()) == [0, 1, 2]
    assert [label.get_text() for label in ax.get_yticklabels()] == ["probe_1", "probe_2", "probe_3"]
    assert ax.get_xlabel() == "time after the pulse (ms)"
    #the rows asked for, in the order asked, named as asked, with limits given as (low, high)
    ax = new_axes()
    mesh = plots.draw_heatmap(ax, data, order=["probe_3", "probe_1"], labels={"probe_3": "third"}, vlim=(-1, 2),
                              xlim=(-1, 25), xlabel=None)
    array = heat(ax)[1]
    np.testing.assert_array_equal(array[0], data[(data["condition"] == "probe_3")
                                                  & data["time_ms"].between(-1, 25)]["value_mV"])
    assert array.shape[0] == 2 and mesh.get_clim() == (-1, 2) and ax.get_xlabel() == ""
    assert [label.get_text() for label in ax.get_yticklabels()] == ["third", "probe_1"]
    #with no limits given they are the panel's own: 10% over the largest response, 0.10 * 2 * 3 for probe 3
    ax = new_axes()
    assert plots.draw_heatmap(ax, data).get_clim() == pytest.approx((-0.66, 0.66))


def test_draw_heatmap_rows_of_different_length_and_rows_with_no_waveform():
    #a pulse of a burst stops at 7.7 ms: its row is blank from there on, and blank is not zero
    data = probes()
    short = data[(data["condition"] != "probe_2") | (data["time_ms"] <= 7.7)]
    ax = new_axes()
    plots.draw_heatmap(ax, short, xlim=(-1, 25), vlim=1)
    array = heat(ax)[1]
    t = data[(data["condition"] == "probe_1") & data["time_ms"].between(-1, 25)]["time_ms"].to_numpy()
    blank = np.ma.getmaskarray(array)
    assert not blank[0].any() and not blank[2].any()
    np.testing.assert_array_equal(blank[1], t > 7.7)
    assert matplotlib.colors.to_hex(heat(ax)[0].get_cmap().get_bad()) == matplotlib.colors.to_hex(plots.NO_DATA_COLOR)
    #rows: every row of the panel, more than the table holds. probe_4 has no waveform and its row stays blank, so
    #the rows of two panels line up when one of them lacks a condition
    ax = new_axes()
    plots.draw_heatmap(ax, data, rows=["probe_1", "probe_2", "probe_3", "probe_4"], xlim=(-1, 25), vlim=1)
    array = heat(ax)[1]
    assert array.shape[0] == 4 and np.ma.getmaskarray(array)[3].all() and not np.ma.getmaskarray(array)[:3].any()
    assert [label.get_text() for label in ax.get_yticklabels()] == ["probe_1", "probe_2", "probe_3", "probe_4"]
    #many rows: at most 8 are named, evenly spread from the first
    many = probes(numbers=range(1, 20))
    ax = new_axes()
    plots.draw_heatmap(ax, many, labels={f"probe_{k}": str(k) for k in range(1, 20)}, vlim=1)
    assert [label.get_text() for label in ax.get_yticklabels()] == ["1", "4", "7", "10", "13", "16", "19"]
    assert list(ax.get_yticks()) == [0, 3, 6, 9, 12, 15, 18]


def test_draw_heatmap_marks_a_rows_own_pulse():
    #pairs that still hold both pulses: each row's second pulse is marked on that row only, at its gap
    two = pd.concat([stage2_wave("c5-c6", "pair_isi5", branch="not_deartifacted", second_ms=5.0),
                     stage2_wave("c5-c6", "pair_isi12", branch="not_deartifacted", second_ms=12.0)])
    ax = new_axes()
    plots.draw_heatmap(ax, two, xlim=(-1, 37), vlim=1, row_pulses_ms={"pair_isi5": 5.0, "pair_isi12": 12.0})
    drawn = {(m.get_xdata()[0], tuple(m.get_ydata())) for m in marks(ax, "row pulse")}
    assert drawn == {(5.0, (-0.5, 0.5)), (12.0, (0.5, 1.5))}
    assert [m.get_xdata()[0] for m in marks(ax, "pulse")] == [0.0]
    with pytest.raises(ValueError, match="pair_isi8"): #a pulse for a row that isn't drawn
        plots.draw_heatmap(ax, two, vlim=1, row_pulses_ms={"pair_isi8": 8.0})


def test_draw_heatmap_is_gray_to_the_edge_of_the_window_where_no_row_has_a_sample():
    #every row stops at 7.7 ms (the first pulses of a burst): from there to 25 ms the panel is gray, not white
    data = probes()
    short = data[data["time_ms"] <= 7.7]
    ax = new_axes()
    mesh = plots.draw_heatmap(ax, short, xlim=(-1, 25), vlim=1)
    array = heat(ax)[1]
    step = 1000 / FS
    corners = mesh.get_coordinates()
    assert corners[0, 0, 0] <= -1 and corners[0, -1, 0] >= 25
    assert corners[0, -1, 0] - 25 < step and -1 - corners[0, 0, 0] < step
    centers = (corners[0, :-1, 0] + corners[0, 1:, 0]) / 2
    np.testing.assert_array_equal(np.ma.getmaskarray(array), np.tile(centers > 7.7, (3, 1)))
    #the samples that are there sit in their own cells
    for row, k in enumerate((1, 2, 3)):
        mine = short[(short["condition"] == f"probe_{k}") & short["time_ms"].between(-1, 25)]
        np.testing.assert_array_equal(array[row].compressed(), mine["value_mV"])
    #and the same before the first sample: a window from -1.5 ms where the waveforms start at -1 ms
    late = data[data["time_ms"] >= -1]
    ax = new_axes()
    mesh = plots.draw_heatmap(ax, late, xlim=(-1.5, 25), vlim=1)
    assert mesh.get_coordinates()[0, 0, 0] <= -1.5
    assert np.ma.getmaskarray(heat(ax)[1])[:, 0].all()


def test_draw_heatmap_limits_leave_out_the_end_of_a_waveform_cut_inside_the_response_window():
    #a pulse of a burst stops at 7.7 ms, where the next pulse comes, and its last samples already swing. With the
    #limits left to it, the last 1 ms of such a row is left out: the largest left is 0.08 * 2 * 3 (probe 3, 5-6 ms)
    data = probes()
    short = data[data["time_ms"] <= 7.7].copy()
    short.loc[short["time_ms"] > 7.2, "value_mV"] = 1.5
    ax = new_axes()
    assert plots.draw_heatmap(ax, short, xlim=(-1, 25)).get_clim() == pytest.approx((-0.528, 0.528))
    #a row that runs past the window keeps its end: its swing at 7.5 ms counts
    swing = data.copy()
    swing.loc[swing["time_ms"].between(7.2, 7.7), "value_mV"] = 1.5
    ax = new_axes()
    assert plots.draw_heatmap(ax, swing, xlim=(-1, 25)).get_clim() == pytest.approx((-1.65, 1.65))


def test_draw_heatmap_orders_numbered_rows_by_their_numbers():
    #probe_10 comes after probe_2, whatever order the table has them in
    data = probes(numbers=(10, 2, 1))
    ax = new_axes()
    plots.draw_heatmap(ax, data, vlim=1)
    assert [label.get_text() for label in ax.get_yticklabels()] == ["probe_1", "probe_2", "probe_10"]
    np.testing.assert_array_equal(heat(ax)[1][2].compressed(),
                                  data[(data["condition"] == "probe_10") & data["time_ms"].between(*plots.XLIM_MS)]
                                  ["value_mV"])


def test_draw_heatmap_refuses():
    data = probes()
    ax = new_axes()
    #a row with twice the time step of the others sits on the grid but leaves every other cell empty: refused
    coarse = data[(data["condition"] != "probe_2") | (np.arange(len(data)) % 2 == 0)]
    with pytest.raises(ValueError, match=r"probe_2 is not on the time grid"):
        plots.draw_heatmap(ax, coarse, vlim=1)
    #rows that are not on one time grid can't share columns
    moved = data.assign(time_ms=np.where(data["condition"] == "probe_2", data["time_ms"] + 0.3 * 1000 / FS,
                                         data["time_ms"]))
    with pytest.raises(ValueError, match=r"probe_[12] is not on the time grid of probe_[12] \(a sample every 0.04"):
        plots.draw_heatmap(ax, moved, vlim=1)
    #one waveform by itself, sampled unevenly: every other sample a quarter of a step late
    one = data[data["condition"] == "probe_1"]
    uneven = one.assign(time_ms=one["time_ms"] + np.where(np.arange(len(one)) % 2, 0.25 * 1000 / FS, 0))
    with pytest.raises(ValueError, match=r"probe_1 is not on the time grid \(a sample every"):
        plots.draw_heatmap(ax, uneven, vlim=1)
    with pytest.raises(ValueError, match="no samples between 60 and 70 ms"):
        plots.draw_heatmap(ax, data, xlim=(60, 70), vlim=1)
    with pytest.raises(ValueError, match="ylim must be|vlim must be"):
        plots.draw_heatmap(ax, data, vlim=0)
    with pytest.raises(ValueError, match="asked for twice"):
        plots.draw_heatmap(ax, data, order=["probe_1", "probe_1"], vlim=1)
    with pytest.raises(ValueError, match="probe_9"): #a row to draw that the table doesn't hold
        plots.draw_heatmap(ax, data, order=["probe_9"], vlim=1)
    with pytest.raises(ValueError, match="probe_3.*not one of the rows"): #drawn, and not among the panel's rows
        plots.draw_heatmap(ax, data, rows=["probe_1", "probe_2"], vlim=1)
    with pytest.raises(ValueError, match="same time_ms more than once"): #a row that is two waveforms
        plots.draw_heatmap(ax, pd.concat([data, data]), vlim=1)
    assert list(ax.collections) == [] and list(ax.lines) == [] #nothing is drawn by a refusal


def test_stage2_lead_heatmap_lays_the_pairs_out_as_the_lead():
    #all 12 pairs of the lead that doesn't stimulate, three probes: a heatmap at each pair's place, a row per probe
    data = probes(tuple(STAGE2_PLACES), lead="lead2")
    fig = plots.stage2_lead_heatmap(data)
    panels = {ax.get_title(): ax for ax in fig.axes if ax.get_label() != "<colorbar>"}
    assert sorted(panels) == sorted(STAGE2_PLACES)
    for pair, where in STAGE2_PLACES.items():
        ax = panels[pair]
        assert place(ax) == (where, (5, 4))
        mesh, array = heat(ax)
        first, second = pair.split("-")
        for row, k in enumerate((1, 2, 3)): #probe 1 at the bottom
            mine = data[(data["channel"] == f"lead2_{first}-lead2_{second}") & (data["condition"] == f"probe_{k}")
                        & data["time_ms"].between(-1, 25)]
            np.testing.assert_array_equal(array[row], mine["value_mV"])
        #one color scale for the figure, 10% over the largest response: c1-c234 (12), probe 3, 0.10 * 12 * 3
        assert mesh.get_clim() == pytest.approx((-3.96, 3.96))
        assert ax.get_xlim() == pytest.approx((-1, 25))
        assert [m.get_xdata()[0] for m in marks(ax, "pulse")] == [0.0]
    #one color bar for the figure, in mV
    bars = [ax for ax in fig.axes if ax.get_label() == "<colorbar>"]
    assert len(bars) == 1 and bars[0].get_ylabel() == "mV"
    #the rows are named on the first panel of each row of the lead, by their numbers, and the title says which way up
    assert [label.get_text() for label in panels["c5-c6"].get_yticklabels()] == ["1", "2", "3"]
    assert panels["c5-c6"].yaxis.get_tick_params()["labelleft"]
    assert not panels["c6-c7"].yaxis.get_tick_params()["labelleft"]
    assert panels["c5-c6"].get_ylabel() == "dorsal ring" and panels["c6-c7"].get_ylabel() == ""
    assert panels["c1-c234"].xaxis.get_tick_params()["labelbottom"]
    assert not panels["c6-c7"].xaxis.get_tick_params()["labelbottom"]
    assert said(fig) == ("s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. 3 conditions, probe_1 at the bottom "
                         "to probe_3 at the top, recorded on lead 2 while lead 1 stimulates")
    assert fig.get_supxlabel() == "time after the pulse (ms)"
    #the lead that stimulates: seven pairs, three columns, the places kept
    fig = plots.stage2_lead_heatmap(probes(tuple(WITHOUT_3)))
    panels = {ax.get_title(): ax for ax in fig.axes if ax.get_label() != "<colorbar>"}
    assert sorted(panels) == sorted(WITHOUT_3)
    assert all(place(ax) == (STAGE2_PLACES[pair], (5, 3)) for pair, ax in panels.items())
    assert heat(panels["c4-c2"])[0].get_clim() == pytest.approx((-3.63, 3.63)) #c4-c2 (11), probe 3


def test_stage2_lead_heatmap_scales_and_rows():
    data = probes(tuple(WITHOUT_3))
    #share="none": each panel its own scale, 0.10 * its size * 3 and 10% over, and a color bar each
    fig = plots.stage2_lead_heatmap(data, share="none")
    panels = {ax.get_title(): ax for ax in fig.axes if ax.get_label() != "<colorbar>"}
    for pair, ax in panels.items():
        assert heat(ax)[0].get_clim() == pytest.approx((-0.33 * STAGE2_SIZES[pair], 0.33 * STAGE2_SIZES[pair]))
    assert len([ax for ax in fig.axes if ax.get_label() == "<colorbar>"]) == 7
    #limits given, and the window: the scale follows what is shown (to 8 ms the 5 to 6 ms response, 0.08 * 11 * 3)
    assert heat(plots.stage2_lead_heatmap(data, vlim=0.5).axes[0])[0].get_clim() == (-0.5, 0.5)
    assert heat(plots.stage2_lead_heatmap(data, vlim=(-0.2, 0.4)).axes[0])[0].get_clim() == (-0.2, 0.4)
    short = plots.stage2_lead_heatmap(data, xlim=(-1, 8))
    assert heat(short.axes[0])[0].get_clim() == pytest.approx((-2.904, 2.904))
    assert short.axes[0].get_xlim() == pytest.approx((-1, 8))
    #the conditions asked for, in the order asked (the first at the bottom). A name given is used, and a row with
    #none keeps its number
    fig = plots.stage2_lead_heatmap(data, ["probe_3", "probe_1"], labels={"probe_3": "last"})
    panels = {ax.get_title(): ax for ax in fig.axes if ax.get_label() != "<colorbar>"}
    assert [label.get_text() for label in panels["c8-c567"].get_yticklabels()] == ["last", "1"]
    assert said(fig).split(". ")[1].startswith("2 conditions, probe_3 at the bottom to probe_1 at the top")
    np.testing.assert_array_equal(heat(panels["c5-c6"])[1][0],
                                  data[(data["channel"] == "lead1_c5-lead1_c6") & (data["condition"] == "probe_3")
                                       & data["time_ms"].between(-1, 25)]["value_mV"])
    #a pair that lacks a condition keeps its row, blank, so the rows line up over the lead
    part = data[~((data["channel"] == "lead1_c5-lead1_c6") & (data["condition"] == "probe_2"))]
    fig = plots.stage2_lead_heatmap(part)
    panels = {ax.get_title(): ax for ax in fig.axes if ax.get_label() != "<colorbar>"}
    blank = np.ma.getmaskarray(heat(panels["c5-c6"])[1])
    assert blank.shape[0] == 3 and blank[1].all() and not blank[0].any() and not blank[2].any()
    assert not np.ma.getmaskarray(heat(panels["c6-c7"])[1]).any()
    #conditions of more than one kind are named in full
    mixed = pd.concat([stage2_wave("c5-c6", "single"), stage2_wave("c5-c6", "probe_2")], ignore_index=True)
    fig = plots.stage2_lead_heatmap(mixed)
    assert [label.get_text() for label in fig.axes[0].get_yticklabels()] == ["probe_2", "single"]
    #19 probes: the rows go by their numbers (2 before 10), and at most 8 are named
    fig = plots.stage2_lead_heatmap(probes(numbers=range(1, 20)))
    assert [label.get_text() for label in fig.axes[0].get_yticklabels()] == ["1", "4", "7", "10", "13", "16", "19"]
    array = heat(fig.axes[0])[1]
    assert array.shape[0] == 19 and float(np.abs(array[18]).max()) == pytest.approx(150.0) #the artifact, as stored


def test_stage2_lead_heatmap_pairs():
    #not de-artifacted, each row's test pulse is marked on its own row at the gap its name gives, and each waveform
    #is read around its own pulses for the scale: pair_isi5's response at 12 to 13 ms (0.10 * 2) sets it
    two = pd.concat([stage2_wave("c5-c6", "pair_isi5", branch="not_deartifacted", second_ms=5.0),
                     stage2_wave("c5-c6", "pair_isi12", branch="not_deartifacted", second_ms=12.0)])
    fig = plots.stage2_lead_heatmap(two)
    ax = fig.axes[0]
    assert {(m.get_xdata()[0], tuple(m.get_ydata())) for m in marks(ax, "row pulse")} == {(5.0, (-0.5, 0.5)),
                                                                                         (12.0, (0.5, 1.5))}
    assert [m.get_xdata()[0] for m in marks(ax, "pulse")] == [0.0]
    assert heat(ax)[0].get_clim() == pytest.approx((-0.22, 0.22))
    assert ax.get_xlim() == pytest.approx((-1, 37))
    assert [label.get_text() for label in ax.get_yticklabels()] == ["5", "12"]
    assert fig.get_supxlabel() == "time after the conditioning pulse (ms)"
    assert said(fig) == ("s1 stage 2, dbs1_3: contact 3 of lead 1 stimulates. 2 conditions, pair_isi5 at the bottom "
                         "to pair_isi12 at the top, not de-artifacted, recorded on lead 1, the lead that stimulates")
    #de-artifacted, a pair's waveform is its test pulse's: one pulse at time 0 and no mark of a row's own
    clean = pd.concat([stage2_wave("c5-c6", "pair_isi0dot3"), stage2_wave("c5-c6", "pair_isi5")])
    fig = plots.stage2_lead_heatmap(clean)
    assert marks(fig.axes[0], "row pulse") == []
    assert [label.get_text() for label in fig.axes[0].get_yticklabels()] == ["0.3", "5"]
    assert fig.get_supxlabel() == "time after the test pulse (ms)"


@pytest.mark.parametrize("branch", ["not_deartifacted", "deartifacted"])
def test_stage2_lead_heatmap_every_cell_is_its_sample(branch):
    #every pair of the lead, three gaps each, made different per pair and gap: each row of each panel equals its
    #own waveform sample for sample over the window, and nothing else is in the panel
    gaps = {"pair_isi0dot3": 0.3, "pair_isi5": 5.0, "pair_isi12": 12.0}
    raw = branch == "not_deartifacted"
    data = pd.concat([stage2_wave(pair, name, size=STAGE2_SIZES[pair] * (k + 1), branch=branch,
                                  second_ms=gap if raw else None)
                      for pair in STAGE2_PLACES for k, (name, gap) in enumerate(gaps.items())], ignore_index=True)
    fig = plots.stage2_lead_heatmap(data)
    low, high = (-1.0, 12.0 + 25.0) if raw else (-1.0, 25.0)
    drawn = 0
    for ax in fig.axes:
        found = [c for c in ax.collections if c.get_gid() == "heat"]
        if not found:
            continue #a color bar
        array = heat(ax)[1]
        for row, name in enumerate(gaps):
            mine = data[(data["channel"].map(plots.pair_name) == ax.get_title()) & (data["condition"] == name)
                        & data["time_ms"].between(low, high)]
            np.testing.assert_array_equal(array[row].compressed(), mine["value_mV"])
            drawn += 1
    assert drawn == len(STAGE2_PLACES) * len(gaps)


def test_stage2_lead_heatmap_refuses(monkeypatch):
    data = probes(tuple(WITHOUT_3))
    for column, other in (("study_id", "s2"), ("block", "dbs1_4"), ("stim", "stim4"), ("branch", "not_deartifacted")):
        with pytest.raises(ValueError, match=f"one {column}, and this table holds 2"):
            plots.stage2_lead_heatmap(pd.concat([data, data.assign(**{column: other})]))
    with pytest.raises(ValueError, match="channels of 2 leads"):
        plots.stage2_lead_heatmap(pd.concat([data, probes(lead="lead2")]))
    with pytest.raises(ValueError, match="rest has no pulse"):
        plots.stage2_lead_heatmap(stage2_table(WITHOUT_3, ("rest",)))
    with pytest.raises(ValueError, match="share must be 'all' or 'none'"):
        plots.stage2_lead_heatmap(data, share="row")
    with pytest.raises(ValueError, match="no rows for probe_9"):
        plots.stage2_lead_heatmap(data, ["probe_1", "probe_9"])
    with pytest.raises(ValueError, match="no 'value_mV' column"):
        plots.stage2_lead_heatmap(data.drop(columns="value_mV"))
    moved = data.assign(time_ms=np.where(data["condition"] == "probe_2", data["time_ms"] + 0.3 * 1000 / FS,
                                         data["time_ms"]))
    with pytest.raises(ValueError, match="not on the time grid"):
        plots.stage2_lead_heatmap(moved)
    assert plt.get_fignums() == [] #none left open by a refusal

    def broken(*args, **kwargs):
        raise RuntimeError("made up")

    before = dict(matplotlib.rcParams)
    with monkeypatch.context() as patch:
        patch.setattr(plots, "draw_heatmap", broken)
        with pytest.raises(RuntimeError, match="made up"):
            plots.stage2_lead_heatmap(data)
    assert plt.get_fignums() == []
    plots.stage2_lead_heatmap(data)
    assert dict(matplotlib.rcParams) == before #the caller's settings are as they were


#stage 2 measures by pair gap

GAP_NAMES = ("pair_isi0dot3", "pair_isi5", "pair_isi10")


def gap_value(patient, contact, channel, gap):
    #a value that says where it is: tens the patient, units the contact, tenths the channel, hundredths the gap
    return (patient + 1) * 10 + contact + channel / 10 + gap / 100


GAP_RUNS = {"s1": ("stim2", "stim3"), "s2": ("stim2", "stim3_run9")}


def gap_measures(runs=None, gaps=GAP_NAMES, channels=("lead1_c5-lead1_c6", "lead1_c6-lead1_c7"), **labels):
    #one row per (patient, run, channel, gap) of a stage 2 measure table, de-artifacted, lead 1 recording and
    #stimulating. runs: {patient: its runs} (default GAP_RUNS)
    runs = GAP_RUNS if runs is None else runs
    rows = []
    for p, (study, stims) in enumerate(runs.items()):
        for stim in stims:
            contact = int(stim[4]) if stim[4:5].isdigit() else 0
            for c, channel in enumerate(channels):
                for g, gap in enumerate(gaps):
                    rows.append({"study_id": study, "block": "dbs1", "retake": None, "stim": stim,
                                 "stim_lead": "lead1", "lead": "lead1", "target": "stn", "stimulating": True,
                                 "branch": "deartifacted", "condition": gap, "channel": channel,
                                 "rms": gap_value(p, contact, c, g)})
    return pd.DataFrame(rows).assign(**labels)


def test_stage2_gap_measure_grid_a_panel_per_contact_and_pair_a_line_per_patient():
    data = gap_measures()
    #s2 has no value at 10 ms on contact 3, c5-c6 (the pair's response ends before 20 ms)
    gone = (data["study_id"] == "s2") & (data["stim"] == "stim3_run9") & (data["condition"] == "pair_isi10") \
        & (data["channel"] == "lead1_c5-lead1_c6")
    data.loc[gone, "rms"] = np.nan
    fig = plots.stage2_gap_measure_grid(data)
    axes = [ax for ax in fig.axes if ax.get_lines()]
    assert len(axes) == 4 #contacts 2 and 3 by c5-c6 and c6-c7: stim3_run9 is contact 3
    grid = {(ax.get_ylabel().split("\n")[0], ax.get_title() or None): ax for ax in axes}
    assert [ax.get_title() for ax in axes] == ["c5-c6", "c6-c7", "", ""]
    assert [ax.get_ylabel().split("\n")[0] for ax in axes] == ["stim contact 2", "", "stim contact 3", ""]
    lowest = axes[2]
    lines = {line.get_label(): line for line in lowest.get_lines() if line.get_gid() == "patient"}
    np.testing.assert_allclose(lines["s1"].get_ydata(), [10 + 3 + 0, 10 + 3 + 0.01, 10 + 3 + 0.02])
    np.testing.assert_allclose(lines["s2"].get_ydata(), [20 + 3 + 0, 20 + 3 + 0.01, np.nan])
    mean, = [line for line in lowest.get_lines() if line.get_gid() == "mean"]
    np.testing.assert_allclose(mean.get_ydata(), [18.0, 18.01, 13.02]) #at 10 ms only s1 has a value
    assert [t.get_text() for t in lowest.texts if t.get_gid() == "count"] == ["1"]
    assert [label.get_text() for label in lowest.get_xticklabels()] == ["0.3", "5", "10"]
    assert "evenly spaced" in fig.get_supxlabel()
    #every panel: each patient's line is its own values at that contact and channel, at x 0, 1, 2
    for ax, (contact, c) in zip(axes, [(2, 0), (2, 1), (3, 0), (3, 1)]):
        for line in ax.get_lines():
            if line.get_gid() != "patient":
                continue
            p = int(line.get_label()[1]) - 1
            want = [gap_value(p, contact, c, g) for g in range(3)]
            if (line.get_label(), contact, c) == ("s2", 3, 0):
                want[2] = np.nan
            np.testing.assert_allclose(line.get_ydata(), want)
            np.testing.assert_array_equal(line.get_xdata(), [0, 1, 2])
    #another measure column is drawn, not rms
    other = data.assign(freq=data["rms"] * 2)
    freq = plots.stage2_gap_measure_grid(other, "freq")
    line = next(line for line in freq.axes[0].get_lines() if line.get_label() == "s1")
    np.testing.assert_allclose(line.get_ydata(), [2 * gap_value(0, 2, 0, g) for g in range(3)])
    title = said(fig)
    assert title.startswith("stage 2 rms by pair gap") and "2 patients" in title and "lead 1" in title
    assert len(grid) == 4


def test_stage2_gap_measure_grid_names_at_most_seven_gaps():
    gaps = [f"pair_isi{k}" for k in range(1, 13)]
    fig = plots.stage2_gap_measure_grid(gap_measures(gaps=gaps), gaps=gaps)
    ax = [ax for ax in fig.axes if ax.get_lines()][-1] #the bottom row: it names the gaps
    labels = [label.get_text() for label in ax.get_xticklabels()]
    assert len(labels) == 12 and labels == ["1", "", "3", "", "5", "", "7", "", "9", "", "11", ""]
    #the gaps go by their size, whatever order the table has them in
    shuffled = gap_measures(gaps=("pair_isi10", "pair_isi0dot3", "pair_isi5"))
    for fig in (plots.stage2_gap_measure_grid(shuffled),
                plots.stage2_gap_measure_grid(shuffled, gaps=["pair_isi10", "pair_isi5", "pair_isi0dot3"])):
        ax = [ax for ax in fig.axes if ax.get_lines()][-1] #the bottom row: it names the gaps
        assert [label.get_text() for label in ax.get_xticklabels()] == ["0.3", "5", "10"]
        line = next(line for line in ax.get_lines() if line.get_label() == "s1")
        #in shuffled, pair_isi10 is gap index 0, pair_isi0dot3 is 1 and pair_isi5 is 2
        np.testing.assert_allclose(line.get_ydata(), [gap_value(0, 3, 1, g) for g in (1, 2, 0)])


def test_stage2_gap_measure_grid_refuses():
    plt.close("all")
    with pytest.raises(ValueError, match="probe_1 is not a pair"):
        plots.stage2_gap_measure_grid(gap_measures(gaps=("pair_isi5", "probe_1")))
    #two runs of one contact for one patient: which to draw is a choice
    with pytest.raises(ValueError, match=r"s2 contact 3 has 2 runs \(stim3, stim3_run9\)"):
        plots.stage2_gap_measure_grid(gap_measures(runs={"s1": ("stim3",), "s2": ("stim3", "stim3_run9")}))
    #two blocks of one contact, whatever the run names
    takes = pd.concat([gap_measures(runs={"s1": ("stim3",)}, block="dbs2_3"),
                       gap_measures(runs={"s1": ("stim3",)}, block="dbs2_3_2")])
    with pytest.raises(ValueError, match=r"s1 contact 3 has 2 runs \(stim3 of dbs2_3, stim3 of dbs2_3_2\)"):
        plots.stage2_gap_measure_grid(takes)
    #the second take only at a gap that isn't drawn: still refused
    late = takes[(takes["block"] == "dbs2_3") | (takes["condition"] == "pair_isi10")]
    with pytest.raises(ValueError, match="has 2 runs"):
        plots.stage2_gap_measure_grid(late, gaps=["pair_isi0dot3"])
    with pytest.raises(ValueError, match="the rows have no stim lead"):
        plots.stage2_gap_measure_grid(gap_measures(stim_lead=None))
    with pytest.raises(ValueError, match="the rows have no stimulating"):
        plots.stage2_gap_measure_grid(gap_measures(stimulating=np.nan))
    two = pd.concat([gap_measures(), gap_measures(lead="lead2")])
    with pytest.raises(ValueError, match="one lead"):
        plots.stage2_gap_measure_grid(two)
    with pytest.raises(ValueError, match="one branch"):
        plots.stage2_gap_measure_grid(pd.concat([gap_measures(), gap_measures(branch="not_deartifacted")]))
    with pytest.raises(ValueError, match="no rows for pair_isi7"):
        plots.stage2_gap_measure_grid(gap_measures(), gaps=["pair_isi5", "pair_isi7"])
    with pytest.raises(ValueError, match="not a run name"):
        plots.stage2_gap_measure_grid(gap_measures(runs={"s1": ("stimX",)}))
    assert plt.get_fignums() == []


def test_stage2_gap_measure_grid_writes_a_count_where_it_changes():
    #28 gaps leave no room for a count under each: one is written where the count changes from the gap before,
    #back to everyone too. s2 lacks 5 and 10 ms, so counts 2 1 1 2 are written as 1 at 5 ms and 2 at 12.04 ms
    gaps = ("pair_isi0dot3", "pair_isi5", "pair_isi10", "pair_isi12dot04")
    data = gap_measures(runs={"s1": ("stim3",), "s2": ("stim3",)}, gaps=gaps, channels=("lead1_c5-lead1_c6",))
    data.loc[(data["study_id"] == "s2") & data["condition"].isin(["pair_isi5", "pair_isi10"]), "rms"] = np.nan
    fig = plots.stage2_gap_measure_grid(data)
    ax, = [ax for ax in fig.axes if ax.get_lines()]
    written = [(t.get_text(), t.xy[0]) for t in ax.texts if t.get_gid() == "count"]
    assert written == [("1", 1), ("2", 3)]
    #a panel that starts short writes its count at the first gap
    data.loc[(data["study_id"] == "s2") & (data["condition"] == "pair_isi0dot3"), "rms"] = np.nan
    fig = plots.stage2_gap_measure_grid(data)
    ax, = [ax for ax in fig.axes if ax.get_lines()]
    assert [(t.get_text(), t.xy[0]) for t in ax.texts if t.get_gid() == "count"] == [("1", 0), ("2", 3)]
    #counts in neighboring columns are written at two heights, so they never run together
    data = gap_measures(runs={"s1": ("stim3",), "s2": ("stim3",), "s3": ("stim3",)}, gaps=gaps,
                        channels=("lead1_c5-lead1_c6",))
    data.loc[(data["study_id"] == "s3") & (data["condition"] == "pair_isi0dot3"), "rms"] = np.nan
    data.loc[(data["study_id"] != "s1") & (data["condition"] == "pair_isi5"), "rms"] = np.nan
    fig = plots.stage2_gap_measure_grid(data)
    ax, = [ax for ax in fig.axes if ax.get_lines()]
    notes = [t for t in ax.texts if t.get_gid() == "count"]
    assert [(t.get_text(), t.xy[0]) for t in notes] == [("2", 0), ("1", 1), ("3", 2)]
    heights = [t.xyann[1] for t in notes]
    assert heights[0] != heights[1] and heights[1] != heights[2] and heights[0] == heights[2]
    fig.draw_without_rendering()
    boxes = [t.get_window_extent() for t in notes]
    assert not any(a.overlaps(b) for k, a in enumerate(boxes) for b in boxes[k + 1:])
