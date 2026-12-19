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
    assert second_line("burstlf_5", 20) == ["both leads fire"]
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
