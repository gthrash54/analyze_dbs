import numpy as np
import pandas as pd
import pytest

FS = 48828.125
from scipy.signal import butter, filtfilt

import analyze_dbs.erna as erna_module
from analyze_dbs.erna import (UnmeasurableWaveform, _fixed_slots, coastline_index, erna_measures, erna_rms, filtered_erna_window, find_extrema,
                              lowpass_600, time_axis_ms, truncate_extrema, wave_parameters, zscore_baselines,
                              apply_zscore, select_erna_signals, ERNA_PAIRS)

N = 2295 #a full stage 1 post-processed waveform at 48.8 kHz


def decaying_sine(times, hz=300):
    """A made-up ERNA: nothing before time 0, then a sine at hz that dies away."""
    return np.where(times > 0, np.exp(-times/8) * np.sin(2*np.pi*hz*times/1000), 0.0)


#time_axis_ms

def test_time_axis_stage1_zero_is_sample_98():
    times = time_axis_ms(N, FS)
    assert round(0.002*FS) == 98
    assert times[98] == 0.0 #exactly, not nearly
    assert len(times) == N
    assert np.allclose(np.diff(times), 1000/FS) #one sample period between neighbours
    #the start is 98 samples before time 0, which is 2.007 ms, not 2
    assert times[0] == pytest.approx(-98/FS*1000)


def test_time_axis_stage2_starts_at_minus_1ms():
    #at a sampling rate where 1 ms is a whole number of samples, the first sample is exactly -1 ms
    times = time_axis_ms(500, 25000, t0_ms=-1.0)
    assert times[0] == -1.0
    assert times[25] == 0.0


def test_time_axis_rounds_a_half_sample_up_like_matlab():
    #1 ms at 2.5 kHz is 2.5 samples: MATLAB's round gives 3, Python's own round would give 2
    times = time_axis_ms(20, 2500, t0_ms=-1.0)
    assert times[3] == 0.0


def test_time_axis_can_start_at_zero():
    times = time_axis_ms(10, 1000, t0_ms=0)
    assert times[0] == 0.0
    assert times[-1] == 9.0


def test_time_axis_refuses_a_start_after_zero():
    with pytest.raises(ValueError, match="at or before time 0"):
        time_axis_ms(N, FS, t0_ms=2.0)


#lowpass_600

def test_lowpass_600_matches_filtfilt_with_padlen_12():
    rng = np.random.default_rng(0)
    segment = rng.standard_normal(830)
    b, a = butter(4, 600, "lowpass", fs=FS)
    assert np.array_equal(lowpass_600(segment, FS), filtfilt(b, a, segment, padlen=12))
    #scipy's own default padding (15) gives something else, which is why padlen is set
    assert not np.allclose(lowpass_600(segment, FS), filtfilt(b, a, segment))


def test_lowpass_600_passes_slow_and_blocks_fast():
    t = np.arange(4000)/FS
    middle = slice(1000, 3000) #away from the edge effects
    slow = np.sin(2*np.pi*100*t)
    fast = np.sin(2*np.pi*3000*t)
    assert np.allclose(lowpass_600(slow, FS)[middle], slow[middle], atol=1e-3)
    assert np.max(np.abs(lowpass_600(fast, FS)[middle])) < 1e-3


#filtered_erna_window

def test_window_edges_are_inclusive():
    #2 kHz, so the samples sit exactly on half ms: the ones at 3 and at 20 both have to be kept
    times = time_axis_ms(120, 2000, t0_ms=-2.0)
    signal = np.arange(120.0)
    window_times, filtered = filtered_erna_window(signal, times, 2000, t1=3, t2=20)
    assert window_times[0] == 3.0
    assert window_times[-1] == 20.0
    assert len(window_times) == 35 #3, 3.5, ... 20
    assert len(filtered) == 35


def test_window_stage1_is_830_samples_cut_then_filtered():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    window_times, filtered = filtered_erna_window(signal, times, FS)
    assert len(window_times) == 830
    assert window_times[0] >= 3 and window_times[0] - 1000/FS < 3 #the first sample at or after 3 ms
    assert window_times[-1] <= 20 and window_times[-1] + 1000/FS > 20 #the last sample at or before 20 ms
    #cut first, then filter (Sarah's order): the same as filtering the cut piece
    cut = signal[(times >= 3) & (times <= 20)]
    assert np.array_equal(filtered, lowpass_600(cut, FS))
    #and not the same as filtering the whole waveform and cutting after
    filter_first = lowpass_600(signal, FS)[(times >= 3) & (times <= 20)]
    assert not np.allclose(filtered, filter_first)


def test_window_custom_edges():
    times = time_axis_ms(N, FS)
    window_times, filtered = filtered_erna_window(decaying_sine(times), times, FS, t1=5, t2=10)
    #exactly the samples from 5 to 10 ms, no fewer
    assert np.array_equal(window_times, times[(times >= 5) & (times <= 10)])
    assert window_times[0] - 1000/FS < 5 and window_times[-1] + 1000/FS > 10
    assert len(filtered) == len(window_times)


def test_window_refuses_a_signal_that_stops_early():
    #like a burst_1..9 average: it ends at about 7.6 ms, so it never reaches 20 ms
    times = time_axis_ms(470, FS)
    with pytest.raises(ValueError, match="too short for the 3 to 20 ms window"):
        filtered_erna_window(np.zeros(470), times, FS)


def test_window_refuses_a_signal_that_starts_late():
    times = time_axis_ms(N, FS)
    late = times > 5
    with pytest.raises(ValueError, match="too short"):
        filtered_erna_window(np.zeros(N)[late], times[late], FS)


def test_window_accepts_a_signal_ending_on_the_last_window_sample():
    #cut right after the last sample inside 20 ms: the whole window is still there
    times = time_axis_ms(N, FS)
    keep = times <= 20
    window_times, _ = filtered_erna_window(np.zeros(N)[keep], times[keep], FS)
    assert len(window_times) == 830


def test_window_refuses_one_sample_short():
    times = time_axis_ms(N, FS)
    keep = times <= 20 - 1000/FS #the last window sample is missing
    with pytest.raises(ValueError, match="too short"):
        filtered_erna_window(np.zeros(N)[keep], times[keep], FS)


def test_window_refuses_mismatched_lengths():
    times = time_axis_ms(N, FS)
    with pytest.raises(ValueError, match="2294 samples but times has 2295"):
        filtered_erna_window(np.zeros(N - 1), times, FS)


def test_window_refuses_too_few_samples_to_filter():
    times = time_axis_ms(N, FS)
    with pytest.raises(ValueError, match="needs more than 12"):
        filtered_erna_window(np.zeros(N), times, FS, t1=3, t2=3.2) #about 10 samples


def test_window_needs_13_samples_and_refuses_12():
    #2 kHz, samples on the half ms: 3 to 9 ms holds 13 samples, 3 to 8.5 ms holds 12
    times = time_axis_ms(120, 2000)
    window_times, _ = filtered_erna_window(np.zeros(120), times, 2000, t1=3, t2=9)
    assert len(window_times) == 13
    with pytest.raises(ValueError, match="holds 12 samples"):
        filtered_erna_window(np.zeros(120), times, 2000, t1=3, t2=8.5)


def test_window_refuses_a_2d_signal():
    times = time_axis_ms(N, FS)
    with pytest.raises(ValueError, match="1-D"):
        filtered_erna_window(np.zeros((N, 14)), times, FS)


def test_window_refuses_times_with_a_gap_or_nan():
    times = time_axis_ms(N, FS)
    gap = np.delete(times, 500) #one sample missing in the middle
    with pytest.raises(ValueError, match="step evenly"):
        filtered_erna_window(np.zeros(N - 1), gap, FS)
    bad = times.copy()
    bad[500] = np.nan
    with pytest.raises(ValueError, match="step evenly"):
        filtered_erna_window(np.zeros(N), bad, FS)


def test_window_refuses_times_made_with_another_fs():
    times = time_axis_ms(N, 25000) #axis from one rate, filter told another
    with pytest.raises(ValueError, match="step evenly"):
        filtered_erna_window(np.zeros(N), times, FS)


def test_window_refuses_nan_in_the_signal_inside_the_window():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    signal[np.argmin(np.abs(times - 10))] = np.nan #one bad sample at 10 ms
    with pytest.raises(ValueError, match="NaN or infinite"):
        filtered_erna_window(signal, times, FS)
    with pytest.raises(ValueError, match="NaN or infinite"):
        erna_rms(signal, times, FS)
    #a bad sample outside the window doesn't matter
    signal = decaying_sine(times)
    signal[-1] = np.nan #at 45 ms
    filtered_erna_window(signal, times, FS)


def test_window_accepts_float32_times():
    times = time_axis_ms(N, FS).astype(np.float32) #rounder numbers, same axis
    window_times, _ = filtered_erna_window(np.zeros(N), times, FS)
    assert len(window_times) == 830


def test_window_refuses_reversed_edges():
    times = time_axis_ms(N, FS)
    with pytest.raises(ValueError, match="has to be before"):
        filtered_erna_window(np.zeros(N), times, FS, t1=20, t2=3)


def test_window_missing_edge_sample_is_caught_despite_rounding():
    #5 kHz, samples every 0.2 ms starting at 0.3: the one at 0.1 ms is missing. 0.1 + 0.2 comes out a hair above 0.3
    #in floating point, which let this through before the check got its sliver of tolerance
    times = 0.3 + np.arange(200)/5000*1000
    with pytest.raises(ValueError, match="too short"):
        filtered_erna_window(np.zeros(200), times, 5000, t1=0.1, t2=20)


def test_window_refuses_an_empty_signal():
    with pytest.raises(ValueError, match="is empty"):
        filtered_erna_window(np.array([]), np.array([]), FS)


#erna_rms

def test_rms_matches_an_independent_calculation():
    times = time_axis_ms(N, FS)
    signal = np.sin(2*np.pi*300*times/1000) #a steady 300 Hz sine
    #worked out separately on the same cut, filtered samples
    cut = signal[(times >= 3) & (times <= 20)]
    b, a = butter(4, 600, "lowpass", fs=FS)
    expected = np.sqrt(np.mean(filtfilt(b, a, cut, padlen=12)**2))
    assert erna_rms(signal, times, FS) == pytest.approx(expected, rel=1e-12)
    #close to a sine's 1/sqrt(2), but not exactly: the filter trims 300 Hz a little and the cut isn't whole cycles
    assert erna_rms(signal, times, FS) == pytest.approx(1/np.sqrt(2), rel=0.05)


def test_rms_scales_with_the_signal_and_is_zero_for_a_flat_one():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    assert erna_rms(3*signal, times, FS) == pytest.approx(3*erna_rms(signal, times, FS))
    assert erna_rms(np.zeros(N), times, FS) == 0.0


def test_rms_stage2_axis_measures_the_same_window():
    #the same samples described with a stage 2 style axis (starting at -1 ms) give the same answer as slicing by hand
    fs = 25000
    times = time_axis_ms(1500, fs, t0_ms=-1.0)
    signal = decaying_sine(times)
    cut = signal[(times >= 3) & (times <= 20)]
    assert erna_rms(signal, times, fs) == pytest.approx(np.sqrt(np.mean(lowpass_600(cut, fs)**2)))


#find_extrema

def ramp_with(n, spikes):
    """A gently rising line, n samples long, with single-sample spikes at the given positions ({position: value}).
    The slope is there so nothing is flat: find_extrema refuses flat tops and flat bottoms."""
    signal = np.linspace(0, 0.001, n)
    for position, value in spikes.items():
        signal[position] = value
    return signal


def test_extrema_of_a_decaying_sine_alternate_in_time_order():
    times = time_axis_ms(N, FS)
    window_times, filtered = filtered_erna_window(decaying_sine(times), times, FS)
    ext_times, ext_values, ext_kinds = find_extrema(window_times, filtered, FS)
    #300 Hz from 3 to 20 ms: 5 peaks and 5 troughs, strictly taking turns, peak first
    assert list(ext_kinds) == ["peak", "trough"]*5
    assert np.all(np.diff(ext_times) > 0) #in time order
    assert np.allclose(ext_times, [4.14, 5.80, 7.48, 9.13, 10.79, 12.47, 14.13, 15.79, 17.47, 19.15], atol=0.01)
    #each value stayed with its own time and kind: peaks above zero, troughs below, and the wave dies away
    assert np.all(ext_values[ext_kinds == "peak"] > 0)
    assert np.all(ext_values[ext_kinds == "trough"] < 0)
    assert np.all(np.diff(np.abs(ext_values)) < 0)
    #and each value is the signal at that time
    for when, value in zip(ext_times, ext_values):
        assert value == filtered[window_times == when][0]


def test_extrema_values_are_read_at_their_own_positions():
    #hand-made: a peak at position 2, a trough at 5, a peak at 8
    filtered = np.array([0, 1, 4, 1, 0, -3, 0, 1, 2, 1, 0.0])
    times = np.arange(11)*10.0
    ext_times, ext_values, ext_kinds = find_extrema(times, filtered, 600) #fs 600: the distance is 2 samples
    assert list(ext_times) == [20, 50, 80]
    assert list(ext_values) == [4, -3, 2]
    assert list(ext_kinds) == ["peak", "trough", "peak"]


def test_extrema_a_trough_above_zero_is_still_a_trough():
    #the whole wave rides above zero, so the sign of the value can't say what it is
    filtered = np.array([5, 9, 6, 8, 5.0])
    ext_times, ext_values, ext_kinds = find_extrema(np.arange(5.0), filtered, 600)
    assert list(ext_values) == [9, 6, 8]
    assert list(ext_kinds) == ["peak", "trough", "peak"]


def test_extrema_81_apart_loses_the_smaller_peak_82_keeps_both():
    #Sarah's MinPeakDistance=81 keeps peaks MORE than 81 samples apart
    filtered = ramp_with(400, {100: 5, 181: 3}) #exactly 81 apart
    _, values, kinds = find_extrema(np.arange(400.0), filtered, FS)
    assert list(values[kinds == "peak"]) == [5] #the taller one stays
    filtered = ramp_with(400, {100: 5, 182: 3}) #82 apart
    _, values, kinds = find_extrema(np.arange(400.0), filtered, FS)
    assert list(values[kinds == "peak"]) == [5, 3]


def test_extrema_distance_follows_fs():
    #at 25 kHz the distance is round(25000/600) = 42 samples: 42 apart loses one, 43 keeps both
    filtered = ramp_with(300, {100: 5, 142: 3})
    _, values, kinds = find_extrema(np.arange(300.0), filtered, 25000)
    assert list(values[kinds == "peak"]) == [5]
    filtered = ramp_with(300, {100: 5, 143: 3})
    _, values, kinds = find_extrema(np.arange(300.0), filtered, 25000)
    assert list(values[kinds == "peak"]) == [5, 3]


def test_extrema_a_peak_and_a_trough_can_be_close():
    #the distance rule is within peaks and within troughs, not between a peak and a trough
    filtered = ramp_with(400, {100: 5, 110: -4})
    ext_times, _, ext_kinds = find_extrema(np.arange(400.0), filtered, FS)
    assert list(ext_times) == [100, 110]
    assert list(ext_kinds) == ["peak", "trough"]


def test_extrema_none_found_gives_three_empty_arrays():
    ramp = np.arange(50.0) #always rising: no tops, no bottoms, and the ends never count
    ext_times, ext_values, ext_kinds = find_extrema(np.arange(50.0), ramp, FS)
    assert len(ext_times) == 0 and len(ext_values) == 0 and len(ext_kinds) == 0
    assert ext_kinds.dtype.kind == "U" #still text, so later comparisons with "peak" work


def test_extrema_distance_rounds_a_half_up_like_matlab():
    #25500/600 = 42.5: MATLAB's round gives 43, so peaks have to be more than 43 apart (Python's round would give 42)
    filtered = ramp_with(300, {100: 5, 143: 3}) #43 apart: one goes
    _, values, kinds = find_extrema(np.arange(300.0), filtered, 25500)
    assert list(values[kinds == "peak"]) == [5]
    filtered = ramp_with(300, {100: 5, 144: 3}) #44 apart: both stay
    _, values, kinds = find_extrema(np.arange(300.0), filtered, 25500)
    assert list(values[kinds == "peak"]) == [5, 3]


def test_extrema_troughs_81_apart_lose_the_shallower_one():
    filtered = ramp_with(400, {100: -5, 181: -3})
    _, values, kinds = find_extrema(np.arange(400.0), filtered, FS)
    assert list(values[kinds == "trough"]) == [-5]


def test_extrema_refuses_a_flat_topped_peak():
    #scipy would say position 4 (the middle), MATLAB position 3 (the left edge)
    filtered = np.array([0, 2, 0, 3, 3, 3, 0, 1, 0.5])
    with pytest.raises(ValueError, match="peak with a flat top at sample 4"):
        find_extrema(np.arange(9.0), filtered, FS)


def test_extrema_refuses_a_flat_bottomed_trough():
    filtered = -np.array([0, 2, 0, 3, 3, 3, 0, 1, 0.5])
    with pytest.raises(ValueError, match="trough with a flat bottom"):
        find_extrema(np.arange(9.0), filtered, FS)


def test_extrema_a_flat_signal_is_not_refused():
    #all zeros has no top or bottom at all (a flat stretch touching the ends is never a peak): no extrema, no error
    ext_times, _, _ = find_extrema(np.arange(100.0), np.zeros(100), FS)
    assert len(ext_times) == 0


#truncate_extrema

def extrema(times, kinds):
    """Hand-made extrema for the truncation tests: the times, made-up values (+1 for a peak, -1 for a trough) and the
    kinds, written "p" or "t" for short."""
    kinds = np.array(["peak" if k == "p" else "trough" for k in kinds], dtype=str)
    values = np.where(kinds == "peak", 1.0, -1.0)
    return np.array(times, dtype=float), values, kinds


def test_truncate_keeps_a_clean_oscillation_whole():
    times, values, kinds = extrema([4, 6, 8, 10, 12], "ptptp")
    kept_times, kept_values, kept_kinds = truncate_extrema(times, values, kinds)
    assert np.array_equal(kept_times, times)
    assert np.array_equal(kept_values, values)
    assert np.array_equal(kept_kinds, kinds)


def test_truncate_a_trough_first_is_fine():
    #her rule is about taking turns, not about which kind starts
    kept_times, _, kept_kinds = truncate_extrema(*extrema([4, 6, 8], "tpt"))
    assert list(kept_times) == [4, 6, 8]
    assert list(kept_kinds) == ["trough", "peak", "trough"]


def test_truncate_fewer_than_two_extrema_keeps_nothing():
    for times, kinds in (([], ""), ([4], "p")):
        kept_times, kept_values, kept_kinds = truncate_extrema(*extrema(times, kinds))
        assert len(kept_times) == 0 and len(kept_values) == 0 and len(kept_kinds) == 0


def test_truncate_a_late_first_extremum_keeps_nothing():
    kept_times, kept_values, kept_kinds = truncate_extrema(*extrema([7.01, 9, 11], "ptp"))
    assert len(kept_times) == 0 and len(kept_values) == 0 and len(kept_kinds) == 0
    #exactly 7 ms is still in time (her test is "> 7")
    kept_times, _, _ = truncate_extrema(*extrema([7.0, 9, 11], "ptp"))
    assert list(kept_times) == [7, 9, 11]


def test_truncate_cuts_at_two_of_a_kind_in_a_row():
    #the second peak in a row (at 10) is the first bad one: it and everything after go, even though 12 and 14 behave
    kept_times, kept_values, kept_kinds = truncate_extrema(*extrema([4, 6, 8, 10, 12, 14], "ptpptp"))
    assert list(kept_times) == [4, 6, 8]
    assert list(kept_values) == [1, -1, 1]
    assert list(kept_kinds) == ["peak", "trough", "peak"]


def test_truncate_cuts_at_a_gap_over_3p3_ms():
    #3.4 ms from 8 to 11.4: the one at 11.4 is the first bad one
    kept_times, _, kept_kinds = truncate_extrema(*extrema([4, 6, 8, 11.4, 13], "ptptp"))
    assert list(kept_times) == [4, 6, 8]
    assert list(kept_kinds) == ["peak", "trough", "peak"]


def test_truncate_a_gap_of_exactly_3p3_ms_is_kept():
    times, values, kinds = extrema([4.0, 7.3, 9.0], "ptp")
    assert times[1] - times[0] == 3.3 #the test only means something if this is exact
    kept_times, _, _ = truncate_extrema(times, values, kinds)
    assert list(kept_times) == [4.0, 7.3, 9.0]


def test_truncate_a_break_at_the_second_extremum_leaves_one():
    #the first extremum always survives rule 2
    kept_times, _, kept_kinds = truncate_extrema(*extrema([4, 6, 8], "ppt"))
    assert list(kept_times) == [4]
    assert list(kept_kinds) == ["peak"]


def test_truncate_uses_the_first_break_only():
    #a gap break at 12.5, then a kind break later: the cut is at the earlier one
    kept_times, _, _ = truncate_extrema(*extrema([4, 6, 8, 12.5, 14, 15], "ptptpp"))
    assert list(kept_times) == [4, 6, 8]


def test_truncate_custom_limits():
    times, values, kinds = extrema([4, 6, 8, 10], "ptpt")
    assert len(truncate_extrema(times, values, kinds, first_max_ms=3.9)[0]) == 0
    assert list(truncate_extrema(times, values, kinds, max_gap_ms=1.0)[0]) == [4]
    assert list(truncate_extrema(times, values, kinds, max_gap_ms=2.0)[0]) == [4, 6, 8, 10]


def test_truncate_after_find_extrema_on_a_decaying_sine():
    times = time_axis_ms(N, FS)
    window_times, filtered = filtered_erna_window(decaying_sine(times), times, FS)
    found = find_extrema(window_times, filtered, FS)
    kept_times, kept_values, kept_kinds = truncate_extrema(*found)
    #300 Hz: first peak at 4.14 ms, 1.67 ms between extrema, strictly taking turns, so all 10 stay
    assert len(kept_times) == 10
    assert np.array_equal(kept_times, found[0])


def test_truncate_exactly_two_extrema():
    #a good pair stays whole
    assert list(truncate_extrema(*extrema([4, 6], "pt"))[0]) == [4, 6]
    #a bad second one leaves the first (there is no second "fewer than 2" check after the cut, as in her code)
    assert list(truncate_extrema(*extrema([4, 6], "pp"))[0]) == [4]
    assert list(truncate_extrema(*extrema([4, 8], "pt"))[0]) == [4]


def test_truncate_a_3p3_ms_gap_survives_rounding_error():
    #66 samples at 20 kHz is 3.3 ms, but 8.3 - 5.0 comes out a hair above 3.3 in floating point
    times, values, kinds = extrema([5.0, 8.3, 10.0], "ptp")
    assert times[1] - times[0] > 3.3
    assert list(truncate_extrema(times, values, kinds)[0]) == [5.0, 8.3, 10.0]
    #a real 3.4 ms gap is still cut
    assert list(truncate_extrema(*extrema([5.0, 8.4, 10.0], "ptp"))[0]) == [5.0]


def test_truncate_accepts_plain_lists():
    #two peaks in a row must still be caught when the kinds arrive as a list, not an array
    kept_times, kept_values, kept_kinds = truncate_extrema([4, 6, 8], [1, 1, -1], ["peak", "peak", "trough"])
    assert list(kept_times) == [4]
    assert list(kept_kinds) == ["peak"]


#_fixed_slots and wave_parameters

def test_fixed_slots_pads_cuts_and_fits():
    assert np.array_equal(_fixed_slots(np.array([1.0, 2.0]), 4), [1, 2, np.nan, np.nan], equal_nan=True) #too few
    assert np.array_equal(_fixed_slots(np.array([1.0, 2.0, 3.0]), 2), [1, 2]) #too many: the first ones
    assert np.array_equal(_fixed_slots(np.array([1.0, 2.0]), 2), [1, 2]) #just right
    assert np.array_equal(_fixed_slots(np.array([]), 3), [np.nan]*3, equal_nan=True) #nothing: all blank


def test_fixed_slots_leaves_its_input_alone():
    numbers = np.array([1.0, 2.0, 3.0])
    box = _fixed_slots(numbers, 2)
    box[0] = 99
    assert list(numbers) == [1, 2, 3]


def test_wave_parameters_by_hand():
    #peak, trough, peak, trough, peak, trough: latencies are the 1st, 3rd and 5th
    times = np.array([4.0, 5.5, 7.0, 8.5, 10.5, 12.0])
    values = np.array([3.0, -2.0, 2.0, -1.0, 1.0, -0.5])
    latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(times, values)
    blank = np.nan
    assert np.array_equal(latencies, [4.0, 7.0, 10.5, blank, blank, blank, blank, blank], equal_nan=True)
    #swings 1st to 2nd, 3rd to 4th, 5th to 6th
    assert np.array_equal(amplitudes, [5.0, 3.0, 1.5, blank, blank, blank, blank, blank], equal_nan=True)
    assert np.array_equal(intervals, [3.0, 3.5, blank, blank, blank, blank, blank], equal_nan=True)
    assert n_peaks == 3
    assert frequency == pytest.approx(1000/3.25) #the mean interval is 3.25 ms
    assert duration == 10.5 #the last latency, from time 0


def test_wave_parameters_trough_first_measures_the_troughs():
    #Sarah's "peak" latencies are whatever kind comes first (Q5)
    times = np.array([4.0, 5.5, 7.0])
    values = np.array([-2.0, 3.0, -1.0])
    latencies, amplitudes, _, n_peaks, _, _ = wave_parameters(times, values, max_peaks=2)
    assert list(latencies) == [4.0, 7.0]
    assert np.array_equal(amplitudes, [5.0, np.nan], equal_nan=True)
    assert n_peaks == 2


def test_wave_parameters_odd_count_has_one_fewer_amplitude():
    #5 extrema: 3 latencies but only 2 complete swings
    times = np.array([4.0, 5.0, 6.0, 7.0, 8.0])
    values = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    latencies, amplitudes, intervals, n_peaks, _, _ = wave_parameters(times, values, max_peaks=3)
    assert list(latencies) == [4, 6, 8]
    assert np.array_equal(amplitudes, [2, 2, np.nan], equal_nan=True)
    assert list(intervals) == [2, 2]
    assert n_peaks == 3


def test_wave_parameters_the_cap_changes_what_is_stored_not_what_is_measured():
    times = np.arange(4.0, 16.0) #12 extrema, 1 ms apart: 6 latencies, 2 ms apart
    values = np.tile([1.0, -1.0], 6)
    for cap in (4, 8):
        latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(times, values, max_peaks=cap)
        assert len(latencies) == cap and len(amplitudes) == cap and len(intervals) == cap - 1
        assert n_peaks == 6 #all of them, whatever the cap
        assert frequency == pytest.approx(500)
        assert duration == 14.0 #the 6th latency, even when only 4 are stored
    #with 4, the stored ones are the first 4: the same numbers Sarah keeps
    latencies, _, intervals, _, _, _ = wave_parameters(times, values, max_peaks=4)
    assert list(latencies) == [4, 6, 8, 10]
    assert list(intervals) == [2, 2, 2]


def test_wave_parameters_default_stores_8():
    latencies, amplitudes, intervals, _, _, _ = wave_parameters(np.array([4.0, 5.0]), np.array([1.0, -1.0]))
    assert len(latencies) == 8 and len(amplitudes) == 8 and len(intervals) == 7


def test_wave_parameters_empty_input_is_all_missing_without_warnings(recwarn):
    latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(np.array([]), np.array([]))
    assert np.all(np.isnan(latencies)) and len(latencies) == 8
    assert np.all(np.isnan(amplitudes)) and len(amplitudes) == 8
    assert np.all(np.isnan(intervals)) and len(intervals) == 7
    assert n_peaks == 0
    assert np.isnan(frequency) and np.isnan(duration)
    assert len(recwarn) == 0 #no "mean of empty slice"


def test_wave_parameters_one_extremum_has_a_latency_and_duration_but_no_frequency(recwarn):
    latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(np.array([4.5]), np.array([2.0]))
    assert latencies[0] == 4.5 and np.all(np.isnan(latencies[1:]))
    assert np.all(np.isnan(amplitudes)) and np.all(np.isnan(intervals))
    assert n_peaks == 1
    assert np.isnan(frequency)
    assert duration == 4.5
    assert len(recwarn) == 0


def test_wave_parameters_on_a_decaying_300_hz_sine():
    times = time_axis_ms(N, FS)
    window_times, filtered = filtered_erna_window(decaying_sine(times), times, FS)
    kept_times, kept_values, _ = truncate_extrema(*find_extrema(window_times, filtered, FS))
    latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(kept_times, kept_values)
    assert n_peaks == 5
    assert np.allclose(latencies[:5], [4.14, 7.48, 10.79, 14.13, 17.47], atol=0.01)
    assert np.all(np.isnan(latencies[5:]))
    assert np.all(np.diff(amplitudes[:5]) < 0) #each swing smaller than the last
    #the first swing, worked out separately: the first peak's height plus the first trough's depth
    first_peak = filtered[np.argmin(np.abs(window_times - 4.137))]
    first_trough = filtered[np.argmin(np.abs(window_times - 5.796))]
    assert first_peak > 0.5 and first_trough < -0.4
    assert amplitudes[0] == pytest.approx(first_peak - first_trough)
    assert np.all(np.isnan(amplitudes[5:])) and np.all(np.isnan(intervals[4:]))
    assert np.allclose(intervals[:4], 1000/300, atol=0.03)
    assert frequency == pytest.approx(300, abs=0.5)
    assert duration == latencies[4]


def test_wave_parameters_frequency_and_amplitudes_use_everything_past_the_cap():
    #uneven intervals (2, 2, 2, 4, 4 ms), so a frequency from only the stored ones would come out different
    times = np.array([4.0, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 19])
    values = np.array([6.0, -6, 5, -5, 4, -4, 3, -3, 2, -2, 1, -1])
    latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(times, values, max_peaks=4)
    assert list(latencies) == [4, 6, 8, 10]
    assert list(amplitudes) == [12, 10, 8, 6] #the first 4 swings; the 5th and 6th (4 and 2) aren't stored
    assert list(intervals) == [2, 2, 2]
    assert n_peaks == 6
    assert frequency == pytest.approx(1000/2.8) #the mean of all five intervals, not 1000/2
    assert duration == 18.0


def test_wave_parameters_two_extrema():
    #one latency, one complete swing: an amplitude but no interval and no frequency (as in her code)
    latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(
        np.array([4.0, 5.5]), np.array([1.5, -0.5]), max_peaks=2)
    assert np.array_equal(latencies, [4.0, np.nan], equal_nan=True)
    assert np.array_equal(amplitudes, [2.0, np.nan], equal_nan=True)
    assert np.all(np.isnan(intervals)) and len(intervals) == 1
    assert n_peaks == 1
    assert np.isnan(frequency)
    assert duration == 4.0


def test_wave_parameters_max_peaks_limits():
    times, values = np.array([4.0, 5, 6, 7]), np.array([1.0, -1, 1, -1])
    latencies, amplitudes, intervals, n_peaks, frequency, _ = wave_parameters(times, values, max_peaks=1)
    assert list(latencies) == [4] and list(amplitudes) == [2] and len(intervals) == 0
    assert n_peaks == 2 and frequency == pytest.approx(500) #still measured from everything
    with pytest.raises(ValueError, match="at least 1"):
        wave_parameters(times, values, max_peaks=0)


def test_wave_parameters_accepts_plain_lists():
    latencies, amplitudes, _, n_peaks, _, _ = wave_parameters([4.0, 5.5, 7.0], [3.0, -2.0, 2.0], max_peaks=2)
    assert list(latencies) == [4.0, 7.0]
    assert np.array_equal(amplitudes, [5.0, np.nan], equal_nan=True)
    assert n_peaks == 2


#erna_measures

def measured_columns(max_peaks=8):
    """The peak columns erna_measures should add, in order."""
    return ([f"latencies_{k}" for k in range(1, max_peaks + 1)] + [f"amplitudes_{k}" for k in range(1, max_peaks + 1)]
            + [f"intervals_{k}" for k in range(1, max_peaks)])


def test_erna_measures_decaying_sine_matches_the_functions_it_chains():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    row = erna_measures(signal, times, FS)
    assert list(row) == ["rms", "reason", "n_peaks", "freq", "duration"] + measured_columns()
    assert row["reason"] == ""
    assert row["rms"] == pytest.approx(erna_rms(signal, times, FS))
    #worked out separately, one function at a time
    window_times, filtered = filtered_erna_window(signal, times, FS)
    kept_times, kept_values, _ = truncate_extrema(*find_extrema(window_times, filtered, FS))
    latencies, amplitudes, intervals, n_peaks, frequency, duration = wave_parameters(kept_times, kept_values)
    assert row["n_peaks"] == n_peaks == 5
    assert row["freq"] == pytest.approx(frequency) and row["duration"] == pytest.approx(duration)
    stored = [row[f"latencies_{k}"] for k in range(1, 9)]
    assert np.array_equal(stored, latencies, equal_nan=True)
    assert np.array_equal([row[f"amplitudes_{k}"] for k in range(1, 9)], amplitudes, equal_nan=True)
    assert np.array_equal([row[f"intervals_{k}"] for k in range(1, 8)], intervals, equal_nan=True)
    assert row["latencies_1"] == pytest.approx(4.14, abs=0.01) and np.isnan(row["latencies_6"])


def test_erna_measures_flat_trace_is_measured_with_no_erna():
    #the plan's test: 0 peaks and RMS 0, with the peak fields missing
    times = time_axis_ms(N, FS)
    row = erna_measures(np.zeros(N), times, FS)
    assert row["rms"] == 0.0
    assert row["n_peaks"] == 0
    assert np.isnan(row["freq"]) and np.isnan(row["duration"])
    assert all(np.isnan(row[c]) for c in measured_columns())
    assert row["reason"].startswith("no ERNA")


def test_erna_measures_short_trace_is_never_measured_and_says_why():
    #the plan's test: RMS missing, with its reason. n_peaks is missing too (NaN), not 0
    times = time_axis_ms(470, FS) #ends at about 7.6 ms, like a burst_1..9 average
    row = erna_measures(np.zeros(470), times, FS)
    assert np.isnan(row["rms"]) and np.isnan(row["n_peaks"])
    assert np.isnan(row["freq"]) and np.isnan(row["duration"])
    assert all(np.isnan(row[c]) for c in measured_columns())
    assert "too short for the 3 to 20 ms window" in row["reason"]
    assert len(row) == 28 #the same columns as a measured row


def test_erna_measures_flat_top_keeps_the_rms(monkeypatch):
    #a flat-topped peak makes find_extrema raise; the RMS was measured first and must survive
    def flat_top(*args, **kwargs):
        raise UnmeasurableWaveform("the signal has a peak with a flat top at sample 5 (3.113 ms)")
    monkeypatch.setattr(erna_module, "find_extrema", flat_top)
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    row = erna_measures(signal, times, FS)
    assert row["rms"] == pytest.approx(erna_rms(signal, times, FS))
    assert np.isnan(row["n_peaks"])
    assert all(np.isnan(row[c]) for c in measured_columns())
    assert "flat top" in row["reason"]


def test_erna_measures_late_first_extremum_is_no_erna(monkeypatch):
    #extrema that start after 7 ms: truncate_extrema keeps nothing, so 0 peaks and the "no ERNA" reason
    def late(window_times, filtered, fs):
        return np.array([7.5, 9.0, 10.5]), np.array([1.0, -1.0, 1.0]), np.array(["peak", "trough", "peak"])
    monkeypatch.setattr(erna_module, "find_extrema", late)
    times = time_axis_ms(N, FS)
    row = erna_measures(decaying_sine(times), times, FS)
    assert row["n_peaks"] == 0
    assert row["reason"].startswith("no ERNA")
    assert row["rms"] > 0 #still measured, as in Sarah's table


def test_erna_measures_max_peaks_sets_the_columns():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    row4 = erna_measures(signal, times, FS, max_peaks=4)
    assert list(row4) == ["rms", "reason", "n_peaks", "freq", "duration"] + measured_columns(4)
    row8 = erna_measures(signal, times, FS)
    for k in range(1, 5): #the first 4 are the same numbers either way
        assert row4[f"latencies_{k}"] == row8[f"latencies_{k}"]
        assert row4[f"amplitudes_{k}"] == row8[f"amplitudes_{k}"]
    assert row4["n_peaks"] == row8["n_peaks"] == 5 #measured from everything, not just what is stored
    assert row4["freq"] == row8["freq"] and row4["duration"] == row8["duration"]


def test_erna_measures_bad_max_peaks_is_an_error_not_a_reason():
    times = time_axis_ms(N, FS)
    with pytest.raises(ValueError, match="at least 1"):
        erna_measures(decaying_sine(times), times, FS, max_peaks=0)


def test_erna_measures_other_errors_still_stop_the_run():
    #only ValueError becomes a reason: a wrong input type is a bug in the call and must not be hidden
    times = time_axis_ms(N, FS)
    with pytest.raises(TypeError):
        erna_measures(decaying_sine(times), times, "48828")


def test_erna_measures_rows_become_a_table():
    import pandas as pd
    times = time_axis_ms(N, FS)
    rows = [erna_measures(decaying_sine(times), times, FS), erna_measures(np.zeros(N), times, FS),
            erna_measures(np.zeros(470), time_axis_ms(470, FS), FS)]
    table = pd.DataFrame(rows)
    assert table.shape == (3, 28)
    assert list(table["n_peaks"].isna()) == [False, False, True]


def test_erna_measures_real_flat_top_goes_through_the_detector(monkeypatch):
    #a window with a genuine flat-topped peak, so find_extrema itself (not a stand-in) has to refuse it
    window_times = np.arange(3.0, 20.0, 0.5)
    window_signal = np.sin(np.arange(len(window_times)) / 2.0)
    window_signal[5:8] = 2.0 #three equal samples: a flat top
    monkeypatch.setattr(erna_module, "filtered_erna_window", lambda **kwargs: (window_times, window_signal))
    row = erna_measures(np.zeros(N), time_axis_ms(N, FS), FS)
    assert "flat top" in row["reason"]
    assert row["rms"] == pytest.approx(np.sqrt(np.mean(window_signal**2)))
    assert np.isnan(row["n_peaks"])


def test_erna_measures_single_kept_extremum(monkeypatch):
    #the 2nd extremum is 5 ms after the 1st (over 3.3 ms), so only the 1st is kept: one latency, no frequency
    def found(window_times, filtered, fs):
        return np.array([4.0, 9.0, 10.5]), np.array([1.0, -1.0, 1.0]), np.array(["peak", "trough", "peak"])
    monkeypatch.setattr(erna_module, "find_extrema", found)
    times = time_axis_ms(N, FS)
    row = erna_measures(decaying_sine(times), times, FS)
    assert row["n_peaks"] == 1
    assert row["latencies_1"] == 4.0 and row["duration"] == 4.0
    assert np.isnan(row["freq"]) and np.isnan(row["amplitudes_1"]) and np.isnan(row["intervals_1"])
    assert row["reason"] == "" #nothing went wrong; a one-peak ERNA just has no frequency


def test_erna_measures_a_mistake_in_the_call_is_not_a_reason():
    #mismatched lengths are the caller's mistake: they must raise, not become a missing row
    times = time_axis_ms(N, FS)
    with pytest.raises(ValueError, match="2295 samples but times has 2294"):
        erna_measures(decaying_sine(times), times[:-1], FS)
    with pytest.raises(ValueError, match="1-D"):
        erna_measures(np.zeros((2, N)), times, FS)


def test_erna_measures_a_bug_further_down_is_not_a_reason(monkeypatch):
    #a ValueError from inside the chain (not an UnmeasurableWaveform) means a bug, and must stop the run
    def broken(*args, **kwargs):
        raise ValueError("something went wrong inside wave_parameters")
    monkeypatch.setattr(erna_module, "wave_parameters", broken)
    times = time_axis_ms(N, FS)
    with pytest.raises(ValueError, match="something went wrong"):
        erna_measures(decaying_sine(times), times, FS)


def test_unmeasurable_waveform_is_still_a_value_error():
    #so anything written to catch ValueError keeps working
    assert issubclass(UnmeasurableWaveform, ValueError)
    with pytest.raises(UnmeasurableWaveform):
        filtered_erna_window(np.zeros(470), time_axis_ms(470, FS), FS)


#coastline_index

def hand_trace():
    """1 kHz, 0 to 29 ms, so every sample sits on a whole ms and the windows can be worked out by hand."""
    times = np.arange(30.0)
    signal = np.zeros(30)
    signal[3:8] = [0, 2, 1, 3, 0] #3-7 ms: steps 2, 1, 2, 3 -> sum 8 over 4 steps
    signal[2] = signal[8] = 5 #just outside the window: a step into or out of it would add 5
    signal[25] = 10 #just outside the default noise window (25, 29]: it would add a step of 10
    signal[26:30] = [0, 1, 0, 2] #26-29 ms: steps 1, 1, 2 -> mean 4/3
    return signal, times


def test_coastline_matches_a_hand_calculation_with_a_noise_correction():
    #the plan's test: 8 - 4 x 4/3 = 8/3
    signal, times = hand_trace()
    assert coastline_index(signal, times, t1=3, t2=7, noise_ms=4) == pytest.approx(8/3)


def test_coastline_end_ms_moves_the_noise_window():
    #the plan's test: an end time passed in (her latest time for that subject and condition) is used, not this
    #signal's own end. (24, 28] holds 25-28 ms: 10, 0, 1, 0 -> steps 10, 1, 1 -> mean 4 -> 8 - 4 x 4 = -8
    signal, times = hand_trace()
    assert coastline_index(signal, times, t1=3, t2=7, noise_ms=4, end_ms=28) == pytest.approx(-8)
    #negative values are kept as they are (her R code clamps them later, not this function)


def test_coastline_fewer_than_2_noise_samples_is_nan_without_a_warning(recwarn):
    signal, times = hand_trace()
    assert np.isnan(coastline_index(signal, times, t1=3, t2=7, noise_ms=4, end_ms=60)) #no samples at all
    assert np.isnan(coastline_index(signal, times, t1=3, t2=7, noise_ms=0.5)) #one sample (29 ms)
    assert len(recwarn) == 0


def test_coastline_decaying_sine_and_flat_trace():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    window = signal[(times >= 3) & (times <= 20)]
    noise = signal[times > times[-1] - 7]
    expected = np.abs(np.diff(window)).sum() - (len(window) - 1) * np.abs(np.diff(noise)).mean()
    assert coastline_index(signal, times) == pytest.approx(expected)
    assert coastline_index(signal, times) == pytest.approx(5.811, abs=0.001)
    assert coastline_index(np.zeros(N), times) == 0.0


def test_coastline_scales_with_the_signal():
    #twice the signal, twice every step, twice the index
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    assert coastline_index(2 * signal, times) == pytest.approx(2 * coastline_index(signal, times))


def test_coastline_uses_the_signal_not_a_filtered_copy():
    #a fast 5 kHz wiggle inside 3-20 ms would vanish under the 600 Hz low-pass, but the coastline must count it
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    wiggle = np.where((times >= 3) & (times <= 20), 0.01 * np.sin(2 * np.pi * 5000 * times / 1000), 0.0)
    wiggly = signal + wiggle
    window = wiggly[(times >= 3) & (times <= 20)]
    noise = wiggly[times > times[-1] - 7]
    expected = np.abs(np.diff(window)).sum() - (len(window) - 1) * np.abs(np.diff(noise)).mean()
    assert coastline_index(wiggly, times) == pytest.approx(expected)
    assert coastline_index(wiggly, times) > coastline_index(signal, times) + 0.5 #the wiggle adds about 0.75


def test_coastline_short_trace_is_unmeasurable():
    times = time_axis_ms(470, FS) #ends at about 7.6 ms
    with pytest.raises(UnmeasurableWaveform, match="too short for the 3 to 20 ms coastline window"):
        coastline_index(np.zeros(470), times)


def test_coastline_nan_inside_a_window_is_unmeasurable_but_outside_is_fine():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    in_window = signal.copy()
    in_window[np.argmin(np.abs(times - 10))] = np.nan
    with pytest.raises(UnmeasurableWaveform, match="NaN or infinite"):
        coastline_index(in_window, times)
    in_noise = signal.copy()
    in_noise[-1] = np.nan
    with pytest.raises(UnmeasurableWaveform, match="NaN or infinite"):
        coastline_index(in_noise, times)
    between = signal.copy()
    between[np.argmin(np.abs(times - 30))] = np.nan #30 ms: in neither window
    assert coastline_index(between, times) == pytest.approx(coastline_index(signal, times))


def test_coastline_mistakes_in_the_call_raise_plain_value_errors():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    for bad_call, message in ((lambda: coastline_index(signal, times[:-1]), "same length"),
                              (lambda: coastline_index(np.zeros((2, N)), times), "1-D"),
                              (lambda: coastline_index(signal, times, t1=20, t2=3), "has to be before"),
                              (lambda: coastline_index(signal, times[::-1]), "rise")):
        with pytest.raises(ValueError, match=message) as caught:
            bad_call()
        assert not isinstance(caught.value, UnmeasurableWaveform) #a mistake, not a property of the waveform


def test_coastline_accepts_plain_lists():
    signal, times = hand_trace()
    assert coastline_index(list(signal), list(times), t1=3, t2=7, noise_ms=4) == pytest.approx(8/3)


def test_coastline_later_group_end_with_a_partly_filled_noise_window():
    #her end time is the latest across signals, so it can run past this signal's own end. (27, 31] holds only 28 and
    #29 ms here: values 0 and 2 -> one step of 2 -> mean 2 -> 8 - 4 x 2 = 0
    signal, times = hand_trace()
    assert coastline_index(signal, times, t1=3, t2=7, noise_ms=4, end_ms=31) == pytest.approx(0.0)


def test_coastline_broken_time_axis_is_a_mistake_in_the_call():
    times = time_axis_ms(N, FS)
    signal = decaying_sine(times)
    with_nan = times.copy()
    with_nan[500] = np.nan #inside 3-20 ms: the step would jump across the hole
    with_gap = np.delete(times, 500)
    uneven = times.copy()
    uneven[600:] += 0.5 * (times[1] - times[0])
    for bad_times, bad_signal in ((with_nan, signal), (with_gap, np.delete(signal, 500)), (uneven, signal)):
        with pytest.raises(ValueError, match="same step") as caught:
            coastline_index(bad_signal, bad_times)
        assert not isinstance(caught.value, UnmeasurableWaveform)


def test_coastline_bad_noise_window_arguments_raise():
    signal, times = hand_trace()
    for kwargs in ({"noise_ms": 0}, {"noise_ms": -1}, {"noise_ms": np.nan}, {"noise_ms": np.inf}, {"end_ms": np.nan}):
        with pytest.raises(ValueError, match="noise_ms has to be"):
            coastline_index(signal, times, t1=3, t2=7, **kwargs)


def test_coastline_a_window_with_fewer_than_2_samples_is_unmeasurable():
    signal, times = hand_trace()
    with pytest.raises(UnmeasurableWaveform, match="holds 1 samples"):
        coastline_index(signal, times, t1=3, t2=3.5) #only the 3 ms sample


#zscore_baselines

A = ("p1", "d1", "stim2", "dbs_3_2") #(study_id, depth, stim_contact, channel)
B = ("p1", "d1", "stim2", "dbs_4_3")
PRE = {-1.75: 1.0, -1.5: 2.0, -1.25: 3.0} #the 3 grid samples inside (-2, -1): mean 2, sum of squares 2 (df 2)
POST = {7.25: 4.0, 7.5: 6.0, 7.75: 4.0, 8.0: 6.0} #the 4 grid samples inside (7, 8]: mean 5, sum of squares 4 (df 3)


def wave(labels, values, end=8.0, start=-3.0, condition="single", fill=1000.0):
    """One waveform in long form on a 0.25 ms grid (every time exact in binary, so the window edges can be tested
    exactly). values maps a time to its value. Every other sample is fill, so a sample leaking into a window shows."""
    study_id, depth, stim_contact, channel = labels
    times = np.arange(start, end + 0.125, 0.25)
    return pd.DataFrame({"study_id": study_id, "depth": depth, "stim_contact": stim_contact, "channel": channel,
                         "condition": condition, "time_ms": times, "value": [values.get(t, fill) for t in times]})


def shifted(values, by):
    return {t: v + by for t, v in values.items()}


def test_zscore_baselines_two_channels_two_conditions_hand_values():
    #the plan's test. B sits 100 above A. A's paired condition sits 50 above its single and its epochs run to 20 ms,
    #but only the single pulses set the baseline (Garrett's choice, 2026-12-01), so it changes neither the means, the
    #SD nor the end (8 ms). Depth d2 has its own SD.
    table = pd.concat([wave(A, PRE | POST), wave(A, shifted(PRE | POST, 50), end=20.0, condition="paired_1.93_1"),
                       wave(B, shifted(PRE | POST, 100)),
                       wave(("p1", "d2", "stim2", "dbs_3_2"), {-1.75: 0.0, -1.5: 0.0, -1.25: 0.0,
                                                               7.25: 0.0, 7.5: 2.0, 7.75: 0.0, 8.0: 2.0})])
    means, sd = zscore_baselines(table, post_ms=1)
    #A: pre 1,2,3 (mean 2), post 4,6,4,6 (mean 5) -> (2 + 5)/2
    assert means[A] == pytest.approx(3.5)
    assert means[B] == pytest.approx(103.5)
    assert means[("p1", "d2", "stim2", "dbs_3_2")] == pytest.approx(0.5) #(0 + 1)/2
    #d1: sums of squares 2 + 4 (A) + 2 + 4 (B) over df 2 + 3 + 2 + 3. The 100 between A and B doesn't count
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt(12/10))
    #d2: pre has no spread (0 over df 2), post 0,2,0,2 has sum of squares 4 over df 3
    assert sd[("p1", "d2")] == pytest.approx(np.sqrt(4/5))
    assert len(means) == 3 and len(sd) == 2
    assert list(means.index.names) == ["study_id", "depth", "stim_contact", "channel"]
    assert list(sd.index.names) == ["study_id", "depth"]


def test_zscore_baselines_channel_with_no_pre_rows_has_no_baseline():
    #C starts at -0.5 ms, so it has no pre-window rows: its mean is missing (her left join on the pre window drops
    #it), but its post window still adds its spread to the depth's SD
    C = ("p1", "d1", "stim3", "dbs_2_4")
    table = pd.concat([wave(A, PRE | POST), wave(C, {7.25: 10.0, 7.5: 12.0, 7.75: 10.0, 8.0: 12.0}, start=-0.5)])
    means, sd = zscore_baselines(table, post_ms=1)
    assert C in means.index and np.isnan(means[C])
    assert means[A] == pytest.approx(3.5)
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt((2 + 4 + 4)/(2 + 3 + 3)))


def test_zscore_baselines_no_post_samples_uses_the_pre_mean_alone():
    #D ends at 6 ms while the study ends at 8, so its post window (7, 8] is empty: her mean skips the missing post mean
    D = ("p1", "d1", "stim2", "dbs_6_5")
    table = pd.concat([wave(A, PRE | POST), wave(D, shifted(PRE, 4), end=6.0)])
    means, sd = zscore_baselines(table, post_ms=1)
    assert means[D] == pytest.approx(6.0) #pre 5, 6, 7
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt((2 + 4 + 2)/(2 + 3 + 2)))


def test_zscore_baselines_one_sample_window_adds_nothing_to_the_sd():
    #E starts at -1.25 ms, so its pre window holds one sample: that mean still counts, but it has no spread
    E = ("p1", "d1", "stim2", "dbs_7_6")
    means, sd = zscore_baselines(wave(E, {-1.25: 7.0} | POST, start=-1.25), post_ms=1)
    assert means[E] == pytest.approx(6.0) #(7 + 5)/2
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt(4/3)) #the post window alone
    #post_ms=0.25 leaves one post sample (8 ms) too: no window has spread, so there is no SD
    means, sd = zscore_baselines(wave(E, {-1.25: 7.0} | POST, start=-1.25), post_ms=0.25)
    assert means[E] == pytest.approx(6.5) #(7 + 6)/2
    assert np.isnan(sd[("p1", "d1")])


def test_zscore_baselines_pre_window_leaves_out_both_ends():
    #samples exactly at -2 and -1 ms are outside her window (-2 < t < -1)
    means, _ = zscore_baselines(wave(A, PRE | POST | {-2.0: 500.0, -1.0: -500.0}), post_ms=1)
    assert means[A] == pytest.approx(3.5)
    #a window passed in is strict too: (-1.75, -1.25) holds only -1.5 ms (the 0 and 30 on its edges would move the mean)
    means, _ = zscore_baselines(wave(A, POST | {-1.75: 0.0, -1.5: 2.0, -1.25: 30.0}), pre=(-1.75, -1.25), post_ms=1)
    assert means[A] == pytest.approx((2 + 5)/2)


def test_zscore_baselines_post_window_keeps_the_end_and_leaves_out_end_minus_post_ms():
    #(end - post_ms, end] = (7, 8]: the 500 at 7 ms is left out, the 5 at 8 ms is kept -> post mean (1 + 1 + 1 + 5)/4
    means, _ = zscore_baselines(wave(A, PRE | {7.0: 500.0, 7.25: 1.0, 7.5: 1.0, 7.75: 1.0, 8.0: 5.0}), post_ms=1)
    assert means[A] == pytest.approx((2 + 2)/2)


def test_zscore_baselines_end_is_each_studys_own_latest_time():
    #p2 ends at 6 ms and p1 at 8, so p2's post window is (5, 6]. A shared end of 8 would leave p2 no post samples
    F = ("p2", "d1", "stim2", "dbs_3_2")
    p2_post = {5.25: 4.0, 5.5: 6.0, 5.75: 4.0, 6.0: 6.0}
    means, sd = zscore_baselines(pd.concat([wave(A, PRE | POST), wave(F, PRE | p2_post, end=6.0)]), post_ms=1)
    assert means[F] == pytest.approx(3.5)
    assert sd[("p2", "d1")] == pytest.approx(np.sqrt(6/5))


def test_zscore_baselines_end_is_per_study_not_per_depth():
    #d2 ends at 6 ms, d1 at 8, same study: the end is 8 for both, so d2 has no post samples and keeps its pre mean
    G = ("p1", "d2", "stim2", "dbs_3_2")
    means, _ = zscore_baselines(pd.concat([wave(A, PRE | POST), wave(G, PRE | {5.25: 50.0, 6.0: 50.0}, end=6.0)]),
                                post_ms=1)
    assert means[G] == pytest.approx(2.0)


def test_zscore_baselines_a_post_window_with_one_sample_still_sets_half_the_mean():
    #H ends at 7.25 ms, just inside the study's post window (7, 8]: its one post sample (9) is half of its zero, but
    #with no spread it adds nothing to the SD
    H = ("p1", "d1", "stim2", "dbs_6_5")
    means, sd = zscore_baselines(pd.concat([wave(A, PRE | POST), wave(H, PRE | {7.25: 9.0}, end=7.25)]), post_ms=1)
    assert means[H] == pytest.approx((2 + 9)/2)
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt((2 + 4 + 2)/(2 + 3 + 2)))


def test_zscore_baselines_the_same_pair_under_two_stim_contacts_is_two_channels():
    J = ("p1", "d1", "stim3", "dbs_3_2") #same pair name as A, other stim contact
    means, _ = zscore_baselines(pd.concat([wave(A, PRE | POST), wave(J, shifted(PRE | POST, 10))]), post_ms=1)
    assert means[A] == pytest.approx(3.5)
    assert means[J] == pytest.approx(13.5)


def test_zscore_baselines_a_window_of_only_nan_values_adds_nothing_to_the_sd():
    #K's pre window holds 3 rows, all NaN: it should count like no samples at all (its post window adds df 3, no spread)
    K = ("p1", "d1", "stim2", "dbs_7_6")
    nan_pre = {-1.75: np.nan, -1.5: np.nan, -1.25: np.nan}
    _, sd = zscore_baselines(pd.concat([wave(A, PRE | POST), wave(K, nan_pre | {7.25: 0.0, 7.5: 0.0, 7.75: 0.0,
                                                                                  8.0: 0.0})]), post_ms=1)
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt((2 + 4)/(2 + 3 + 3)))


def test_zscore_baselines_a_level_offset_between_channels_does_not_change_the_sd():
    #B is A plus 1000: each keeps its own zero, and the SD is A's alone (in her version the 1000 would count as noise)
    alone_means, alone_sd = zscore_baselines(wave(A, PRE | POST), post_ms=1)
    means, sd = zscore_baselines(pd.concat([wave(A, PRE | POST), wave(B, shifted(PRE | POST, 1000))]), post_ms=1)
    assert alone_sd[("p1", "d1")] == pytest.approx(np.sqrt(6/5))
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt(6/5))
    assert means[B] - means[A] == pytest.approx(1000)


def test_zscore_baselines_only_single_pulses_set_the_baseline():
    #Garrett's choice, 2026-12-01. A's burst (all 1000) runs to 20 ms and B has only paired rows: the burst changes
    #neither A's end (8 ms) nor its windows, and B gets no baseline
    table = pd.concat([wave(A, PRE | POST), wave(A, {}, end=20.0, condition="burst_10"),
                       wave(B, PRE | POST, condition="paired_1.93_1")])
    means, sd = zscore_baselines(table, post_ms=1)
    assert means[A] == pytest.approx(3.5)
    assert B not in means.index
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt(6/5))
    #another condition can be named instead
    means, _ = zscore_baselines(table, post_ms=1, baseline_condition="paired_1.93_1")
    assert list(means.index) == [B]
    assert means[B] == pytest.approx(3.5)


def test_zscore_baselines_with_no_single_pulse_rows_raises():
    with pytest.raises(ValueError, match="no 'single' rows"):
        zscore_baselines(wave(A, PRE | POST, condition="burst_10"), post_ms=1)


def test_zscore_baselines_ignores_other_columns():
    table = wave(A, PRE | POST)
    extra = table.assign(isi_ms=99.9, value_z=-7.0, location="lead1")
    m1, s1 = zscore_baselines(table, post_ms=1)
    m2, s2 = zscore_baselines(extra, post_ms=1)
    pd.testing.assert_series_equal(m1, m2)
    pd.testing.assert_series_equal(s1, s2)


def test_zscore_baselines_default_windows_on_the_stage1_grid():
    #a full stage 1 waveform (sample 98 is time 0, 48.8 kHz) whose value is its sample number. The pre window
    #(-2, -1) ms holds samples 1-49 (sample 0 is at -2.007 ms) and the last 5 ms holds samples 2050-2294
    #(the cut at 44.97 - 5 ms falls 0.14 samples past sample 2049). n consecutive numbers have a sum of squares of
    #(n^3 - n)/12 around their mean
    table = pd.DataFrame({"study_id": "p1", "depth": "d1", "stim_contact": "stim2", "channel": "dbs_3_2",
                          "condition": "single", "time_ms": time_axis_ms(N, FS), "value": np.arange(N, dtype=float)})
    means, sd = zscore_baselines(table)
    assert means[A] == pytest.approx((25 + 2172)/2)
    ss = (49**3 - 49)/12 + (245**3 - 245)/12
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt(ss/(48 + 244)))


#apply_zscore

def z_at(z, condition, t, channel="dbs_3_2"):
    """The value_z of one sample: the row with this condition, time and channel."""
    return z[(z["condition"] == condition) & (z["time_ms"] == t) & (z["channel"] == channel)]["value_z"].item()


def test_apply_zscore_hand_values_for_3_samples():
    #the plan's test. A's single pulses set its zero (pre 1,2,3 mean 2, post 4,6,4,6 mean 5 -> 3.5) and the ruler
    #(sums of squares 2 + 4 over df 2 + 3 -> sqrt(6/5)). The paired sample gets the same zero and ruler
    table = pd.concat([wave(A, PRE | POST | {0.0: 5.0, 2.0: -1.0}), wave(A, {0.0: 8.0}, condition="paired_1.93_1")])
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    assert z_at(z, "single", 0.0) == pytest.approx((5 - 3.5)/np.sqrt(6/5))
    assert z_at(z, "single", 2.0) == pytest.approx((-1 - 3.5)/np.sqrt(6/5))
    assert z_at(z, "paired_1.93_1", 0.0) == pytest.approx((8 - 3.5)/np.sqrt(6/5))


def test_apply_zscore_each_channel_its_own_zero_each_depth_its_own_ruler():
    #B is A plus 100 at the same depth (same ruler, its own zero). C at depth d2 is A times 2 (zero 7, ruler
    #2 x sqrt(6/5)). The same shape gives the same z in all three
    C = ("p1", "d2", "stim2", "dbs_3_2")
    shape = PRE | POST | {0.0: 5.0}
    table = pd.concat([wave(A, shape), wave(B, shifted(shape, 100)), wave(C, {t: 2*v for t, v in shape.items()})])
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    at_0 = z[z["time_ms"] == 0.0].set_index(["depth", "channel"])
    assert at_0.loc[("d1", "dbs_4_3"), "zero"] == pytest.approx(103.5)
    assert at_0.loc[("d2", "dbs_3_2"), "ruler"] == pytest.approx(2*np.sqrt(6/5))
    assert at_0["value_z"].tolist() == pytest.approx([(5 - 3.5)/np.sqrt(6/5)]*3)


def test_apply_zscore_keeps_rows_order_and_index_and_leaves_the_input_alone():
    #reversed, with the repeated index labels pd.concat leaves when two waveforms are stacked
    table = pd.concat([wave(B, shifted(PRE | POST, 100)), wave(A, PRE | POST)]).iloc[::-1]
    before = table.copy()
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    assert list(z.index) == list(table.index)
    assert z["time_ms"].tolist() == table["time_ms"].tolist()
    assert z["channel"].tolist() == table["channel"].tolist()
    assert list(z.columns) == list(table.columns) + ["zero", "ruler", "value_z"]
    pd.testing.assert_frame_equal(table, before)


def test_apply_zscore_a_channel_with_no_baseline_gets_missing_z():
    #B has only paired rows, so zscore_baselines gives it no zero: its z is missing, A's is not
    table = pd.concat([wave(A, PRE | POST), wave(B, PRE | POST, condition="paired_1.93_1")])
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    assert z[z["channel"] == "dbs_4_3"]["value_z"].isna().all()
    assert z[z["channel"] == "dbs_3_2"]["value_z"].notna().all()


def test_apply_zscore_a_ruler_of_0_gives_infinite_z():
    #every baseline sample is 2: zero 2, ruler 0. 5 is infinitely far away, and 2 is 0/0
    table = wave(A, {t: 2.0 for t in PRE | POST} | {0.0: 5.0, 1.0: 2.0})
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    assert z_at(z, "single", 0.0) == np.inf
    assert np.isnan(z_at(z, "single", 1.0))


def test_apply_zscore_twice_raises_instead_of_overwriting():
    table = wave(A, PRE | POST)
    baselines = zscore_baselines(table, post_ms=1)
    with pytest.raises(ValueError, match="overlap"):
        apply_zscore(apply_zscore(table, baselines), baselines)


def test_zscore_baselines_raises_on_a_missing_label_or_an_infinite_value():
    #a row with no channel at 20 ms would move p1's end past A's post window, and an infinite sample would add
    #degrees of freedom with no spread: both have to fail loudly
    no_label = wave(A, {}, end=20.0).iloc[[-1]].assign(channel=np.nan)
    with pytest.raises(ValueError, match="missing label"):
        zscore_baselines(pd.concat([wave(A, PRE | POST), no_label]), post_ms=1)
    with pytest.raises(ValueError, match="infinite"):
        zscore_baselines(wave(A, PRE | POST | {-1.5: np.inf}), post_ms=1)


def test_zscore_baselines_matches_the_condition_name_exactly():
    #sham_single (zero current, stage 2) contains "single" but is not a single pulse
    table = pd.concat([wave(A, PRE | POST), wave(A, shifted(PRE | POST, 50), condition="sham_single")])
    means, sd = zscore_baselines(table, post_ms=1)
    assert means[A] == pytest.approx(3.5)
    assert sd[("p1", "d1")] == pytest.approx(np.sqrt(6/5))


def test_apply_zscore_two_studies_with_the_same_labels_get_their_own_baselines():
    #p2 has the same depth, stim contact and channel names as p1, at twice the size and 10 higher
    F = ("p2", "d1", "stim2", "dbs_3_2")
    table = pd.concat([wave(A, PRE | POST | {0.0: 5.0}), wave(F, {t: 2*v + 10 for t, v in (PRE | POST).items()} |
                                                                    {0.0: 20.0})])
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    at_0 = z[z["time_ms"] == 0.0].set_index("study_id")
    assert at_0.loc["p2", "zero"] == pytest.approx(17.0) #2 x 3.5 + 10
    assert at_0.loc["p2", "ruler"] == pytest.approx(2*np.sqrt(6/5))
    assert at_0["value_z"].tolist() == pytest.approx([(5 - 3.5)/np.sqrt(6/5)]*2)


def test_apply_zscore_the_same_pair_under_two_stim_contacts_gets_its_own_zero():
    J = ("p1", "d1", "stim3", "dbs_3_2") #same pair name as A, other stim contact, 10 higher
    table = pd.concat([wave(A, PRE | POST | {0.0: 5.0}), wave(J, shifted(PRE | POST | {0.0: 5.0}, 10))])
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    at_0 = z[z["time_ms"] == 0.0].set_index("stim_contact")
    assert at_0.loc["stim3", "zero"] == pytest.approx(13.5)
    assert at_0["value_z"].tolist() == pytest.approx([(5 - 3.5)/np.sqrt(6/5)]*2)


def test_apply_zscore_a_depth_with_no_ruler_gets_missing_z():
    #d2 has a zero but its ruler is taken out: its rows must not borrow another depth's ruler
    C = ("p1", "d2", "stim2", "dbs_3_2")
    table = pd.concat([wave(A, PRE | POST), wave(C, PRE | POST)])
    means, sd = zscore_baselines(table, post_ms=1)
    z = apply_zscore(table, (means, sd.drop(("p1", "d2"))))
    assert z[z["depth"] == "d2"]["value_z"].isna().all()
    assert z[z["depth"] == "d1"]["value_z"].notna().all()


def test_apply_zscore_replaces_an_old_value_z():
    table = wave(A, PRE | POST | {0.0: 5.0}).assign(value_z=-7.0)
    z = apply_zscore(table, zscore_baselines(table, post_ms=1))
    assert z_at(z, "single", 0.0) == pytest.approx((5 - 3.5)/np.sqrt(6/5))


def test_apply_zscore_raises_on_baselines_with_a_key_twice():
    #e.g. two blocks' baselines stacked: every matching row would be copied
    table = wave(A, PRE | POST)
    means, sd = zscore_baselines(table, post_ms=1)
    with pytest.raises(ValueError):
        apply_zscore(table, (pd.concat([means, means]), sd))
    with pytest.raises(ValueError):
        apply_zscore(table, (means, pd.concat([sd, sd])))


#select_erna_signals

#her 7 pairs on lead 1, written out by hand (M:34-45): first contact minus second
LEAD1_ERNA = ["lead1_c3-lead1_c2", "lead1_c4-lead1_c3", "lead1_c2-lead1_c4", "lead1_c6-lead1_c5",
              "lead1_c7-lead1_c6", "lead1_c5-lead1_c7", "lead1_c8-lead1_c567"]
#made-up case table in clean_dbs's spelling. uh3019 is single-lead GPi, as in the real case table
TARGETS = pd.DataFrame({"study_id": ["uh3021", "uh3019", "ug3003", "ug9001"],
                        "implant": ["dual", "single", "single", "single"],
                        "target1": ["STN", "GPi", "GPi", "STN"],
                        "target2": ["GPi", None, None, None]})


def rows(study_id, channels, stim_lead="lead1", **extra):
    """One made-up row per channel, values 0, 1, 2, ..."""
    columns = {"study_id": study_id, "channel": channels, "stim_lead": stim_lead,
               "value": np.arange(len(channels), dtype=float)}
    columns.update(extra)
    return pd.DataFrame(columns)


def test_select_erna_signals_keeps_her_7_pairs_and_drops_the_rest():
    others = ["lead1_c5-lead1_c2", #vertical pair
              "lead1_c3-lead1_c1", #against c1
              "lead1_c2-lead1_c3", #3-2 with the sign flipped
              "lead1_c567-lead1_c8", #8-567 with the sign flipped
              "lead1_c234-lead1_c1", #another ring pair
              "dbs_3_2", #her name for 3-2
              "ecog_a2-ecog_a1"]
    out = select_erna_signals(rows("uh3021", others + LEAD1_ERNA), TARGETS)
    assert out["channel"].tolist() == LEAD1_ERNA


def test_select_erna_signals_keeps_the_7_pairs_on_both_leads():
    lead2 = [name.replace("lead1", "lead2") for name in LEAD1_ERNA]
    others = ["lead2_c8-lead2_c1", "lead2_c5-lead2_c2", "lead2_c234-lead2_c1",
              "lead1_c3-lead2_c2"] #across the two leads: not one of hers
    out = select_erna_signals(rows("uh3021", others + LEAD1_ERNA + lead2), TARGETS)
    assert out["channel"].tolist() == LEAD1_ERNA + lead2
    assert out["lead"].tolist() == ["lead1"]*7 + ["lead2"]*7


def test_erna_pairs_match_preprocess_dbs():
    #the names here have to match the channels preprocess_dbs makes. Runs where preprocess_dbs is installed
    rereference = pytest.importorskip("preprocess_dbs.rereference")
    assert ERNA_PAIRS == rereference.erna_pairs
    anode, cathode = rereference.bipolar_names("lead1_c", rereference.erna_pairs)
    assert [f"{a}-{c}" for a, c in zip(anode, cathode)] == LEAD1_ERNA


def test_select_erna_signals_lead1_takes_target1_and_lead2_target2():
    out = select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]), TARGETS)
    assert out["target"].tolist() == ["stn", "gpi"]


def test_select_erna_signals_single_lead_gpi_patient_is_gpi_on_lead1():
    #the case a lead1 = STN rule gets wrong
    out = select_erna_signals(rows("uh3019", ["lead1_c3-lead1_c2"]), TARGETS)
    assert out["target"].tolist() == ["gpi"]


def test_select_erna_signals_targets_are_lowercased_as_in_her_tables():
    out = select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2"]), TARGETS)
    assert out["target"].tolist() == ["stn"]


def test_select_erna_signals_stimulating_follows_the_stim_lead():
    channels = ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]
    first = select_erna_signals(rows("uh3021", channels, stim_lead="lead1"), TARGETS)
    second = select_erna_signals(rows("uh3021", channels, stim_lead="lead2"), TARGETS)
    assert first["stimulating"].tolist() == [True, False]
    assert second["stimulating"].tolist() == [False, True]


def test_select_erna_signals_two_blocks_in_one_table_each_use_their_own_stim_lead():
    channels = ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]
    table = pd.concat([rows("uh3021", channels, stim_lead="lead1", block="increment1_depth1"),
                       rows("uh3021", channels, stim_lead="lead2", block="increment2_depth1")])
    out = select_erna_signals(table, TARGETS)
    assert out["block"].tolist() == ["increment1_depth1"]*2 + ["increment2_depth1"]*2
    assert out["stimulating"].tolist() == [True, False, False, True]


def test_select_erna_signals_leads_picks_which_leads_to_keep():
    table = rows("uh3021", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"])
    assert select_erna_signals(table, TARGETS, leads=("lead2",))["channel"].tolist() == ["lead2_c3-lead2_c2"]
    assert select_erna_signals(table, TARGETS, leads=["lead1"])["channel"].tolist() == ["lead1_c3-lead1_c2"]


def test_select_erna_signals_one_lead_as_a_plain_string():
    #a string looped over letter by letter would match nothing
    table = rows("uh3021", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"])
    assert select_erna_signals(table, TARGETS, leads="lead2")["channel"].tolist() == ["lead2_c3-lead2_c2"]


def test_select_erna_signals_raises_on_two_leads_outside_uh():
    #ug3003 given a target2 here, so only the two-lead rule can raise (not the missing-target check)
    targets = TARGETS.assign(target2=["GPi", None, "STN", None])
    with pytest.raises(ValueError, match="more than one lead in non-UH studies \\['ug3003'\\]"):
        select_erna_signals(rows("ug3003", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]), targets)


def test_select_erna_signals_two_lead_rule_counts_only_the_kept_leads():
    #leads=("lead1",) on a non-UH table with lead2 channels: only one lead is included, so it passes
    targets = TARGETS.assign(target2=["GPi", None, "STN", None])
    out = select_erna_signals(rows("ug3003", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]), targets, leads=("lead1",))
    assert out["channel"].tolist() == ["lead1_c3-lead1_c2"]


def test_select_erna_signals_two_non_uh_studies_with_one_lead_each_pass():
    #the lead count is per study: lead1 in one study and lead2 in another is not two leads
    table = pd.concat([rows("ug3003", ["lead1_c3-lead1_c2"]), rows("ug9001", ["lead2_c3-lead2_c2"], stim_lead="lead2")])
    targets = TARGETS.assign(target2=["GPi", None, None, "STN"])
    out = select_erna_signals(table, targets)
    assert out["target"].tolist() == ["gpi", "stn"]


def test_select_erna_signals_non_uh_single_lead_takes_its_target():
    out = select_erna_signals(rows("ug3003", ["lead1_c3-lead1_c2"]), TARGETS)
    assert out["target"].tolist() == ["gpi"]
    assert out["stimulating"].tolist() == [True]


def test_select_erna_signals_raises_on_a_study_missing_from_targets():
    with pytest.raises(ValueError, match="uh3099"):
        select_erna_signals(rows("uh3099", ["lead1_c3-lead1_c2"]), TARGETS)


def test_select_erna_signals_raises_on_a_lead_the_study_has_no_target_for():
    #lead2 rows from a single-lead patient: a floating headstage, not a GPi recording
    with pytest.raises(ValueError, match="lead2"):
        select_erna_signals(rows("uh3019", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]), TARGETS)


def test_select_erna_signals_raises_on_a_missing_study_id():
    with pytest.raises(ValueError, match="study_id"):
        select_erna_signals(rows(["uh3021", None], ["lead1_c3-lead1_c2", "lead1_c4-lead1_c3"]), TARGETS)


def test_select_erna_signals_a_missing_study_id_is_not_matched_to_a_blank_study_in_targets():
    #pandas would join a missing key to a missing key and hand the row that study's target
    targets = pd.concat([TARGETS, pd.DataFrame({"study_id": [None], "target1": ["STN"], "target2": [None]})])
    with pytest.raises(ValueError, match="study_id"):
        select_erna_signals(rows([None], ["lead1_c3-lead1_c2"]), targets)


def test_select_erna_signals_raises_on_a_blank_target():
    #an empty CSV cell read as "" rather than missing
    targets = TARGETS.assign(target2=["GPi", "", "", ""])
    with pytest.raises(ValueError, match="uh3019"):
        select_erna_signals(rows("uh3019", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]), targets)


def test_select_erna_signals_raises_on_a_missing_stim_lead():
    #it would otherwise compare as not stimulating
    with pytest.raises(ValueError, match="stim_lead"):
        select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2", "lead1_c4-lead1_c3"], stim_lead=["lead1", None]),
                            TARGETS)


@pytest.mark.parametrize("stim_lead", ["Lead1", "", "lead 1", "stim2"])
def test_select_erna_signals_raises_on_a_blank_or_misspelled_stim_lead(stim_lead):
    with pytest.raises(ValueError, match="stim_lead"):
        select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2"], stim_lead=stim_lead), TARGETS)


def test_select_erna_signals_raises_on_a_stim_lead_missing_in_a_nullable_string_column():
    #pandas' nullable strings compare a missing value as missing, not False
    stim_lead = pd.array(["lead1", pd.NA], dtype="string")
    with pytest.raises(ValueError, match="stim_lead"):
        select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2", "lead1_c4-lead1_c3"], stim_lead=stim_lead), TARGETS)


def test_select_erna_signals_raises_on_a_study_listed_twice_in_targets():
    with pytest.raises(ValueError):
        select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2"]), pd.concat([TARGETS, TARGETS]))


def test_select_erna_signals_keeps_columns_index_and_order_and_leaves_the_input_alone():
    table = rows("uh3021", ["lead2_c3-lead2_c2", "lead1_c5-lead1_c2", "lead1_c3-lead1_c2"], depth="depth1",
                 stim_contact="stim3").set_index(pd.Index([30, 20, 10]))
    before = table.copy()
    out = select_erna_signals(table, TARGETS)
    pd.testing.assert_frame_equal(table, before)
    assert out.index.tolist() == [30, 10]
    assert out["value"].tolist() == [0.0, 2.0]
    assert out.columns.tolist() == ["study_id", "channel", "stim_lead", "value", "depth", "stim_contact", "lead",
                                    "target", "stimulating"]


def test_select_erna_signals_does_not_bring_in_other_case_table_columns():
    out = select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2"]), TARGETS)
    assert "implant" not in out.columns and "target1" not in out.columns and "target2" not in out.columns


def test_select_erna_signals_replaces_old_label_columns():
    table = rows("uh3021", ["lead1_c3-lead1_c2"], lead="x", target="x", stimulating="x")
    out = select_erna_signals(table, TARGETS)
    assert out[["lead", "target", "stimulating"]].values.tolist() == [["lead1", "stn", True]]


def test_select_erna_signals_no_erna_channel_gives_an_empty_table():
    out = select_erna_signals(rows("uh3021", ["dbs_3_2", "dbs_8_567"]), TARGETS)
    assert out.empty


def test_select_erna_signals_works_with_categorical_targets():
    #target1 and target2 categorical with different categories
    targets = TARGETS.astype({"target1": "category", "target2": "category"})
    out = select_erna_signals(rows("uh3021", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]), targets)
    assert out["target"].tolist() == ["stn", "gpi"]


def test_select_erna_signals_works_with_categorical_columns():
    table = rows("uh3021", ["lead1_c3-lead1_c2", "lead2_c3-lead2_c2"]).astype(
        {"study_id": "category", "channel": "category", "stim_lead": "category"})
    out = select_erna_signals(table, TARGETS)
    assert out["target"].tolist() == ["stn", "gpi"]
    assert out["stimulating"].tolist() == [True, False]


def test_zscore_end_ignores_samples_without_a_value():
    #a row with no values (left out) running later than every real sample, and a NaN tail, don't move the post window
    t = np.arange(-2, 30, 0.02)
    rng = np.random.default_rng(3)
    def rows(channel, times, values):
        return pd.DataFrame({"study_id": "s", "depth": "d", "stim_contact": "stim2", "channel": channel,
                             "condition": "single", "time_ms": times, "value": values})
    real = rows("a", t, rng.standard_normal(len(t)))
    late = np.arange(-2, 40, 0.02)
    empty = rows("b", late, np.full(len(late), np.nan))
    tail = rows("c", late, np.where(late < 30, rng.standard_normal(len(late)), np.nan))
    m1, s1 = zscore_baselines(pd.concat([real, tail.assign(value=tail["value"].where(tail["time_ms"] < 30))]))
    m2, s2 = zscore_baselines(pd.concat([real, empty, tail]))
    assert m2.drop(("s", "d", "stim2", "b"), errors="ignore").equals(m1)
    assert s2.equals(s1)



def test_zscore_baselines_with_no_pre_window_uses_the_post_window_alone():
    #stage 2 (epochs from -1 ms): pre=() gives each channel its post window mean and the SD pooled from the post windows
    rng = np.random.default_rng(3)
    times = np.arange(-1.0, 10.0, 0.5)
    parts = []
    for channel, level in (("a", 1.0), ("b", -2.0)):
        values = level + rng.standard_normal(len(times))
        parts.append(pd.DataFrame({"study_id": "s", "depth": "rec/stim3", "stim_contact": "stim3", "channel": channel,
                                   "condition": "single", "time_ms": times, "value": values}))
    table = pd.concat(parts, ignore_index=True)
    means, sds = zscore_baselines(table, pre=(), post_ms=5)
    post = table[table["time_ms"] > 9.5 - 5]
    assert means[("s", "rec/stim3", "stim3", "a")] == pytest.approx(post[post["channel"] == "a"]["value"].mean())
    assert means[("s", "rec/stim3", "stim3", "b")] == pytest.approx(post[post["channel"] == "b"]["value"].mean())
    ss = sum(((g - g.mean()) ** 2).sum() for _, g in post.groupby("channel")["value"])
    assert sds[("s", "rec/stim3")] == pytest.approx(np.sqrt(ss / (len(post) - 2)))
    #the default pre window has no samples before -1 ms: every mean NaN, as hers
    assert zscore_baselines(table)[0].isna().all()


def test_select_erna_signals_takes_the_stage_2_names_when_asked():
    table = pd.DataFrame({"study_id": "uh1", "stim_lead": "lead1",
                          "channel": ["lead1_c2-lead1_c3", "lead1_c3-lead1_c2", "lead1_c8-lead1_c567"]})
    targets = pd.DataFrame([{"study_id": "uh1", "target1": "STN", "target2": ""}])
    assert list(erna_module.select_erna_signals(table, targets)["channel"]) == ["lead1_c3-lead1_c2",
                                                                               "lead1_c8-lead1_c567"]
    stage2 = erna_module.select_erna_signals(table, targets, pairs=erna_module.STAGE2_ERNA_PAIRS)
    assert list(stage2["channel"]) == ["lead1_c2-lead1_c3", "lead1_c8-lead1_c567"]
