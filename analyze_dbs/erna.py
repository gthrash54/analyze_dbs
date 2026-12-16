"""ERNA measures from post-processed waveforms, following Sarah's incrementingExperiment_pull_wave_parameters.m:
latencies, peak-to-trough amplitudes, frequency, RMS and the coastline burst index, measured 3-20 ms after the
artifact peak (time 0, sample 98 of the post-processed waveform)."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
import pandas as pd


class UnmeasurableWaveform(ValueError):
    """
    Raised when a waveform's own data can't be measured: it doesn't cover the ERNA window, it has a NaN or infinite
    value inside it, or it has a flat-topped peak. erna_measures turns this into a "reason" in the row and carries on.
    Any other error means a mistake in the call (wrong shape, mismatched lengths, a broken time axis) or a bug, and
    still stops the run. It is a kind of ValueError, so code that catches ValueError catches it too.
    """


def time_axis_ms(n_samples, fs, t0_ms=-2.0):
    """
    The time of every sample of a waveform, in ms from time 0 (the artifact peak in stage 1).
    Stage 1 (the default, t0_ms=-2.0): preprocess_dbs trims each channel so the (rounded) artifact peak sits at sample
    98 counted from 0, which is round(0.002*fs) at 48.8 kHz. That sample is time 0; the samples before it are negative.
    Stage 2 (BrainVision) epochs start 1 ms before time 0, so pass t0_ms=-1.0.
    Time 0 is put exactly on a sample, number round(-t0_ms/1000*fs) (a waveform shorter than that just never reaches
    it). So the first sample is exactly t0_ms only when
    that many ms is a whole number of samples: at 48.8 kHz the stage 1 axis starts at -2.007 ms, not -2.
    An exact half rounds up, as MATLAB's round does (Python's own round would send 2.5 to 2).
    This only rebuilds the axis from a length and a rate. Where the pipeline that made the waveform knows its real
    time axis (stage 2 especially), pass that one on instead.
    Input:
    n_samples: how many samples the waveform has (2295 for a full stage 1 one at 48.8 kHz)
    fs: sampling freq in Hz, the true one (48828.125 for stage 1), not Sarah's rounded 48828
    t0_ms: roughly when the waveform starts, in ms from time 0. Zero or negative
    Returns: a 1-D array, n_samples long, of times in ms
    Raises ValueError if t0_ms is above 0 (the waveform would start after time 0).
    """
    if t0_ms > 0:
        raise ValueError(f"t0_ms is {t0_ms}; the waveform has to start at or before time 0")
    samples = np.arange(0,n_samples) # 0, 1, 2, ... one per sample
    time_zero = int(np.floor(-t0_ms/1000*fs + 0.5)) # the sample at time zero: 98 for stage 1 at 48.8 kHz
    time_ms = (samples - time_zero)/fs * 1000 # make samples count from artifact peak in ms
    return time_ms


def lowpass_600(segment, fs):
    """
    Sarah's 600 Hz low-pass for the ERNA measures (incrementingExperiment_pull_wave_parameters.m:577-583): a
    4th-order Butterworth run forwards and backwards (filtfilt), so the filter itself adds no time delay.
    padlen=12 makes scipy pad the ends the way MATLAB's filtfilt does (3 x the filter order); scipy's own default (15)
    gives different values near the edges.
    One deliberate difference from Sarah: she designs the filter with fs rounded to 48828 (M:575); this uses the fs
    it is given.
    Input:
    segment: 1-D signal, already cut to the window to measure (it needs more than 12 samples)
    fs: sampling freq in Hz
    Returns: the filtered signal, same length (a new array)
    """
    b, a = butter(4, 600, 'lowpass', fs=fs,output='ba') # 'ba' form, as hers; passing fs lets the cutoff be in Hz
    filtered_segment = filtfilt(b, a, segment, padlen=12) # padlen=12 matches MATLAB's filtfilt
    return filtered_segment


def filtered_erna_window(signal, times, fs, t1=3, t2=20):
    """
    Cuts one post-processed waveform to the ERNA window, t1 to t2 ms after time 0 (3 to 20 ms by default, both ends
    included), then low-passes it at 600 Hz. Sarah cuts first and filters second (M:582-583), so the filter's edge
    effects sit at the window's two ends; the order is kept to match her.
    The caller passes the time axis, so the same function serves stage 1 and stage 2 (see time_axis_ms).
    Input:
    signal: one post-processed channel (1-D), e.g. a row from postprocess_condition
    times: the time of each sample of signal in ms from time 0, e.g. time_axis_ms(len(signal), fs)
    fs: sampling freq in Hz
    t1, t2: the window's start and end in ms
    Returns: the window's times in ms, and the filtered signal over that window (830 samples each for 3 to 20 ms at
    48.8 kHz)
    Raises UnmeasurableWaveform (a ValueError) when the waveform's data can't be measured: it is empty, it doesn't
    cover the window to within one sample at each end (e.g. a burst_1..9 average, which stops before 20 ms), or it
    has a NaN or infinite value inside the window (one outside the window doesn't matter).
    Raises a plain ValueError for a mistake in the call: signal or times not 1-D, different lengths, t1 not before
    t2, a gap, NaN or wrong spacing anywhere in times, or a window too short to filter.
    """
    signal = np.asarray(signal)
    t = np.asarray(times)
    #fail loudly: a channels x time array would be filtered along the wrong direction without a word
    if signal.ndim != 1 or t.ndim != 1:
        raise ValueError(f"signal and times have to be 1-D (one channel); got shapes {signal.shape} and {t.shape}")
    #fail loudly: a mask from a times array of another length would pick the wrong samples or error unclearly
    if len(signal) != len(t):
        raise ValueError(f"signal has {len(signal)} samples but times has {len(t)}")
    if not t1 < t2:
        raise ValueError(f"the window start ({t1} ms) has to be before its end ({t2} ms)")
    if len(t) == 0:
        raise UnmeasurableWaveform(f"the signal is empty, too short for the {t1} to {t2} ms window")
    #fail loudly: the filter treats neighbouring samples as one sample period apart. A gap, a NaN or an axis made
    #with another sampling rate would break that silently
    one_sample_ms = 1000/fs
    #(0.1% leeway: plenty for rounding in the times, far less than a missing sample or another sampling rate)
    if not np.all(np.isfinite(t)) or not np.allclose(np.diff(t), one_sample_ms, rtol=1e-3, atol=0):
        raise ValueError(f"times has to step evenly by one sample ({one_sample_ms:.5f} ms at fs={fs}), with no gaps "
                         f"or NaN")
    #fail loudly: a waveform that stops early would otherwise be measured over a shorter window without a word.
    #One sample of slack, because the samples rarely land exactly on t1 and t2 (less a sliver, so rounding error in
    #the sums can't let a missing edge sample through)
    slack_ms = one_sample_ms * (1 - 1e-6)
    if t[0] >= t1 + slack_ms or t[-1] <= t2 - slack_ms:
        raise UnmeasurableWaveform(f"the signal covers {t[0]:.3f} to {t[-1]:.3f} ms, too short for the {t1} to {t2} "
                                   f"ms window")
    window = (t1 <= t)  & (t <= t2) # True for the samples from t1 to t2 ms
    #fail loudly: the filter pads each end with 12 samples taken from the signal, so it needs more than 12
    if np.count_nonzero(window) <= 12:
        raise ValueError(f"the {t1} to {t2} ms window holds {np.count_nonzero(window)} samples; the 600 Hz filter "
                         f"needs more than 12")
    windowed_time = t[window]
    windowed_signal = signal[window]
    #fail loudly: one NaN would spread through the filter, give a NaN RMS and no peaks at all, which reads as "no ERNA"
    if not np.all(np.isfinite(windowed_signal)):
        raise UnmeasurableWaveform(f"the signal has NaN or infinite values inside the {t1} to {t2} ms window")
    filtered_window = lowpass_600(windowed_signal,fs) # cut first, then filter (her order)
    return windowed_time, filtered_window


def erna_rms(signal, times, fs):
    """
    Sarah's rms_20 (M:604, 626): the root mean square of the 600 Hz low-passed signal from 3 to 20 ms after time 0
    (the artifact peak in stage 1). It is measured on the filtered signal, not the post-processed one (open question
    Q3). This is the stage 1 measure; Sarah's stage 2 script used a different filter and window, not ported here.
    Input:
    signal: one post-processed channel (1-D)
    times: the time of each sample of signal in ms from time 0, e.g. time_axis_ms(len(signal), fs)
    fs: sampling freq in Hz
    Returns: one number, in the signal's units (volts from preprocess_dbs; Sarah's tables are in mV)
    Raises ValueError for anything filtered_erna_window refuses, e.g. a waveform that stops before 20 ms.
    """
    _, filtered_signal = filtered_erna_window(signal, times, fs) # the window's times aren't needed here
    rms = np.sqrt(np.mean(filtered_signal**2))
    return rms


def find_extrema(times, filtered, fs):
    """
    Finds the peaks and troughs of the filtered ERNA window and lists them in time order, as Sarah does with findpeaks
    on the signal and on its negative (M:586-594). A peak is a sample higher than both neighbours (or a flat top
    with lower samples on both sides), a trough the same upside down; the first and last samples are never either.
    Two peaks (or two troughs) can't be closer than a 600 Hz wave allows: Sarah's MinPeakDistance = round(fs/600), 81
    samples (1.66 ms) at 48.8 kHz. MATLAB keeps peaks MORE than 81 apart and scipy keeps peaks AT LEAST `distance`
    apart, so scipy gets 82. Where two are too close, the taller peak (deeper trough) is kept. The rule is applied to
    peaks and to troughs separately: a peak and a trough can be any distance apart.
    Nothing else filters them (no height or prominence), so small wiggles count. Sarah's later rules (alternation,
    gaps, the first extremum by 7 ms) do the weeding.
    Two differences from MATLAB:
    - The detector. On a flat-topped peak scipy picks the middle sample and MATLAB the leftmost, and when two
      equally tall peaks are too close MATLAB keeps the earlier one while scipy doesn't promise which. Both need
      neighbouring or competing samples to be exactly equal, which should be very rare in a low-pass filtered
      signal, so no MATLAB-style peak finder was written (decided 2026-11-24). Instead this function refuses any
      signal with a flat-topped peak or flat-bottomed trough. Two separate, exactly equal peaks closer than the
      minimum distance are NOT caught; only the comparison with her outputs would show one.
    - The times. These are the true sample times. Sarah rebuilds each time from the frame number with her rounded fs
      and rounds it to 0.01 ms (M:589-594), so an extremum at 7.004 ms here is 7.00 in her table. That matters for
      her "first extremum after 7 ms" and "gap over 3.3 ms" rules. Decided 2026-11-23: keep the true sample times
      and let the comparison with her outputs name the rows her rounding explains (on the list for Walker).
    Input:
    times: the time of each sample in ms, e.g. the first output of filtered_erna_window
    filtered: the 600 Hz low-passed signal over the same samples (1-D), e.g. its second output
    fs: sampling freq in Hz (sets the minimum distance)
    Returns three arrays, one entry per extremum, in time order (all empty if there are none):
    - the times in ms
    - the values, in the signal's units (troughs keep their real sign, usually negative)
    - the kinds, "peak" or "trough"
    Raises UnmeasurableWaveform (a ValueError) if any peak has a flat top or any trough a flat bottom (two or more
    exactly equal samples).
    """
    #fail loudly: scipy would put a flat-topped peak at its middle and MATLAB at its left edge. plateau_size=2 asks
    #scipy for only the peaks whose top is 2 or more samples wide; a real filtered signal has none
    for flipped, what in ((filtered, "peak with a flat top"), (-filtered, "trough with a flat bottom")):
        flat_positions, _ = find_peaks(flipped, plateau_size=2)
        if len(flat_positions) > 0:
            raise UnmeasurableWaveform(f"the signal has a {what} at sample {flat_positions[0]} ({times[flat_positions[0]]:.3f} "
                             f"ms): scipy and MATLAB can place it differently, so it isn't measured")
    #Sarah's MinPeakDistance is round(fs/600) = 81 samples; +1 because scipy's rule is "at least", MATLAB's "more than".
    #floor(x + 0.5) rounds an exact half up, as MATLAB's round does (Python's round would send 42.5 to 42)
    min_distance = int(np.floor(fs/600 + 0.5))+1
    peak_positions, _ = find_peaks(filtered, distance=min_distance) #positions in filtered; the _ is unused extras
    peak_times, peak_values = times[peak_positions], filtered[peak_positions]
    #find_peaks only finds tops, so flip the signal: its tops are the troughs. The positions are the same either way
    trough_positions, _ = find_peaks(-filtered, distance=min_distance)
    trough_times, trough_values = times[trough_positions], filtered[trough_positions] #read from the unflipped signal
    #one list of everything: all the peaks, then all the troughs
    all_times, all_values = np.concat((peak_times, trough_times)), np.concat((peak_values, trough_values))
    all_kinds = np.array(["peak"]*len(peak_positions) + ["trough"]*len(trough_positions), dtype=str)
    #the positions that put the times in order; reading all three arrays with them keeps each value and kind with its
    #own time. "stable" keeps peaks ahead of troughs if two times were ever equal
    time_order = np.argsort(all_times, kind="stable")
    extrema_times, extrema_values, extrema_kinds = all_times[time_order], all_values[time_order], all_kinds[time_order]
    return extrema_times, extrema_values, extrema_kinds


def truncate_extrema(times, values, kinds, max_gap_ms=3.3, first_max_ms=7.0):
    """
    Keeps only the extrema Sarah counts as the ERNA (M:601-617), from find_extrema's time-ordered list.
    Two rules, in her order:
    1. No ERNA at all if there are fewer than 2 extrema, or the first one comes after 7 ms (first_max_ms). Nothing is
       kept. An extremum at exactly 7 ms is still in time.
    2. Otherwise walk down the list and stop at the first extremum that is the same kind as the one before it (two
       peaks or two troughs in a row), or more than 3.3 ms after it (max_gap_ms; her comment calls this 150 Hz).
       That one and everything after it are dropped, even if later ones behave again. A gap of exactly 3.3 ms is
       still fine.
    Both limits get a sliver of leeway (a billionth of a ms), so a time that sits exactly on a limit isn't pushed
    over it by rounding error in the subtraction (8.3 - 5.0 comes out as 3.3000000000000007).
    The first extremum is never dropped by rule 2, so the result can be a single extremum.
    One difference from Sarah: these are the true sample times. She applies both rules to times rebuilt with her
    rounded fs and rounded to 0.01 ms, so an extremum at 7.004 ms passes her rule 1 and fails here (see find_extrema;
    on the list for Walker).
    Input:
    times: the extrema times in ms, in time order
    values: their values
    kinds: "peak" or "trough" for each
    max_gap_ms: the longest allowed time between one extremum and the next
    first_max_ms: the latest the first extremum may come
    Returns: the times, values and kinds that are kept, as arrays (the front of each input, possibly all of it or
    none of it). They share memory with the inputs when those are arrays; they are not copies.
    """
    #plain lists would compare as two whole lists below (one True or False for everything), so make them arrays
    times, values, kinds = np.asarray(times), np.asarray(values), np.asarray(kinds)
    leeway_ms = 1e-9 #far below one sample; only there to absorb rounding error at an exact limit
    #rule 1. The length is checked first, so an empty list never reaches times[0]
    if len(times) < 2 or times[0] > first_max_ms + leeway_ms:
        return times[:0], values[:0], kinds[:0]
    #rule 2. True where an extremum is a different kind from the one BEFORE it and within max_gap_ms of it. One slot
    #shorter than the inputs: slot 0 is about extremum 1
    follows_rules_mask = (kinds[1:] != kinds[:-1]) & (np.diff(times) <= max_gap_ms + leeway_ms)
    breaks = np.flatnonzero(~follows_rules_mask) #the slots where a rule is broken
    if len(breaks) == 0: #nothing breaks the rules: keep them all
        return times, values, kinds
    #slot 0 of the mask is about extremum 1, so a break at slot b means extremum b+1 is the bad one: keep 0..b
    n_keep = breaks[0] + 1
    return times[:n_keep], values[:n_keep], kinds[:n_keep]


def _fixed_slots(numbers, n_slots):
    """
    Puts numbers into a box of exactly n_slots slots: the first n_slots of them if there are more, blanks (NaN) after
    them if there are fewer. An array can't grow, so the box is made full-size first and the numbers copied into its
    front. Returns the box (a new array; numbers isn't changed).
    """
    box = np.full(n_slots, np.nan)
    n_stored = min(n_slots, len(numbers)) #how many fit: all of them, or n_slots if there are more
    box[:n_stored] = numbers[:n_stored]
    return box


def wave_parameters(times, values, max_peaks=8):
    """
    Sarah's wave measures from the extrema truncate_extrema kept (M:620-634).
    - Latencies: the time of every other extremum, starting with the first. So they are peak times if a peak came
      first and trough times if a trough did (open question Q5).
    - Amplitudes: the size of the swing from each of those extrema to the next one (1st to 2nd, 3rd to 4th, ...).
    - Inter-peak intervals: the time from each latency to the next, so one full cycle each.
    - Number of peaks: how many latencies there are.
    - Average frequency: 1000 / the mean interval, in Hz. NaN when there are fewer than 2 latencies. Sarah rounds it
      to a whole Hz; this doesn't. Against her tables expect up to 0.5 Hz from that rounding, and sometimes a little
      more because her intervals come from times rounded to 0.01 ms (e.g. a true 299.56 Hz is 299 in her table).
    - Duration: the time of the last latency, counted from time 0, not from the first latency (Q5).
    The number of peaks, the frequency and the duration use EVERY latency (every odd-numbered kept extremum; a
    trailing even one affects none of them). Only what is stored is capped.
    No extrema at all (truncate_extrema kept nothing) is not an error: 0 peaks and everything else NaN.
    Sarah stores 4 latencies, 4 amplitudes and 3 intervals; this stores max_peaks, max_peaks and max_peaks - 1, with
    max_peaks 8 by default (Garrett, 2026-11-24; on the list for Walker).
    The first 4 latencies, 4 amplitudes and 3 intervals are the ones she stores, so comparisons with her tables use
    those. Most waveforms have fewer than 8, so slots 5-8 are usually blank: never drop a row because they are (Q8).
    Input:
    times: the kept extrema times in ms, in time order, e.g. the first output of truncate_extrema
    values: their values, e.g. its second output
    max_peaks: how many latencies and amplitudes to store (and one fewer intervals). At least 1
    Returns, in this order:
    - latencies: exactly max_peaks slots, in ms, NaN where there was no extremum
    - amplitudes: exactly max_peaks slots, in the values' units, NaN where there was none
    - inter-peak intervals: exactly max_peaks - 1 slots, in ms, NaN where there was none
    - number of peaks
    - average frequency in Hz
    - duration in ms
    Raises ValueError if max_peaks is below 1.
    """
    if max_peaks < 1:
        raise ValueError(f"max_peaks is {max_peaks}; it has to be at least 1")
    all_latencies = times[::2] #every other extremum from the first ([::2]: the 3rd number is the step)
    all_amplitudes = np.abs(np.diff(values))[::2] #every swing between neighbours, then every other one
    all_intervals = np.diff(all_latencies) #time between one latency and the next
    #these use ALL the latencies, not the stored ones: the stored arrays have blanks and a fixed length
    n_peaks = len(all_latencies)
    #with 0 or 1 latency there are no intervals to average: say NaN directly, so np.mean isn't asked to average nothing
    if len(all_intervals) == 0:
        average_frequency = np.nan
    else: average_frequency = 1000/np.mean(all_intervals) # Hz from mean interval in ms
    #what gets stored: fixed-length arrays, blank (NaN) where there was nothing. One fewer interval than latencies
    latencies = _fixed_slots(all_latencies, max_peaks)
    amplitudes = _fixed_slots(all_amplitudes, max_peaks)
    inter_peak_intervals = _fixed_slots(all_intervals, max_peaks - 1)
    #the last latency, read from the full list (the stored box usually ends in blanks). NaN if there are no latencies
    if len(all_latencies) == 0:
        duration = np.nan
    else: duration = all_latencies[-1]
    
    return latencies, amplitudes, inter_peak_intervals, n_peaks, average_frequency, duration


def erna_measures(signal, times, fs, max_peaks=8):
    """
    Every ERNA measure for one post-processed waveform, as one row of a table: Sarah's erna params for one signal
    (incrementingExperiment_pull_wave_parameters.m:541-643). It runs, in order: filtered_erna_window (3-20 ms,
    600 Hz low-pass), the RMS of that window, find_extrema, truncate_extrema and wave_parameters.
    A waveform that can't be measured doesn't stop a cohort run. Its measures are NaN and "reason" says why:
    - the trace doesn't cover 3 to 20 ms (to within one sample; e.g. burst_1..9), or has a NaN or infinite value
      inside that window: everything NaN, with filtered_erna_window's message
    - a flat-topped peak or flat-bottomed trough: the RMS is kept (it was measured first), the peak measures are NaN,
      with find_extrema's message
    - no ERNA (fewer than 2 extrema, or the first after 7 ms): measured, so n_peaks is 0 and the RMS is kept, as in
      Sarah's table; the other peak measures are NaN, with a "no ERNA" reason
    n_peaks is NaN when the waveform was never measured and 0 when it was measured and had no ERNA.
    Not given a reason: measures a short ERNA simply doesn't have. One kept extremum has a latency and duration but
    no amplitude, interval or frequency; two have one amplitude but no interval or frequency (as in Sarah's code).
    Only UnmeasurableWaveform is caught. A mistake in the call (mismatched lengths, a 2-D array, a broken time
    axis) or a bug raises a different error and stops the run, so it can't hide as a "reason".
    Units: the RMS and amplitudes are in the signal's units (volts from preprocess_dbs; Sarah's tables are in mV).
    Stage 2: pass the epoch's real time axis (it starts at -1 ms, not -2). The measures are the stage 1 ones
    (3-20 ms, 600 Hz low-pass); Sarah's stage 2 script measured differently, and that profile is still to decide.
    Every row has the same keys whatever happens, so a list of rows becomes a table with pandas.DataFrame(rows).
    Input:
    signal: one post-processed channel (1-D), e.g. a row from preprocess_dbs' postprocess_condition
    times: the time of each sample in ms from time 0, e.g. time_axis_ms(len(signal), fs) for stage 1
    fs: sampling freq in Hz
    max_peaks: how many latencies and amplitudes to store (one fewer intervals). 8 by default; Sarah stores 4 (on
        the list for Walker; see wave_parameters)
    Returns: a dict with rms, reason, n_peaks, freq (Hz), duration (ms), then latencies_1..max_peaks (ms),
    amplitudes_1..max_peaks (signal units) and intervals_1..max_peaks-1 (ms). 28 keys with the default max_peaks.
    Raises ValueError if max_peaks is below 1 (a mistake in the call, so it isn't turned into a reason).
    """
    if max_peaks < 1:
        raise ValueError(f"max_peaks is {max_peaks}; it has to be at least 1")
    #every measure starts missing; whatever gets measured below replaces its NaN
    row = {"rms": np.nan, "reason": "", 'n_peaks':np.nan, 'freq':np.nan, 'duration':np.nan}
    #the stored arrays start as boxes of NaN too, so a waveform that is never measured still gets every column
    lats = _fixed_slots(np.array([]), max_peaks)
    amps = _fixed_slots(np.array([]), max_peaks)
    ipis = _fixed_slots(np.array([]), max_peaks-1)
    try:
        #raises if the trace doesn't cover 3 to 20 ms (or its times are broken): then nothing is measured
        window_times, window_signal = filtered_erna_window(signal=signal, times=times, fs=fs)
        #RMS first, so it is kept even if the peak finding below fails
        row['rms'] = np.sqrt(np.mean(window_signal**2))
        #find_extrema raises on a flat-topped peak. Its three outputs feed truncate_extrema directly (the *)
        extrema_times, values, _ = truncate_extrema(*find_extrema(window_times, window_signal, fs))
        #the arrays replace the NaN boxes; the three single numbers go straight into the row
        lats, amps, ipis, row['n_peaks'], row['freq'], row['duration'] = wave_parameters(extrema_times, values,
                                                                                          max_peaks=max_peaks)
    except UnmeasurableWaveform as err: #only "this waveform can't be measured"; other errors are bugs and must stop
        row['reason'] = str(err) #the message, as text, for the table
    #one column per stored value: latencies_1, latencies_2, ... (measured values, or the NaN boxes)
    for name, array in (("latencies", lats),("amplitudes", amps), ("intervals", ipis)):
        for k, a in enumerate(array, start=1):
            row[f"{name}_{k}"] = a
    #measured but nothing counted as ERNA: nothing raised, so say why the peak measures are missing
    if row['n_peaks'] == 0:
        row["reason"] = "no ERNA: fewer than 2 extrema or the first is after 7 ms"
    return row


def coastline_index(signal, times, t1=3, t2=20, noise_ms=7, end_ms=None):
    """
    Sarah's coastline burst index (incrementingExperiment_pull_wave_parameters.m:486-538, with
    coastlineCumsumByGroup.m and coastlineSlopeByGroup.m): how much the signal moves up and down from t1 to t2 ms,
    minus what noise alone would add over that many steps.
        coastline index = sum of |step| over t1..t2  -  (number of steps) x (mean |step| over the noise window)
    A step is the change from one sample to the next. Both windows are cut first and the steps taken inside them, so
    no step crosses a window edge. The noise window is the last noise_ms of the epoch, (end_ms - noise_ms, end_ms].
    Her "slope" is that mean step size, not a fitted line.
    It uses the post-processed signal itself, not the 600 Hz low-passed one that the RMS and the peaks use.
    The sum of steps is the total up-and-down distance, so for a steady wave it is about 4 x amplitude x frequency x
    duration: one number for how much ERNA there is, with no peak-picking.
    Method notes (hers, copied as they are):
    - end_ms: she takes the latest time across every signal of that subject and condition, in all tables, not each
      signal's own end. The caller has to work that out and pass it. Without it, this signal's last time is used.
    - When the noise window holds fewer than 2 samples (e.g. end_ms is more than noise_ms past this signal's last
      time), there is no step to average and the index is NaN, as in her code. NaN here carries no reason.
    - The correction assumes noise adds its full mean step to every step. Where the signal is moving it adds less,
      so the index is biased low, more so in noisier recordings (synthetic tests only, on the list for Walker with
      the smoothing note). It is not clamped here. Her R code later sets negative values to 0.0001.
    Stage 2: pass the epoch's real time axis. The default noise window (the last 7 ms) is a stage 1 choice. A short
    BrainVision epoch would put it over the response or next to the next pulse's artifact, so stage 2 needs its own
    noise window from its measure profile (still to decide).
    Units: the signal's (volts from preprocess_dbs. Her tables are in mV, or z units for the z-scored signal).
    Input:
    signal: one post-processed channel (1-D), e.g. a row from postprocess_condition
    times: the time of each sample in ms from time 0, rising, e.g. time_axis_ms(len(signal), fs)
    t1, t2: the response window in ms, both ends included
    noise_ms: the length of the noise window at the end of the epoch, in ms
    end_ms: where the noise window ends, in ms (see above). None means times[-1]
    Returns: the coastline index, one number (NaN when the noise window has fewer than 2 samples)
    Raises UnmeasurableWaveform (a ValueError) when the waveform doesn't cover t1 to t2 (to within one sample), has
    fewer than 2 samples in that window, or has a NaN or infinite value in either window. Raises a plain ValueError
    for a mistake in the call: signal and times not 1-D or of different lengths, times with a NaN, a gap or uneven
    steps, t1 not before t2, or noise_ms or end_ms not a finite number (noise_ms above 0).
    Differences from her code: she would measure a trace that stops before t2 over whatever is there, and skip NaN
    steps. Every condition she measured covers 3 to 20 ms, so this refuses instead of measuring a shorter stretch.
    """
    signal = np.asarray(signal, dtype=float)
    times = np.asarray(times, dtype=float)
    #fail loudly: mistakes in the call, not properties of the waveform
    if signal.ndim != 1 or times.ndim != 1 or len(signal) != len(times):
        raise ValueError(f"signal and times have to be 1-D and the same length. Got shapes {signal.shape} and "
                         f"{times.shape}")
    if not t1 < t2:
        raise ValueError(f"the window start ({t1} ms) has to be before its end ({t2} ms)")
    if not (np.isfinite(noise_ms) and noise_ms > 0) or (end_ms is not None and not np.isfinite(end_ms)):
        raise ValueError(f"noise_ms has to be a finite number above 0 and end_ms finite (or None). Got {noise_ms} and "
                         f"{end_ms}")
    #a NaN or a gap in times would drop samples from a window and let a step jump across the hole
    steps_ms = np.diff(times)
    if (not np.all(np.isfinite(times)) or np.any(steps_ms <= 0)
            or (len(steps_ms) > 0 and not np.allclose(steps_ms, steps_ms[0], rtol=1e-3, atol=0))):
        raise ValueError("times has to rise by the same step from each sample to the next, with no gaps or NaN")
    #fail loudly: a waveform that stops early would get a coastline over a shorter stretch without a word. One sample
    #of slack, as in filtered_erna_window (less a sliver, so rounding error can't let a missing edge sample through)
    slack_ms = (times[1] - times[0]) * (1 - 1e-6) if len(times) > 1 else 0
    if len(times) < 2 or times[0] >= t1 + slack_ms or times[-1] <= t2 - slack_ms:
        covers = "is too short" if len(times) < 2 else f"covers {times[0]:.3f} to {times[-1]:.3f} ms"
        raise UnmeasurableWaveform(f"the signal {covers}, too short for the {t1} to {t2} ms coastline window")
    mask = (times >= t1) & (times <= t2)
    #fail loudly: a custom window holding 0 or 1 samples has no steps and would give 0 without a word
    if np.count_nonzero(mask) < 2:
        raise UnmeasurableWaveform(f"the {t1} to {t2} ms window holds {np.count_nonzero(mask)} samples, and a coastline "
                                   f"needs at least 2")
    step_sizes = np.abs(np.diff(signal[mask])) #each step's size, direction ignored
    n_step_sizes = len(step_sizes) #one fewer than the samples in the window
    step_sizes_sum = step_sizes.sum() #total up-and-down distance over the window
    if end_ms is None:
        end_ms = times[-1] #this signal's own end (her code uses the latest end across signals: pass it as end_ms)
    #strict start, inclusive end, as in her code: a window exactly noise_ms long
    noise_window = (times > end_ms - noise_ms) & (times <= end_ms)
    #fail loudly: one NaN would make the index NaN with no reason given
    if not (np.all(np.isfinite(signal[mask])) and np.all(np.isfinite(signal[noise_window]))):
        raise UnmeasurableWaveform("the signal has NaN or infinite values inside the coastline or noise window")
    #fewer than 2 samples: no step to average. NaN, as in her code, and without numpy's "mean of empty slice" warning
    if np.count_nonzero(noise_window) < 2:
        return np.nan
    average_step_size_noise = np.mean(np.abs(np.diff(signal[noise_window])))
    #what noise alone would add over this many steps comes off the total
    coastline_idx = step_sizes_sum - n_step_sizes * average_step_size_noise
    return coastline_idx


def zscore_baselines(table, pre=(-2,-1), post_ms=5, baseline_condition="single"):
    """
    The baseline for z-scoring (Sarah's z-score, incrementingExperiment_pull_wave_parameters.m:346-370, changed to
    option B from the Walker list, Q4): a zero for each channel and one ruler for each subject and depth, taken from
    the single pulses only (baseline_condition) and used for every condition.
        z = (value - channel mean) / pooled SD          (apply_zscore does this step)
    The baseline comes from stretches with no response: the pre window (pre[0] < t < pre[1] ms, both ends left out,
    as hers) and the post window (end - post_ms < t <= end, as hers), where end is the subject's latest single-pulse
    time in the table that has a value (a missing value is not a sample: her tables hold none).
    - Channel mean: one per (study_id, depth, stim_contact, channel), the average of its pre window mean and its post
      window mean. With no post samples it is the pre mean alone (her mean skips a missing post mean). With no pre
      samples it is NaN, as in her code (her left join drops a group with no pre rows). A pre window of only missing
      values gives NaN too, where her mean would fall back on the post mean. A channel with no samples in either
      window is left out. A channel whose epoch ends inside the post window has only its last few
      samples there, and their mean still counts for half of its zero.
    - Pooled SD: one per (study_id, depth). Each window of each channel gives its sample variance (N-1, like her
      std) around its own mean, and these are pooled, weighted by their degrees of freedom:
          sqrt( sum((n - 1) x var) / sum(n - 1) )
      A window with one sample has no variance and adds nothing. A channel with no pre samples still adds its post
      window. NaN when no window at that depth has 2 or more samples.
    Single pulses only (baseline_condition="single", Garrett's choice, 2026-12-01), and one baseline for every condition (his choice, 2026-11-29:
    a pair-versus-single ratio then reflects the response, not each condition's own noise number). Why single only:
    in uh3021 depth 1, putting single, pp0.8 and burst10 into the same windows gave a ruler of 54 uV, against 3.75 uV
    from single pulses alone. pp0.8's pre window holds a 61 uV spike near -1 ms (probably the pair's first pulse),
    and burst10 runs to 248 ms, so it alone filled the post window.
    Differences from her code (each is listed in notes_for_walker.md section 1):
    - She pools every channel at a depth into one mean and one SD, so level differences between channels count as
      noise (uh3021 depth 1 single pulses, her table: her SD 26 uV, this one 3.75 uV). Here each channel keeps its
      own zero and only the spread inside each window counts.
    - She averages the pre SD and the post SD. Here the variances are pooled, weighted by degrees of freedom.
    - She z-scores one condition file at a time, each with its own windows and end. Here every condition uses the
      single-pulse baseline. For the single pulses themselves the windows and the end are the same as hers, given
      the same rows (each of her files holds one target, one stimulating status and one condition).
    Known problem on real data (on the Walker list): in uh3021 depth 1 the 3 pairs made of the two other segments in
    the stimulated contact's row (stim2 dbs_4_3, stim3 dbs_2_4, stim4 dbs_3_2) sit 70 to 137 uV away from 0 in the
    pre window and near 0 in the post window, so their averaged zeros (37, -69 and 49 uV) are levels the signal
    never reaches in the 3 to 20 ms ERNA window.
    Stage 2: BrainVision epochs start at -1 ms, so the default pre window holds no samples and every channel mean
    would be NaN. Stage 2 passes pre=() (Garrett, 2026-12-15): no pre window, the channel mean is its post window mean
    and the SD is pooled from the post windows alone. uh3002 has no single pulses.
    Scope: the table must hold one lead's recordings from one increment, as her files do. Lead and increment are not
    in the labels, so two leads' dbs_3_2 under the same stim contact would be pooled as one channel.
    Units: the value column's (mV in her tables, volts from preprocess_dbs). The SD is in the same units.
    Input:
    table: a pandas DataFrame in long form, one row per sample, with columns study_id, depth, stim_contact, channel,
           condition, time_ms and value. Other columns are ignored
    pre: (start, end) of the pre window in ms, both ends left out, or () for none (the post window alone)
    post_ms: the length of the post window in ms, ending at the subject's latest time
    baseline_condition: the condition whose rows set the baseline
    Returns: (channel_means, pooled_sd)
    channel_means: a Series indexed by (study_id, depth, stim_contact, channel). A channel with no single-pulse rows
                   is not in it, so apply_zscore leaves its z-scores missing
    pooled_sd: a Series indexed by (study_id, depth)
    Raises a ValueError when the table has no rows of baseline_condition, or when one of those rows has a missing
    label (study_id, depth, stim_contact, channel) or time, or an infinite value.
    """
    #only the single pulses set the baseline: a pair's pre window can hold its first pulse, and a long condition
    #(burst10 runs to 248 ms) would own the post window
    table = table[table["condition"] == baseline_condition]
    #fail loudly: with no baseline rows every z-score would come out missing without a word
    if table.empty:
        raise ValueError(f"the table has no {baseline_condition!r} rows to take the baseline from")
    #fail loudly: a row with a missing label still moves the subject's end, and an infinite value adds degrees of
    #freedom with no spread, so either would shift other channels' baselines without a word
    labels = ["study_id", "depth", "stim_contact", "channel"]
    if table[labels + ["time_ms"]].isna().any().any() or np.isinf(table["value"]).any():
        raise ValueError(f"a {baseline_condition!r} row has a missing label or time, or an infinite value")
    #window edges compared on times rounded to 1e-6 ms: a sample that sits on an edge (stage 2 at 50 kHz: 45.00 ms is
    #end - 5 ms) is then in or out by the rule, not by float noise in a rebuilt time axis (49.99999999999999 for 50)
    table = table.assign(time_ms=table["time_ms"].round(6))
    #per channel pre-window noise (none when pre is (): stage 2)
    has_pre = len(pre) > 0
    if has_pre:
        pre_window = table[(table["time_ms"] > pre[0]) & (table["time_ms"] < pre[1])]
        pre_summary = pre_window.groupby(["study_id", "depth", "stim_contact", "channel"])['value'].agg(["mean", 'var', 'count'])
    #per channel post window noise. The end is the latest time with a value: a row left out (NaN throughout) or the NaN
    #tail of a lead trimmed shorter than the other holds no sample in her tables, so it can't move the window
    end = table["time_ms"].where(table["value"].notna()).groupby(table["study_id"]).transform("max")
    post_window = table[(table["time_ms"] > end-post_ms) & (table["time_ms"] <= end)]
    post_summary = post_window.groupby(["study_id","depth","stim_contact","channel"])['value'].agg(["mean",'var','count'])
    #one mean per channel and one SD per depth
    #part a: each channels mean
    #side by side: one row per channel, its pre and post window means as two columns (NaN where a window is missing)
    if has_pre:
        both_means = pd.concat([pre_summary["mean"], post_summary["mean"]], axis=1, keys=["pre", "post"])
        channel_means = both_means.mean(axis=1) #average the means that exist, as her code does (no post: pre alone)
        channel_means[both_means["pre"].isna()] = np.nan #no pre-window samples: no baseline, as in her code
    else: #no pre window: the post window mean alone
        channel_means = post_summary["mean"].copy()
    #part b: pooled SD per  depth
    #stacked: pre rows on top of post rows, same columns
    summary = pd.concat([pre_summary, post_summary]) if has_pre else post_summary.copy()
    #a window of only NaN values has count 0, and df -1 would take one off the total: it has to add 0, like no window
    summary['df'] = (summary['count']-1).clip(lower=0)
    summary['ss'] = summary['var'] * summary['df']
    totals = summary.groupby(level=['study_id', 'depth'])[['ss','df']].sum()
    pooled_sd = np.sqrt(totals['ss']/totals['df'])
    
    return channel_means,pooled_sd


def apply_zscore(table, baselines):
    """
    z-scores every sample with the baseline from zscore_baselines (Sarah's z-score, M:369-370):
        value_z = (value - zero) / ruler
    zero is the row's channel mean, looked up by (study_id, depth, stim_contact, channel), and ruler is its depth's
    pooled SD, looked up by (study_id, depth). Every condition of a channel gets the same zero (from that channel's
    single pulses) and the same ruler (pooled from every channel's single pulses at that depth), so z-unit measures
    from different conditions are on one scale.
    Rows keep their order and index (each row matches at most one baseline, checked). A row whose channel or depth has no baseline (e.g. a channel with no single-pulse
    rows) gets a missing value_z. A ruler of 0 (every baseline window flat) gives an infinite z, or a missing one where
    value equals zero.
    Differences from her code: her zero and ruler are one per subject and depth (see zscore_baselines). Her join
    re-sorts the rows (MATLAB outerjoin with MergeKeys) and her table drops mean_forZ and sd_forZ before it is saved.
    Here the rows keep their order, and the zero and ruler columns stay so any z can be checked by hand.
    Units: value_z is in baseline SDs (no units). zero and ruler are in the value column's units.
    Input:
    table: a pandas DataFrame in long form, one row per sample, with columns study_id, depth, stim_contact, channel
           and value, e.g. the table passed to zscore_baselines
    baselines: the pair (channel_means, pooled_sd) that zscore_baselines returns
    Returns: a new table, the input's rows and columns plus zero, ruler and value_z (an old value_z column is
    replaced). The input is left unchanged
    Raises a ValueError (from pandas) when the table already has a zero or ruler column, e.g. when it was z-scored
    once already, or when the baselines hold a key twice, e.g. baselines from several blocks stacked together.
    """
    channel_means, pooled_sd = baselines
    #look up each row's zero by its channel labels and its ruler by its depth labels. join matches a column of the
    #table against the Series' index, and the Series' name becomes the new column's name. validate fails loudly if a
    #key is in the baselines twice, which would copy those rows
    joined = table.join( channel_means.rename('zero'), on = ["study_id", 'depth', 'stim_contact', 'channel'],
                        validate="many_to_one")
    final_table = joined.join(pooled_sd.rename('ruler'), on = ['study_id', 'depth'], validate="many_to_one")
    #how many baseline SDs each sample sits from its channel's resting level
    final_table['value_z'] = (final_table['value'] - final_table['zero']) / final_table['ruler']
    return final_table


# Sarah's 7 ERNA pairs (M:34-45, 327): the 6 horizontal pairs + c8 minus the c5-c6-c7 ring, as (a, b) = a - b.
# Same list as preprocess_dbs/rereference.py:21, copied because analyze_dbs does not depend on preprocess_dbs
ERNA_PAIRS = [(3, 2), (4, 3), (2, 4), (6, 5), (7, 6), (5, 7), (8, 567)]
# The same 7 pairs as preprocess_dbs names stage 2 (BrainVision) channels, her stage 2 way round (lead1_c2-lead1_c3 =
# c2 - c3, stage2.STAGE2_PAIRS); 8-567 is the same in both. The measures don't depend on the sign (peaks and troughs
# are merged, amplitudes are peak to trough), so stage 2 is measured on its own channels, not flipped
STAGE2_ERNA_PAIRS = [(2, 3), (3, 4), (4, 2), (5, 6), (6, 7), (7, 5), (8, 567)]


def select_erna_signals(table, targets, leads=('lead1','lead2'), pairs=None):
    """
    Keeps the ERNA channels and labels each row with its lead, its recording target and whether that lead was the one
    being stimulated (Sarah's ERNA script, M:34-45 and M:327 for the pairs, M:253-259 for brain_rec_target, M:262-271
    for lead_stim_flag).
    Pairs kept: her 7, on each lead in leads: 3-2, 4-3, 2-4 (lower segment row), 6-5, 7-6, 5-7 (upper segment row)
    and 8-567 (top ring minus the upper row's virtual ring). Every other channel is dropped.
    Target: lead1 takes the study's target1 and lead2 its target2, from the targets table, as her code takes them from
    UH3 participants.xlsx. UH dual-lead patients are STN on lead1 and GPi on lead2, but the single-lead patients
    uh3002 and uh3019 have GPi on lead1 (clean_dbs case table), so the target can't be hard-coded from the lead.
    Stimulating: True where the row's lead is the row's stim_lead, the lead whose pulses made that waveform.
    Built for her increment blocks, where every waveform comes from one stimulated lead. A waveform with both leads
    stimulated at once (e.g. a crosstalk or induction protocol) can't be described by one stim_lead, and rest rows
    (no stimulation, so no stim_lead) are refused.
    Channel names are preprocess_dbs's stage 1 names (TDT): lead1_c3-lead1_c2 = c3 - c2, the same sign as hers.
    preprocess_dbs names stage 2 (BrainVision) pairs her stage 2 way round (lead1_c2-lead1_c3 = c2 - c3,
    stage2.rereference_stage2), so on a stage 2 table only 8-567 matches the default pairs: pass
    pairs=STAGE2_ERNA_PAIRS for stage 2 (the same 7 pairs, as stage 2 names them; analyze_dbs.stage2 does).
    Differences from her code:
    - channel names are this pipeline's (lead1_c3-lead1_c2 for her dbs_3_2, lead1_c8-lead1_c567 for her dbs_8_567).
      The sign is the same (first contact minus second). The lead comes from the channel name, hers from the file's
      location field
    - stimulating is True/False, not "stimulating"/"notstimulating", and it comes from a stim_lead column, not from
      the increment (her lead_order: increment1 = lead1, increment2 = lead2). Which lead is stimulated is set once per
      segment, where stim_lead is filled in (pipeline.segment_block), which keeps the open question of whether the
      GPi lead is always the stimulated one in second-lead increments (notes_for_walker.md) out of this function
    - target values are lowercased (stn, gpi), as in her tables, whatever case the targets table uses
    - rows from the lead that is not being stimulated are kept, with stimulating False. Her code keeps them only for
      second-lead increments (her t=1 stn loop keeps "stimulating" rows only). Callers filter
    - which studies and blocks go in is the caller's choice. Hers reads only the subjects flagged use_stn_increment or
      use_gpi_increment in her participants sheet
    - rows with a missing value are kept. Hers drops missing values when it stacks the channels (M:239-241)
    - ERNA rows from more than one lead in a non-UH study raise (Garrett's rule: only UH studies are analysed with two
      leads). Only the kept rows count, so leads=("lead1",) on a non-UH table with lead2 channels passes. Her code only
      sees UH patients
    - a row with no study_id, no target (its study is not in targets, or its lead has no or a blank target there) or
      no valid stim_lead raises, instead of getting a missing target or a silent stimulating False
    Not checked here: whether a lead was in the brain. clean_dbs marks a lead that was never implanted (single-lead
    cases), but not one implanted later in the same surgery: in UH dual-lead surgeries lead2 is not in place during
    increment1 (1 lead in place), and its channels are not marked do-not-use. pipeline.segment_block has to drop them
    (from leads_in_place in the clean_dbs block table). A lead2 row that gets here is labelled as a GPi recording.
    Input:
    table: a pandas DataFrame, any number of rows per channel (e.g. one per sample), with columns study_id (UH studies
           start with lowercase "uh", as clean_dbs writes them), channel (this pipeline's bipolar names) and stim_lead
           ("lead1" or "lead2", the lead stimulated for that row's waveform). Other columns are kept as they are
    targets: a pandas DataFrame with one row per study and columns study_id, target1 and target2, e.g. the clean_dbs
             case table (_cases/cases.csv). target2 can be empty for single-lead studies
    leads: the leads to keep, e.g. ("lead1",) for lead 1 only. One lead as a plain string ("lead1") also works
    pairs: the (a, b) contact pairs kept, a - b; None for ERNA_PAIRS (stage 1), STAGE2_ERNA_PAIRS for stage 2
    Returns: a new table with only the ERNA-pair rows, in their original order and with their original index, every
    input column, plus lead ("lead1"/"lead2"), target (e.g. "stn") and stimulating (True/False). Columns of those names
    already in the table are replaced. A table with no ERNA-pair channel (e.g. her dbs_3_2 names) gives an empty
    table. The input is left unchanged
    Raises a ValueError when a kept row has no study_id, when a non-UH study has kept rows from more than one lead,
    when a kept row has no target, when a kept row's stim_lead isn't "lead1" or "lead2", or (from pandas) when targets
    lists a study twice or the table already has a target1 or target2 column. A KeyError when table or targets is
    missing a column named above.
    """
    #a plain string would be looped over letter by letter ("l", "e", ...) and match no channel
    if isinstance(leads, str):
        leads = (leads,)
    names = [f'{lead}_c{a}-{lead}_c{b}'for lead in leads for a,b in (ERNA_PAIRS if pairs is None else pairs)]
    #copy: new columns go on this table, not on a view of the caller's (pandas 2 warns otherwise)
    erna_signals = table[table['channel'].isin(names)].copy()
    erna_signals['lead'] = erna_signals['channel'].str.split('_').str[0] #"lead1_c3-lead1_c2" -> "lead1"
    #fails loudly: a row with no study can't be given a target (pandas would even match it to a blank study in targets)
    if erna_signals['study_id'].isna().any():
        raise ValueError('some ERNA rows have no study_id')
    is_uh = erna_signals['study_id'].str.startswith('uh')
    #fails loudly: two leads outside UH would mean a mislabelled table (e.g. two studies under one study_id)
    #observed=True: only the studies in the table, if study_id is categorical
    n_leads = erna_signals.groupby('study_id', observed=True)['lead'].transform('nunique')
    bad = (n_leads > 1) & (~is_uh) #from my knowledge only uh is dual lead
    if bad.any():
        raise ValueError(f'more than one lead in non-UH studies {list(erna_signals.loc[bad, "study_id"].unique())}. Only UH patients have two leads.')
    #each row gets its study's target1 and target2, then keeps the one for its own lead. validate fails loudly if a
    #study is in targets twice, which would copy its rows. astype(object): two categorical target columns with
    #different categories can't be mixed by where
    erna_signals = erna_signals.join(targets.set_index('study_id')[['target1', 'target2']].astype(object),
                                     on='study_id', validate='many_to_one')
    erna_signals['target'] = erna_signals['target1'].where(erna_signals['lead'] == 'lead1', erna_signals['target2'])
    erna_signals = erna_signals.drop(columns=['target1', 'target2'])
    #fails loudly: a study missing from targets, or a lead the targets table says the study doesn't have (missing or
    #blank, as an empty CSV cell can be read either way)
    no_target = erna_signals['target'].isna() | (erna_signals['target'].astype(str).str.strip() == '')
    if no_target.any():
        missing = sorted(set(zip(erna_signals.loc[no_target, 'study_id'], erna_signals.loc[no_target, 'lead'])))
        raise ValueError(f'no target in targets for these (study_id, lead): {missing}')
    erna_signals['target'] = erna_signals['target'].str.lower() #her tables say stn and gpi
    #fails loudly: a missing, blank or misspelled stim_lead ("Lead1") would otherwise compare as not stimulating
    valid_stim = erna_signals['stim_lead'].isin(['lead1', 'lead2'])
    if not valid_stim.all():
        raise ValueError(f'stim_lead must be "lead1" or "lead2", got {list(erna_signals.loc[~valid_stim, "stim_lead"].unique())}')
    erna_signals['stimulating'] = erna_signals['stim_lead'] == erna_signals['lead']
    return erna_signals