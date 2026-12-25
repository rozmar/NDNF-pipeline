import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter, gaussian_filter1d
from scipy.signal import savgol_filter

DEFAULT_UNIFORM_FORCE_RANGE = np.asarray([-1, 1, -1, 1]) * 10
ALL_EPOCHS = ('quiescence', 'response', 'reward')
FILTER_METHODS = ('none', 'boxcar', 'median', 'gaussian', 'savgol')


def _get_block_force_axes(experiment, subject_id, session, task_setting_id):
    # figure out which raw loadcell axis/direction is LR and which is PA
    force_axes = (experiment.TaskSettings.ForceAxis() & {'subject_id': subject_id, 'session': session, 'task_setting_id': task_setting_id}).fetch(as_dict=True)
    force_axes_dict = {}
    for fa in force_axes:
        force_axes_dict[fa['force_axis_idx']] = {'force_direction': fa['force_direction'],
                                                   'target_force_axes': fa['target_force_axes']}
    lr_idx = next(i for i in force_axes_dict if force_axes_dict[i]['force_direction'] in ('LR', 'RL'))
    pa_idx = next(i for i in force_axes_dict if force_axes_dict[i]['force_direction'] in ('PA', 'AP'))
    lr_sign = -1 if force_axes_dict[lr_idx]['force_direction'] == 'RL' else 1
    pa_sign = -1 if force_axes_dict[pa_idx]['force_direction'] == 'AP' else 1
    return force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign


def _normalize_lut(target_force_lut, force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign):
    # normalize a raw target_force_lut to X=Left-Right (L<0, R>0), Y=Posterior-Anterior (P<0, A>0)
    lr_ax = lr_sign * force_axes_dict[lr_idx]['target_force_axes']
    pa_ax = pa_sign * force_axes_dict[pa_idx]['target_force_axes']
    lr_extent = [float(lr_ax.min()), float(lr_ax.max())]
    pa_extent = [float(pa_ax.min()), float(pa_ax.max())]

    lut = target_force_lut.copy()
    if lr_sign == -1:
        lut = lut[::-1, :] if lr_idx == 0 else lut[:, ::-1]
    if pa_sign == -1:
        lut = lut[::-1, :] if pa_idx == 0 else lut[:, ::-1]
    if lr_idx == 1:
        lut = lut.T

    lut_extent = [lr_extent[0], lr_extent[1], pa_extent[0], pa_extent[1]]
    return lut, lut_extent, lr_extent, pa_extent


def _lr_pa_traces(force_traces_0, force_traces_1, lr_idx, pa_idx, lr_sign, pa_sign):
    lr_traces = [lr_sign * f for f in (force_traces_0 if lr_idx == 0 else force_traces_1)]
    pa_traces = [pa_sign * f for f in (force_traces_1 if pa_idx == 1 else force_traces_0)]
    return lr_traces, pa_traces


def _filter_trace(values, method, window=5, sigma=2.0, polyorder=3):
    """Smooth one trial's 1D trace with the given method ('none'/'boxcar'/'median'/'gaussian'/
    'savgol'); 'nearest'-padded at the edges so the output stays the same length as the input.

    boxcar/median/savgol take `window` (samples, forced odd where the underlying filter
    requires it); gaussian takes `sigma` (samples); savgol additionally takes `polyorder`
    (capped below `window` so it stays fittable, and below the trace length for short trials).
    """
    values = np.asarray(values, dtype=float)
    if not method or method == 'none' or values.size == 0:
        return values
    if method == 'boxcar':
        return uniform_filter1d(values, size=max(1, int(window)), mode='nearest')
    if method == 'median':
        size = max(1, int(window))
        if size % 2 == 0:
            size += 1
        return median_filter(values, size=size, mode='nearest')
    if method == 'gaussian':
        return gaussian_filter1d(values, sigma=max(1e-6, float(sigma)), mode='nearest')
    if method == 'savgol':
        size = max(3, int(window))
        if size % 2 == 0:
            size += 1
        if size > values.size:
            size = values.size if values.size % 2 == 1 else values.size - 1
        if size < 3:
            return values  # trial too short to fit a polynomial window meaningfully
        order = min(max(0, int(polyorder)), size - 1)
        return savgol_filter(values, window_length=size, polyorder=order, mode='nearest')
    raise ValueError(f"unknown filter method: {method!r}")


def _filter_traces(lr_traces, pa_traces, method, **filter_params):
    """Apply _filter_trace to every trial's lr/pa trace; a no-op when method is 'none'/None."""
    if not method or method == 'none':
        return lr_traces, pa_traces
    filtered_lr = [_filter_trace(t, method, **filter_params) for t in lr_traces]
    filtered_pa = [_filter_trace(t, method, **filter_params) for t in pa_traces]
    return filtered_lr, filtered_pa


def _estimate_sample_interval(times_list):
    """Median force-trace sample interval (seconds), pooling sample-to-sample diffs across
    every trial's force_trace_time array. None if there isn't enough data to tell (e.g. every
    trial has 0 or 1 samples)."""
    diffs = [np.diff(np.asarray(t, float)) for t in times_list if len(t) > 1]
    if not diffs:
        return None
    return float(np.median(np.concatenate(diffs)))


def ms_to_samples(duration_ms, sample_interval_s, minimum=1):
    """Convert a duration in milliseconds to an integer number of samples, given the sample
    interval in seconds. Falls back to `minimum` if the sample interval isn't known (None/<=0)."""
    if not sample_interval_s or sample_interval_s <= 0:
        return minimum
    return max(minimum, int(round(duration_ms / 1000.0 / sample_interval_s)))


def ms_to_samples_float(duration_ms, sample_interval_s, minimum=1e-6):
    """Like ms_to_samples, but keeps a fractional sample count (for e.g. Gaussian sigma, which
    doesn't need to be an integer)."""
    if not sample_interval_s or sample_interval_s <= 0:
        return minimum
    return max(minimum, duration_ms / 1000.0 / sample_interval_s)


def estimate_force_sample_interval(subject_id, session, block):
    """Median force-trace sample interval (seconds) for one block, estimated from a single
    trial's timestamps. Cheap enough to call live from a GUI (e.g. to preview how many samples
    a millisecond-based filter parameter works out to) without building a full figure. Returns
    None if the block has no force trace yet.
    """
    from ndnf_pipeline import experiment

    times = (experiment.TrialForceTrace() * experiment.BehaviorTrial()
             & {'subject_id': subject_id, 'session': session, 'block': block}).fetch('force_trace_time', limit=1)
    if len(times) == 0:
        return None
    t = np.asarray(times[0], float)
    return float(np.median(np.diff(t))) if t.size > 1 else None


def _force_histogram(lr_traces, pa_traces, histrange, bins=50):
    # log-density 2D histogram of force, with -inf (empty bins) clipped to the finite minimum
    try:
        lr_cat = np.concatenate(lr_traces)
        pa_cat = np.concatenate(pa_traces)
        valid = ~(np.isnan(lr_cat) | np.isnan(pa_cat))  # epoch-filtered traces carry NaN gaps
        forcehist, binx, biny = np.histogram2d(
            lr_cat[valid], pa_cat[valid],
            range=histrange, bins=bins)
        forcehist = np.log(forcehist / forcehist.sum())
        forcehist_ = forcehist.copy()
        forcehist_[np.isinf(forcehist)] = 0
        forcehist[np.isinf(forcehist)] = np.nanmin(forcehist_.flatten())
        return forcehist, binx, biny
    except Exception:
        return None, None, None


def _pad_lut_to_range(lut, lut_extent, target_range):
    """Edge-pad lut.T outward (replicating border pixels) so it covers at least target_range.

    lut is [LR, PA] (dim0=LR, dim1=PA); returns (array, extent): a (PA+pad, LR+pad) array
    and the extent it actually spans, for imshow with origin='lower'. Never crops - when
    target_range is inside the LUT the caller's set_xlim/set_ylim does the zooming, which
    only works if imshow gets the array's real extent rather than target_range.
    """
    lr_min, lr_max, pa_min, pa_max = lut_extent
    u_lr_min, u_lr_max, u_pa_min, u_pa_max = target_range
    n_lr, n_pa = lut.shape
    dlr = (lr_max - lr_min) / max(n_lr - 1, 1)
    dpa = (pa_max - pa_min) / max(n_pa - 1, 1)
    pad_left  = max(0, int(np.ceil((lr_min  - u_lr_min) / dlr)))
    pad_right = max(0, int(np.ceil((u_lr_max - lr_max)  / dlr)))
    pad_bot   = max(0, int(np.ceil((pa_min  - u_pa_min) / dpa)))
    pad_top   = max(0, int(np.ceil((u_pa_max - pa_max)  / dpa)))
    padded = np.pad(lut.T, ((pad_bot, pad_top), (pad_left, pad_right)), mode='edge')
    extent = [lr_min - pad_left * dlr, lr_max + pad_right * dlr,
              pa_min - pad_bot * dpa, pa_max + pad_top * dpa]
    return padded, extent


def _plot_force_trajectories(ax, lr_traces, pa_traces, force_uniform_range=True, uniform_force_range=None,
                              title='Force trajectories (early=blue, late=red)', ylabel=True, add_colorbar=True):
    # trajectories color-coded by trial (early=blue, late=red); shared by the blockwise
    # and sessionwise plots
    if uniform_force_range is None:
        uniform_force_range = DEFAULT_UNIFORM_FORCE_RANGE
    n_trials = len(lr_traces)
    cmap_traj = cm.coolwarm
    for i, (lr, pa) in enumerate(zip(lr_traces, pa_traces)):
        color = cmap_traj(i / max(n_trials - 1, 1))
        ax.plot(lr, pa, '-', color=color, alpha=0.5, linewidth=0.6)
    if force_uniform_range:
        ax.set_xlim(uniform_force_range[:2])
        ax.set_ylim(uniform_force_range[2:])
    ax.set_xlabel('Left - Right (g)')
    if ylabel:
        ax.set_ylabel('Posterior - Anterior (g)')
    if title:
        ax.set_title(title)
    if add_colorbar:
        sm = cm.ScalarMappable(cmap=cmap_traj, norm=plt.Normalize(vmin=1, vmax=max(n_trials, 1)))
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label='trial #')
    return ax


def _keep_trials(trials, trial_nums, *columns):
    """(trial_nums, *columns) - rows of a fetch - cut down to the trial numbers in `trials`,
    or unchanged if trials is empty/None.

    Trial selections are applied here, after fetching every trial of the block, rather than
    as an SQL restriction: that keeps the query (and so its key in the GUIs' query cache and
    downloaded sessions, see GUIs/dj_connection.py) the same whichever trials are picked.
    """
    if not trials:
        return (trial_nums, *columns)
    keep = np.isin(np.asarray(trial_nums, dtype=np.int64), [int(t) for t in trials])
    return (trial_nums[keep], *(column[keep] for column in columns))


def _fetch_quiescence_response(experiment, key):
    """Per-trial quiescence and response durations for a subject/session/block key.

    quiescence = trial start -> response period start (the 'go' event)
    response   = response period start -> threshold crossing
    Only trials with both events are included. Returns (trial_numbers, quiescence_values,
    response_values) as arrays, aligned by index.
    """
    rewarded_trial, time_to_reward = (experiment.TrialEvent() * experiment.BehaviorTrial() * experiment.Block()
                                       & {**key, 'trial_event_type': 'threshold crossing'}).fetch('trial', 'trial_event_time')
    go_trial, go_time = (experiment.TrialEvent() * experiment.BehaviorTrial() * experiment.Block()
                          & {**key, 'trial_event_type': 'go'}).fetch('trial', 'trial_event_time')
    go_time_by_trial = dict(zip(go_trial.tolist(), np.asarray(go_time, float)))
    trials, quiescence_value, response_value = [], [], []
    for trial, t2r in zip(rewarded_trial, np.asarray(time_to_reward, float)):
        g = go_time_by_trial.get(int(trial))
        if g is None:
            continue
        trials.append(trial)
        quiescence_value.append(g)
        response_value.append(t2r - g)
    return np.array(trials), np.array(quiescence_value), np.array(response_value)


def _event_time_by_trial(experiment, key, event_type):
    """{trial: trial_event_time} for every trial in a block that has this event type."""
    ev_trial, ev_time = (experiment.TrialEvent() * experiment.BehaviorTrial() * experiment.Block()
                          & {**key, 'trial_event_type': event_type}).fetch('trial', 'trial_event_time')
    return dict(zip(ev_trial.tolist(), np.asarray(ev_time, float)))


def _epoch_windows_from_events(go_by_trial, threshold_by_trial, reward_by_trial,
                                trial_nums, trial_starts, trial_ends):
    """Per-trial (quiescence, response, reward) time windows, relative to trial start.

    quiescence = trial start -> 'go' event; response = 'go' -> 'threshold crossing' (falling
    back to trial end if the trial has no threshold crossing, e.g. a miss); reward =
    'reward' event (falling back to 'threshold crossing') -> trial end. A trial missing the
    event(s) an epoch depends on simply has no entry for that epoch.

    Returns {trial: {epoch_name: (start, end)}}.
    """
    windows = {}
    for trial, start, end in zip(trial_nums, np.asarray(trial_starts, float), np.asarray(trial_ends, float)):
        trial = int(trial)
        duration = end - start
        window = {}
        go_t = go_by_trial.get(trial)
        threshold_t = threshold_by_trial.get(trial)
        reward_t = reward_by_trial.get(trial)
        if go_t is not None:
            window['quiescence'] = (0.0, go_t)
            window['response'] = (go_t, threshold_t if threshold_t is not None else duration)
        reward_start = reward_t if reward_t is not None else threshold_t
        if reward_start is not None:
            window['reward'] = (reward_start, duration)
        windows[trial] = window
    return windows


def _fetch_epoch_windows(experiment, key):
    """_epoch_windows_from_events, fetching its inputs itself for every trial in a block/session key."""
    go_by_trial = _event_time_by_trial(experiment, key, 'go')
    threshold_by_trial = _event_time_by_trial(experiment, key, 'threshold crossing')
    reward_by_trial = _event_time_by_trial(experiment, key, 'reward')
    trial_nums, trial_starts, trial_ends = (experiment.SessionTrial() * experiment.BehaviorTrial() * experiment.Block()
                                             & key).fetch('trial', 'trial_start_time', 'trial_end_time')
    return _epoch_windows_from_events(go_by_trial, threshold_by_trial, reward_by_trial,
                                       trial_nums, trial_starts, trial_ends)


def _mask_trace_by_epochs(times, values, window, epochs):
    """Blank out (set to NaN) samples of `values` that fall outside every requested epoch.

    `times`/`values` are one trial's samples (relative to trial start); `window` is that
    trial's dict from _fetch_epoch_windows (missing epochs contribute nothing, so a trial
    lacking e.g. a reward event is fully excluded when only 'reward' is requested).
    """
    times = np.asarray(times, float)
    values = np.array(values, dtype=float, copy=True)
    mask = np.zeros(times.shape, dtype=bool)
    for epoch in epochs:
        window_range = window.get(epoch)
        if window_range is None:
            continue
        lo, hi = window_range
        mask |= (times >= lo) & (times <= hi)
    values[~mask] = np.nan
    return values


def _filter_traces_by_epochs(trial_nums, times_list, lr_traces, pa_traces, windows, epochs):
    """Apply _mask_trace_by_epochs to every trial's lr/pa trace, unless epochs is None/empty
    or already covers every epoch (in which case nothing is filtered, for cheap backward
    compatibility with 'show everything')."""
    if not epochs or set(epochs) >= set(ALL_EPOCHS):
        return lr_traces, pa_traces
    filtered_lr, filtered_pa = [], []
    for trial, times, lr, pa in zip(trial_nums, times_list, lr_traces, pa_traces):
        window = windows.get(int(trial), {})
        filtered_lr.append(_mask_trace_by_epochs(times, lr, window, epochs))
        filtered_pa.append(_mask_trace_by_epochs(times, pa, window, epochs))
    return filtered_lr, filtered_pa


def _plot_quiescence_response(ax, trials, quiescence_value, response_value, color,
                               smoothing_window=10, log_yscale=False, label=None):
    """Plot quiescence ('^') and response ('.') durations per trial, plus rolling means, on ax."""
    ax.plot(trials, quiescence_value, '^', color=color, markersize=4, alpha=0.6, label=label)
    ax.plot(trials, response_value, '.', color=color, alpha=0.6)
    if len(trials) > smoothing_window >= 1:
        window = np.ones(smoothing_window) / smoothing_window
        smoothed_trials = np.convolve(trials, window, mode='valid')
        ax.plot(smoothed_trials, np.convolve(quiescence_value, window, mode='valid'), '-', color=color)
        ax.plot(smoothed_trials, np.convolve(response_value, window, mode='valid'), '--', color=color)
    ax.set_xlabel('trial#')
    ax.set_ylabel('time (s)')
    ax.set_yscale('log' if log_yscale else 'linear')


def _add_quiescence_response_marker_legend(ax, smoothing_window, bbox_to_anchor, loc='upper right', ncol=2):
    # marker and line handles are kept separate (rather than combined on one handle) since a
    # marker overlaid on a dashed line is hard to read at small font sizes
    handles = [
        Line2D([0], [0], marker='^', linestyle='None', color='black', label='quiescence (per trial)'),
        Line2D([0], [0], marker='None', linestyle='-', color='black', label=f'{smoothing_window}-trial rolling mean'),
        Line2D([0], [0], marker='.', linestyle='None', color='black', label='response (per trial)'),
        Line2D([0], [0], marker='None', linestyle='--', color='black', label=f'{smoothing_window}-trial rolling mean'),
    ]
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=bbox_to_anchor, fontsize=7, ncol=ncol)


def plot_block_force_figure(subject_id, session, block,
                             force_uniform_range=True, uniform_force_range=None,
                             perf_log_yscale=False, perf_smoothing_window=10,
                             trials=None, epochs=None,
                             filter_method=None, filter_window_ms=50.0, filter_sigma_ms=20.0,
                             filter_polyorder=3, fig_dir=None):
    """6-panel figure for one block: target LUT, performance, force distribution, force
    trajectories (spatial), lickport position vs. time, and force vs. time.

    X is always Left-Right (L<0, R>0) and Y is always Posterior-Anterior (P<0, A>0),
    regardless of which raw loadcell axis/direction the rig recorded.

    The performance panel (quiescence/response duration per trial) always covers every
    trial in the block. If trials is given, the force distribution, spatial trajectory,
    lickport, and force-vs-time panels are restricted to just those trial numbers;
    otherwise they use every trial in the block.

    epochs restricts the force distribution, spatial trajectory, and force-vs-time panels
    to samples falling within the given trial epoch(s): any subset of ('quiescence',
    'response', 'reward'). None (or a set covering all three) means no restriction.

    filter_method smooths each trial's force trace (per-trial, before the epoch restriction
    above) with one of FILTER_METHODS: None/'none' (no filtering), 'boxcar' (moving average,
    `filter_window_ms`), 'median' (`filter_window_ms`), 'gaussian' (`filter_sigma_ms`), or
    'savgol' (Savitzky-Golay polynomial fit, `filter_window_ms` and `filter_polyorder`).
    `filter_window_ms`/`filter_sigma_ms` are converted to samples using this block's own force
    trace sample interval (so they mean the same thing regardless of sampling rate). Filtering
    feeds every downstream panel that uses the force traces (distribution, trajectory,
    force-vs-time).

    If fig_dir is given, saves to '{fig_dir}/{subject_id}_s{session}_b{block}.png'.
    Returns the figure.
    """
    # imported lazily: importing experiment.py at module load time would force a live
    # DataJoint connection as soon as `ndnf_pipeline.plot` is imported
    from ndnf_pipeline import experiment

    if uniform_force_range is None:
        uniform_force_range = DEFAULT_UNIFORM_FORCE_RANGE

    key = {'subject_id': subject_id, 'session': session, 'block': block}
    feedback_type = (experiment.Block() & key).fetch1('feedback_type')
    session_date, session_time = (experiment.Session() & {'subject_id': subject_id, 'session': session}).fetch1('session_date', 'session_time')
    task_setting_id, target_force_lut = (experiment.TaskSettings() * experiment.Block() & key).fetch1('task_setting_id', 'target_force_lut')
    force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign = _get_block_force_axes(experiment, subject_id, session, task_setting_id)
    lut, lut_extent, lr_extent, pa_extent = _normalize_lut(target_force_lut, force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign)

    # period boundaries for every trial in the block (not just the plotted trials), used both to
    # shade the lickport/force-vs-time panels below and (via _epoch_windows_from_events) to
    # restrict the histogram/trajectory/force-vs-time panels to the requested epoch(s); 'go' marks
    # the end of quiescence/start of response, 'reward' (falling back to 'threshold crossing' if
    # this trial has no separate reward event) marks reward delivery
    go_by_trial = _event_time_by_trial(experiment, key, 'go')
    threshold_by_trial = _event_time_by_trial(experiment, key, 'threshold crossing')
    reward_by_trial = _event_time_by_trial(experiment, key, 'reward')
    all_trial_nums, all_trial_starts, all_trial_ends = (
        experiment.SessionTrial() * experiment.BehaviorTrial() * experiment.Block() & key
    ).fetch('trial', 'trial_start_time', 'trial_end_time')
    epoch_windows = _epoch_windows_from_events(go_by_trial, threshold_by_trial, reward_by_trial,
                                                all_trial_nums, all_trial_starts, all_trial_ends)

    fig = plt.figure(figsize=(12, 19))
    gs = plt.GridSpec(4, 2, figure=fig, height_ratios=[1, 1, 0.6, 0.8], hspace=0.45, wspace=0.3)
    ax_target_LUT = fig.add_subplot(gs[0, 0])

    lut_vmin, lut_vmax = np.min(lut), np.max(lut)
    if force_uniform_range:
        lut_disp, disp_extent = _pad_lut_to_range(lut, lut_extent, uniform_force_range)
    else:
        lut_disp = lut.T
        disp_extent = lut_extent
    ax_target_LUT.imshow(lut_disp, extent=disp_extent, origin='lower',
                          cmap='viridis', aspect='auto', vmin=lut_vmin, vmax=lut_vmax)
    ax_target_LUT.set_xlabel('Left - Right (g)')
    ax_target_LUT.set_ylabel('Posterior - Anterior (g)')
    if force_uniform_range:
        ax_target_LUT.set_xlim(uniform_force_range[:2])
        ax_target_LUT.set_ylim(uniform_force_range[2:])
    plt.colorbar(ax_target_LUT.images[-1], ax=ax_target_LUT, label='reward port speed')
    ax_target_LUT.set_title(f'{subject_id} s{session} b{block}: {feedback_type}')

    ax_performance = fig.add_subplot(gs[1, 0])
    perf_trials, quiescence_value, response_value = _fetch_quiescence_response(experiment, key)
    _plot_quiescence_response(ax_performance, perf_trials, quiescence_value, response_value,
                               color='tab:blue', smoothing_window=perf_smoothing_window,
                               log_yscale=perf_log_yscale)
    _add_quiescence_response_marker_legend(ax_performance, perf_smoothing_window, bbox_to_anchor=(1.0, -0.2))

    ax_force_hist = fig.add_subplot(gs[0, 1])
    force_traces_0_query = (experiment.TrialForceTrace() * experiment.TrialForceTrace.TrialForceAxis()
                             * experiment.BehaviorTrial() * experiment.Block() & {**key, 'force_axis_idx': 0})
    force_traces_1_query = (experiment.TrialForceTrace.TrialForceAxis() * experiment.BehaviorTrial() * experiment.Block()
                             & {**key, 'force_axis_idx': 1})
    force_trials, force_trace_times, force_traces_0_ = _keep_trials(trials, *force_traces_0_query.fetch(
        'trial', 'force_trace_time', 'force_trace_value', order_by='trial'))
    _, force_traces_1_ = _keep_trials(trials, *force_traces_1_query.fetch('trial', 'force_trace_value', order_by='trial'))
    f0_baseline = np.median(np.concatenate(force_traces_0_))
    f1_baseline = np.median(np.concatenate(force_traces_1_))
    force_traces_0 = [f - f0_baseline for f in force_traces_0_]
    force_traces_1 = [f - f1_baseline for f in force_traces_1_]

    lr_traces, pa_traces = _lr_pa_traces(force_traces_0, force_traces_1, lr_idx, pa_idx, lr_sign, pa_sign)
    sample_interval_s = _estimate_sample_interval(force_trace_times)
    filter_window = ms_to_samples(filter_window_ms, sample_interval_s, minimum=1)
    filter_sigma = ms_to_samples_float(filter_sigma_ms, sample_interval_s, minimum=1e-6)
    lr_traces, pa_traces = _filter_traces(lr_traces, pa_traces, filter_method, window=filter_window,
                                           sigma=filter_sigma, polyorder=filter_polyorder)
    lr_traces, pa_traces = _filter_traces_by_epochs(force_trials, force_trace_times, lr_traces, pa_traces,
                                                     epoch_windows, epochs)

    histrange = [uniform_force_range[:2], uniform_force_range[2:]] if force_uniform_range else [lr_extent, pa_extent]
    forcehist, binx, biny = _force_histogram(lr_traces, pa_traces, histrange)
    if forcehist is not None:
        im_hist = ax_force_hist.imshow(forcehist.T, origin='lower',
                                        extent=[binx[0], binx[-1], biny[0], biny[-1]],
                                        aspect='auto', alpha=1)
        ax_force_hist.set_xlabel('Left - Right (g)')
        ax_force_hist.set_ylabel('Posterior - Anterior (g)')
        plt.colorbar(im_hist, ax=ax_force_hist, label='fraction of time spent')
    ax_force_hist.set_title(f'{session_date} {session_time}')

    ax_traj = fig.add_subplot(gs[1, 1])
    _plot_force_trajectories(ax_traj, lr_traces, pa_traces, force_uniform_range, uniform_force_range)

    # --- shared per-trial timing, used by both the lickport and force-vs-time panels below ---
    time_query = (experiment.TrialForceTrace() * experiment.BehaviorTrial() * experiment.Block()
                  * experiment.SessionTrial() & key)
    # force_trace_time is already in hand from the force fetch above (same trials, same order - checked
    # below), so only the trial timing is fetched here rather than downloading that blob a second time
    time_trials, trial_starts, trial_ends = _keep_trials(trials, *time_query.fetch(
        'trial', 'trial_start_time', 'trial_end_time', order_by='trial'))
    if not np.array_equal(time_trials, force_trials):
        raise RuntimeError('trial mismatch between TrialForceTrace and TrialForceTrace.TrialForceAxis fetches')
    force_times = force_trace_times
    trial_start_by_num = dict(zip(time_trials.tolist(), np.asarray(trial_starts, float)))
    trial_end_by_num = dict(zip(time_trials.tolist(), np.asarray(trial_ends, float)))

    # go_by_trial/threshold_by_trial/reward_by_trial were already fetched above (for epoch_windows)

    def _shade_trial_periods(ax, trial, trial_start, trial_end):
        go_t = go_by_trial.get(trial)
        threshold_t = threshold_by_trial.get(trial)
        reward_t = reward_by_trial.get(trial)
        if go_t is not None:
            quiescence_end = trial_start + go_t
            response_end = trial_start + threshold_t if threshold_t is not None else trial_end
            ax.axvspan(trial_start, quiescence_end, color='gray', alpha=0.15, linewidth=0)
            ax.axvspan(quiescence_end, response_end, color='gold', alpha=0.15, linewidth=0)
        reward_time_abs = trial_start + reward_t if reward_t is not None else (
            trial_start + threshold_t if threshold_t is not None else None)
        if reward_time_abs is not None:
            ax.axvline(reward_time_abs, color='green', linewidth=1.2, alpha=0.8)

    # --- lickport position vs. time, shares its x axis with the force-vs-time panel below ---
    ax_force_time = fig.add_subplot(gs[3, :])
    ax_lickport = fig.add_subplot(gs[2, :], sharex=ax_force_time)
    lickport_query = (experiment.TrialRewardPortCommand() * experiment.BehaviorTrial() * experiment.Block()
                       * experiment.SessionTrial() & key)
    lp_trials, lp_trial_starts, lp_times, lp_values = _keep_trials(trials, *lickport_query.fetch(
        'trial', 'trial_start_time', 'reward_port_command_time', 'reward_port_command_values', order_by='trial'))
    lickport_carry = None  # last known lickport position, carried across the trial-to-trial gap
    for trial, trial_start, lp_time, lp_val in zip(lp_trials, np.asarray(lp_trial_starts, float), lp_times, lp_values):
        trial = int(trial)
        trial_end = trial_end_by_num.get(trial, trial_start)
        _shade_trial_periods(ax_lickport, trial, trial_start, trial_end)
        lp_time_arr = np.asarray(lp_time, float)
        lp_val_arr = np.asarray(lp_val, float)
        # the port stays closed (wherever the last reward left it) through the whole quiescence
        # period -- nothing touches it, and it isn't logged again until the 'go' event opens it
        # for the response period -- so hold the last known value (carried over from the previous
        # trial if this trial hasn't logged anything yet) until that first real sample, rather than
        # letting a plain connecting line ramp gradually across the silent gap
        if len(lp_time_arr) == 0:
            if lickport_carry is not None:
                ax_lickport.step([trial_start, trial_end], [lickport_carry, lickport_carry], where='post',
                                  color='tab:purple', linewidth=0.8, alpha=0.8)
            continue
        lead_val = lickport_carry if lickport_carry is not None else lp_val_arr[0]
        ext_time_abs = np.concatenate([[trial_start], trial_start + lp_time_arr, [trial_end]])
        ext_val = np.concatenate([[lead_val], lp_val_arr, [lp_val_arr[-1]]])
        ax_lickport.step(ext_time_abs, ext_val, where='post', color='tab:purple', linewidth=0.8, alpha=0.8)
        lickport_carry = lp_val_arr[-1]

    lick_query = (experiment.TrialEvent() * experiment.BehaviorTrial() * experiment.Block()
                  & {**key, 'trial_event_type': 'lick'})
    lick_trials_raw, lick_times_raw = _keep_trials(trials, *lick_query.fetch('trial', 'trial_event_time'))
    lick_abs_times = [trial_start_by_num[int(t)] + float(lt) for t, lt in zip(lick_trials_raw, lick_times_raw)
                       if int(t) in trial_start_by_num]
    if lick_abs_times:
        y0, y1 = ax_lickport.get_ylim()
        tick_height = 0.08 * (y1 - y0)
        ax_lickport.eventplot(lick_abs_times, orientation='horizontal', lineoffsets=y1 - tick_height / 2,
                               linelengths=tick_height, colors='black')
    ax_lickport.set_ylabel('lickport command (mm)')
    plt.setp(ax_lickport.get_xticklabels(), visible=False)  # x axis is shared with the panel below

    # --- the same (baseline-corrected, axis-remapped) LR/PA traces used above, plotted against
    # absolute session time instead of space, one line per trial so gaps between non-adjacent/
    # unselected trials aren't bridged by a spurious connecting line ---
    for trial, trial_start, trial_end, f_time, lr, pa in zip(
            time_trials, np.asarray(trial_starts, float), np.asarray(trial_ends, float), force_times, lr_traces, pa_traces):
        trial = int(trial)
        _shade_trial_periods(ax_force_time, trial, trial_start, trial_end)
        abs_time = trial_start + np.asarray(f_time, float)
        ax_force_time.plot(abs_time, lr, '-', color='tab:blue', linewidth=0.7, alpha=0.7)
        ax_force_time.plot(abs_time, pa, '-', color='tab:orange', linewidth=0.7, alpha=0.7)
    if force_uniform_range:
        ax_force_time.set_ylim(min(uniform_force_range[:2].min(), uniform_force_range[2:].min()),
                                max(uniform_force_range[:2].max(), uniform_force_range[2:].max()))
    ax_force_time.set_xlabel('session time (s)')
    ax_force_time.set_ylabel('force (g)')
    fig.subplots_adjust(bottom=0.08)
    ax_force_time.legend(handles=[
        Line2D([0], [0], color='tab:blue', label='Left - Right'),
        Line2D([0], [0], color='tab:orange', label='Posterior - Anterior'),
        Line2D([0], [0], color='tab:purple', label='lickport command'),
        Line2D([0], [0], color='black', marker='|', linestyle='None', markersize=8, label='licks'),
        Patch(color='gray', alpha=0.3, label='quiescence'),
        Patch(color='gold', alpha=0.3, label='response'),
        Line2D([0], [0], color='green', label='reward'),
    ], loc='upper center', bbox_to_anchor=(0.5, -0.15), fontsize=8, ncol=7)

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, f'{subject_id}_s{session}_b{block}.png'), dpi=150)

    return fig


def plot_session_force_figure(subject_id, session,
                               force_uniform_range=True, uniform_force_range=None,
                               perf_log_yscale=False, perf_smoothing_window=10,
                               trials=None, epochs=None,
                               filter_method=None, filter_window_ms=50.0, filter_sigma_ms=20.0,
                               filter_polyorder=3, fig_dir=None):
    """6-panel figure across every block of one session: target LUT(s), performance, force
    distribution, force trajectories (spatial), lickport position vs. time, and force vs. time.

    Unlike plot_session_blocks_overview (one column of panels per block, side by side), this
    lays every block's trials out on one continuous trial-number/session-time axis - like
    plot_block_force_figure, but for the whole session instead of one block - so a `trials`
    restriction can span a block boundary (e.g. the last few trials of one block through the
    first few of the next).

    X is always Left-Right (L<0, R>0) and Y is always Posterior-Anterior (P<0, A>0),
    regardless of which raw loadcell axis/direction the rig recorded.

    The performance panel (quiescence/response duration per trial) always covers every trial of
    the session, block-shaded and color-coded (matching plot_session_blocks_overview's row 1).
    If trials is given, the force distribution, spatial trajectory, lickport, and force-vs-time
    panels are restricted to just those trial numbers (and the target LUT panel to just the
    block(s) they belong to); otherwise every trial/block of the session is used. Each trial is
    plotted against its own block's LR/PA sign convention, so a selection spanning blocks stays
    correct even where the rig's axis mapping differs between them.

    epochs restricts the force distribution, spatial trajectory, and force-vs-time panels
    to samples falling within the given trial epoch(s): any subset of ('quiescence',
    'response', 'reward'). None (or a set covering all three) means no restriction.

    filter_method smooths each trial's force trace (per-trial, before the epoch restriction
    above) with one of FILTER_METHODS: None/'none' (no filtering), 'boxcar' (moving average,
    `filter_window_ms`), 'median' (`filter_window_ms`), 'gaussian' (`filter_sigma_ms`), or
    'savgol' (Savitzky-Golay polynomial fit, `filter_window_ms` and `filter_polyorder`).
    `filter_window_ms`/`filter_sigma_ms` are converted to samples using each block's own force
    trace sample interval. Filtering feeds every downstream panel that uses the force traces
    (distribution, trajectory, force-vs-time).

    If fig_dir is given, saves to '{fig_dir}/{subject_id}_s{session}_all_blocks.png'.
    Returns the figure.
    """
    from ndnf_pipeline import experiment

    if uniform_force_range is None:
        uniform_force_range = DEFAULT_UNIFORM_FORCE_RANGE

    key = {'subject_id': subject_id, 'session': session}
    session_date, session_time = (experiment.Session() & key).fetch1('session_date', 'session_time')
    blocks = sorted((experiment.Block() & key).fetch('block').tolist())
    if not blocks:
        raise RuntimeError(f"No blocks found for {subject_id} session {session}.")
    block_colors = dict(zip(blocks, plt.cm.tab10(np.arange(len(blocks)) % 10)))

    # --- per-block LUT + force-axis normalization (may differ block to block) ---
    block_info = {}
    for block in blocks:
        bkey = {**key, 'block': block}
        task_setting_id, target_force_lut, feedback_type = (
            experiment.TaskSettings() * experiment.Block() & bkey).fetch1(
            'task_setting_id', 'target_force_lut', 'feedback_type')
        force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign = _get_block_force_axes(
            experiment, subject_id, session, task_setting_id)
        lut, lut_extent, lr_extent, pa_extent = _normalize_lut(
            target_force_lut, force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign)
        block_info[block] = dict(lr_idx=lr_idx, pa_idx=pa_idx, lr_sign=lr_sign, pa_sign=pa_sign,
                                  lut=lut, lut_extent=lut_extent, lr_extent=lr_extent, pa_extent=pa_extent,
                                  feedback_type=feedback_type)

    trial_nums_all, trial_blocks_all = (experiment.BehaviorTrial() & key).fetch('trial', 'block')
    block_by_trial = dict(zip(trial_nums_all.tolist(), trial_blocks_all.tolist()))

    # period boundaries for every trial in the session (see plot_block_force_figure's equivalent) -
    # one joint fetch, not two separate ones, so trial/start/end stay row-aligned regardless of
    # fetch ordering (SessionTrial may include trials BehaviorTrial doesn't, e.g. discarded ones)
    go_by_trial = _event_time_by_trial(experiment, key, 'go')
    threshold_by_trial = _event_time_by_trial(experiment, key, 'threshold crossing')
    reward_by_trial = _event_time_by_trial(experiment, key, 'reward')
    epoch_trial_nums, epoch_trial_starts, epoch_trial_ends = (
        experiment.SessionTrial() * experiment.BehaviorTrial() & key
    ).fetch('trial', 'trial_start_time', 'trial_end_time')
    epoch_windows = _epoch_windows_from_events(go_by_trial, threshold_by_trial, reward_by_trial,
                                                epoch_trial_nums, epoch_trial_starts, epoch_trial_ends)

    if trials:
        blocks_shown = sorted({block_by_trial[int(t)] for t in trials if int(t) in block_by_trial})
        if not blocks_shown:
            raise RuntimeError(f"None of the given trials belong to {subject_id} session {session}.")
    else:
        blocks_shown = blocks

    fig = plt.figure(figsize=(12, 19))
    gs = plt.GridSpec(4, 2, figure=fig, height_ratios=[1, 1, 0.6, 0.8], hspace=0.45, wspace=0.3)

    # --- target LUT(s): one column per block actually represented in the trial selection ---
    lut_vmin = min(np.min(block_info[b]['lut']) for b in blocks_shown)
    lut_vmax = max(np.max(block_info[b]['lut']) for b in blocks_shown)
    inner_lut = gs[0, 0].subgridspec(1, len(blocks_shown), wspace=0.15)
    axes_lut, im_lut = [], None
    for bi, block in enumerate(blocks_shown):
        bd = block_info[block]
        ax_lut = fig.add_subplot(inner_lut[0, bi])
        if force_uniform_range:
            lut_disp, disp_extent = _pad_lut_to_range(bd['lut'], bd['lut_extent'], uniform_force_range)
        else:
            lut_disp = bd['lut'].T
            disp_extent = bd['lut_extent']
        im_lut = ax_lut.imshow(lut_disp, extent=disp_extent, origin='lower', cmap='viridis',
                                aspect='auto', vmin=lut_vmin, vmax=lut_vmax)
        if force_uniform_range:
            ax_lut.set_xlim(uniform_force_range[:2])
            ax_lut.set_ylim(uniform_force_range[2:])
        ax_lut.set_title(f"b{block}: {bd['feedback_type']}", fontsize=8, color=block_colors[block])
        if bi == 0:
            ax_lut.set_xlabel('Left - Right (g)', fontsize=7)
            ax_lut.set_ylabel('Posterior - Anterior (g)', fontsize=7)
        else:
            ax_lut.set_yticklabels([])
        ax_lut.tick_params(labelsize=6)
        axes_lut.append(ax_lut)
    if im_lut is not None:
        fig.colorbar(im_lut, ax=axes_lut, label='reward port speed', fraction=0.046, pad=0.04)

    # --- performance: every trial of the session, each block shaded/color-coded ---
    ax_performance = fig.add_subplot(gs[1, 0])
    for block in blocks:
        color = block_colors[block]
        block_trial_nums = np.array([t for t, b in block_by_trial.items() if b == block])
        if len(block_trial_nums):
            ax_performance.axvspan(block_trial_nums.min() - 0.5, block_trial_nums.max() + 0.5,
                                    color=color, alpha=0.12)
        perf_trials, quiescence_value, response_value = _fetch_quiescence_response(experiment, {**key, 'block': block})
        _plot_quiescence_response(ax_performance, perf_trials, quiescence_value, response_value,
                                   color=color, smoothing_window=perf_smoothing_window,
                                   log_yscale=perf_log_yscale)
    ax_performance.set_title(f'{subject_id} s{session}  {session_date} {session_time}')
    _add_quiescence_response_marker_legend(ax_performance, perf_smoothing_window, bbox_to_anchor=(1.0, -0.2))

    # --- gather force/lickport/lick data across every block shown, restricted to `trials` if
    # given - each block queried separately since its own LR/PA sign convention and per-block
    # sample interval (for filter_window_ms/filter_sigma_ms) may differ from the next ---
    force_trials, lr_traces, pa_traces = [], [], []
    time_trials, trial_starts_l, trial_ends_l, force_times = [], [], [], []
    lp_trials, lp_trial_starts, lp_times, lp_values = [], [], [], []
    lick_trials_raw, lick_times_raw = [], []

    for block in blocks_shown:
        bkey = {**key, 'block': block}
        bd = block_info[block]

        force_traces_0_query = (experiment.TrialForceTrace() * experiment.TrialForceTrace.TrialForceAxis()
                                 * experiment.BehaviorTrial() * experiment.Block() & {**bkey, 'force_axis_idx': 0})
        force_traces_1_query = (experiment.TrialForceTrace.TrialForceAxis() * experiment.BehaviorTrial() * experiment.Block()
                                 & {**bkey, 'force_axis_idx': 1})
        b_trials, b_times, b_f0_ = _keep_trials(trials, *force_traces_0_query.fetch(
            'trial', 'force_trace_time', 'force_trace_value', order_by='trial'))
        if len(b_trials) == 0:
            continue
        _, b_f1_ = _keep_trials(trials, *force_traces_1_query.fetch('trial', 'force_trace_value', order_by='trial'))
        f0_baseline = np.median(np.concatenate(b_f0_))
        f1_baseline = np.median(np.concatenate(b_f1_))
        b_f0 = [f - f0_baseline for f in b_f0_]
        b_f1 = [f - f1_baseline for f in b_f1_]
        b_lr, b_pa = _lr_pa_traces(b_f0, b_f1, bd['lr_idx'], bd['pa_idx'], bd['lr_sign'], bd['pa_sign'])
        sample_interval_s = _estimate_sample_interval(b_times)
        filter_window = ms_to_samples(filter_window_ms, sample_interval_s, minimum=1)
        filter_sigma = ms_to_samples_float(filter_sigma_ms, sample_interval_s, minimum=1e-6)
        b_lr, b_pa = _filter_traces(b_lr, b_pa, filter_method, window=filter_window,
                                     sigma=filter_sigma, polyorder=filter_polyorder)
        b_lr, b_pa = _filter_traces_by_epochs(b_trials, b_times, b_lr, b_pa, epoch_windows, epochs)
        force_trials.extend(int(t) for t in b_trials)
        lr_traces.extend(b_lr)
        pa_traces.extend(b_pa)

        time_query = (experiment.TrialForceTrace() * experiment.BehaviorTrial() * experiment.Block()
                      * experiment.SessionTrial() & bkey)
        # force_trace_time is already in hand from the force fetch above (same trials, same order - checked
        # below), so only the trial timing is fetched here rather than downloading that blob a second time
        b_time_trials, b_trial_starts, b_trial_ends = _keep_trials(trials, *time_query.fetch(
            'trial', 'trial_start_time', 'trial_end_time', order_by='trial'))
        if not np.array_equal(b_time_trials, b_trials):
            raise RuntimeError('trial mismatch between TrialForceTrace and TrialForceTrace.TrialForceAxis fetches')
        time_trials.extend(int(t) for t in b_time_trials)
        trial_starts_l.extend(np.asarray(b_trial_starts, float))
        trial_ends_l.extend(np.asarray(b_trial_ends, float))
        force_times.extend(b_times)

        lickport_query = (experiment.TrialRewardPortCommand() * experiment.BehaviorTrial() * experiment.Block()
                           * experiment.SessionTrial() & bkey)
        b_lp_trials, b_lp_trial_starts, b_lp_times, b_lp_values = _keep_trials(trials, *lickport_query.fetch(
            'trial', 'trial_start_time', 'reward_port_command_time', 'reward_port_command_values', order_by='trial'))
        lp_trials.extend(int(t) for t in b_lp_trials)
        lp_trial_starts.extend(np.asarray(b_lp_trial_starts, float))
        lp_times.extend(b_lp_times)
        lp_values.extend(b_lp_values)

        lick_query = (experiment.TrialEvent() * experiment.BehaviorTrial() * experiment.Block()
                      & {**bkey, 'trial_event_type': 'lick'})
        b_lick_trials, b_lick_times = _keep_trials(trials, *lick_query.fetch('trial', 'trial_event_time'))
        lick_trials_raw.extend(b_lick_trials)
        lick_times_raw.extend(b_lick_times)

    if not force_trials:
        raise RuntimeError(f"No force trace data for the selected trials in {subject_id} session {session}.")
    trial_starts_arr = np.asarray(trial_starts_l, float)
    trial_ends_arr = np.asarray(trial_ends_l, float)

    # --- force distribution + spatial trajectories, merged across every block shown ---
    ax_force_hist = fig.add_subplot(gs[0, 1])
    if force_uniform_range:
        histrange = [uniform_force_range[:2], uniform_force_range[2:]]
    else:
        # union of every shown block's own extent, since they can differ block to block
        lr_extents = [block_info[b]['lr_extent'] for b in blocks_shown]
        pa_extents = [block_info[b]['pa_extent'] for b in blocks_shown]
        histrange = [[min(e[0] for e in lr_extents), max(e[1] for e in lr_extents)],
                     [min(e[0] for e in pa_extents), max(e[1] for e in pa_extents)]]
    forcehist, binx, biny = _force_histogram(lr_traces, pa_traces, histrange)
    if forcehist is not None:
        im_hist = ax_force_hist.imshow(forcehist.T, origin='lower',
                                        extent=[binx[0], binx[-1], biny[0], biny[-1]],
                                        aspect='auto', alpha=1)
        ax_force_hist.set_xlabel('Left - Right (g)')
        ax_force_hist.set_ylabel('Posterior - Anterior (g)')
        plt.colorbar(im_hist, ax=ax_force_hist, label='fraction of time spent')
    ax_force_hist.set_title(f'{len(force_trials)} trials')

    ax_traj = fig.add_subplot(gs[1, 1])
    _plot_force_trajectories(ax_traj, lr_traces, pa_traces, force_uniform_range, uniform_force_range)

    # --- lickport position vs. time, shares its x axis with the force-vs-time panel below ---
    trial_start_by_num = dict(zip(time_trials, trial_starts_arr))
    trial_end_by_num = dict(zip(time_trials, trial_ends_arr))

    def _shade_trial_periods(ax, trial, trial_start, trial_end):
        go_t = go_by_trial.get(trial)
        threshold_t = threshold_by_trial.get(trial)
        reward_t = reward_by_trial.get(trial)
        if go_t is not None:
            quiescence_end = trial_start + go_t
            response_end = trial_start + threshold_t if threshold_t is not None else trial_end
            ax.axvspan(trial_start, quiescence_end, color='gray', alpha=0.15, linewidth=0)
            ax.axvspan(quiescence_end, response_end, color='gold', alpha=0.15, linewidth=0)
        reward_time_abs = trial_start + reward_t if reward_t is not None else (
            trial_start + threshold_t if threshold_t is not None else None)
        if reward_time_abs is not None:
            ax.axvline(reward_time_abs, color='green', linewidth=1.2, alpha=0.8)

    ax_force_time = fig.add_subplot(gs[3, :])
    ax_lickport = fig.add_subplot(gs[2, :], sharex=ax_force_time)
    lickport_carry = None  # last known lickport position, carried across the trial-to-trial gap
    for trial, trial_start, lp_time, lp_val in zip(lp_trials, lp_trial_starts, lp_times, lp_values):
        trial = int(trial)
        trial_end = trial_end_by_num.get(trial, trial_start)
        _shade_trial_periods(ax_lickport, trial, trial_start, trial_end)
        lp_time_arr = np.asarray(lp_time, float)
        lp_val_arr = np.asarray(lp_val, float)
        if len(lp_time_arr) == 0:
            if lickport_carry is not None:
                ax_lickport.step([trial_start, trial_end], [lickport_carry, lickport_carry], where='post',
                                  color='tab:purple', linewidth=0.8, alpha=0.8)
            continue
        lead_val = lickport_carry if lickport_carry is not None else lp_val_arr[0]
        ext_time_abs = np.concatenate([[trial_start], trial_start + lp_time_arr, [trial_end]])
        ext_val = np.concatenate([[lead_val], lp_val_arr, [lp_val_arr[-1]]])
        ax_lickport.step(ext_time_abs, ext_val, where='post', color='tab:purple', linewidth=0.8, alpha=0.8)
        lickport_carry = lp_val_arr[-1]

    lick_abs_times = [trial_start_by_num[int(t)] + float(lt) for t, lt in zip(lick_trials_raw, lick_times_raw)
                       if int(t) in trial_start_by_num]
    if lick_abs_times:
        y0, y1 = ax_lickport.get_ylim()
        tick_height = 0.08 * (y1 - y0)
        ax_lickport.eventplot(lick_abs_times, orientation='horizontal', lineoffsets=y1 - tick_height / 2,
                               linelengths=tick_height, colors='black')
    ax_lickport.set_ylabel('lickport command (mm)')
    plt.setp(ax_lickport.get_xticklabels(), visible=False)  # x axis is shared with the panel below

    for trial, trial_start, trial_end, f_time, lr, pa in zip(
            time_trials, trial_starts_arr, trial_ends_arr, force_times, lr_traces, pa_traces):
        _shade_trial_periods(ax_force_time, trial, trial_start, trial_end)
        abs_time = trial_start + np.asarray(f_time, float)
        ax_force_time.plot(abs_time, lr, '-', color='tab:blue', linewidth=0.7, alpha=0.7)
        ax_force_time.plot(abs_time, pa, '-', color='tab:orange', linewidth=0.7, alpha=0.7)
    if force_uniform_range:
        ax_force_time.set_ylim(min(uniform_force_range[:2].min(), uniform_force_range[2:].min()),
                                max(uniform_force_range[:2].max(), uniform_force_range[2:].max()))
    ax_force_time.set_xlabel('session time (s)')
    ax_force_time.set_ylabel('force (g)')
    fig.subplots_adjust(bottom=0.08)
    ax_force_time.legend(handles=[
        Line2D([0], [0], color='tab:blue', label='Left - Right'),
        Line2D([0], [0], color='tab:orange', label='Posterior - Anterior'),
        Line2D([0], [0], color='tab:purple', label='lickport command'),
        Line2D([0], [0], color='black', marker='|', linestyle='None', markersize=8, label='licks'),
        Patch(color='gray', alpha=0.3, label='quiescence'),
        Patch(color='gold', alpha=0.3, label='response'),
        Line2D([0], [0], color='green', label='reward'),
    ], loc='upper center', bbox_to_anchor=(0.5, -0.15), fontsize=8, ncol=7)

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, f'{subject_id}_s{session}_all_blocks.png'), dpi=150)

    return fig


def plot_session_blocks_overview(subject_id, session,
                                  force_uniform_range=True, uniform_force_range=None,
                                  perf_log_yscale=False, perf_smoothing_window=10,
                                  epochs=None,
                                  filter_method=None, filter_window_ms=50.0, filter_sigma_ms=20.0,
                                  filter_polyorder=3, fig_dir=None):
    """Session-level overview across all blocks of one or more sessions.

    session: a single session id, or an iterable of session ids to overlay on one figure. Every
    block of every given session becomes a column (ordered by session, then block).

    Row 1: for every rewarded trial (one panel), the quiescence duration (trial start ->
           response period start, '^') and response duration (response period start ->
           threshold crossing, '.'), with each block's trial range highlighted and
           color-coded. Y axis is log-scaled if perf_log_yscale is True. With multiple
           sessions, this is a single row with each session's trials placed back-to-back
           (offset so trial numbers from different sessions never collide) and a vertical
           divider + date label marking each session boundary.
    Row 2: each block's target LUT, side by side, sharing the same axes and colormap.
    Row 3: each block's force distribution histogram, side by side, sharing the
           same axes and colormap.
    Row 4: each block's force trajectories (early=blue, late=red), side by side.

    X is always Left-Right (L<0, R>0) and Y is always Posterior-Anterior (P<0, A>0).

    epochs restricts rows 3 and 4 (histogram, trajectories) to samples falling within the
    given trial epoch(s): any subset of ('quiescence', 'response', 'reward'). None (or a
    set covering all three) means no restriction.

    filter_method smooths each trial's force trace (per-trial, per-block, before the epoch
    restriction above) with one of FILTER_METHODS: None/'none' (no filtering), 'boxcar'
    (moving average, `filter_window_ms`), 'median' (`filter_window_ms`), 'gaussian'
    (`filter_sigma_ms`), or 'savgol' (Savitzky-Golay polynomial fit, `filter_window_ms` and
    `filter_polyorder`). `filter_window_ms`/`filter_sigma_ms` are converted to samples using
    each block's own force trace sample interval.

    If fig_dir is given, saves to
    '{fig_dir}/{subject_id}_s{session(s)}_blocks_overview.png'. Returns the figure.
    """
    from ndnf_pipeline import experiment

    if uniform_force_range is None:
        uniform_force_range = DEFAULT_UNIFORM_FORCE_RANGE

    sessions = sorted({session}) if np.isscalar(session) else sorted(set(session))
    if not sessions:
        raise RuntimeError("No sessions given.")
    multi_session = len(sessions) > 1

    # --- gather everything needed per block up front, so rows 2 and 3 can share vmin/vmax
    # (LUT and histogram), and row 1 can lay every session's trials out on one shared
    # x-axis. session_info accumulates,
    # per session, the trial-number offset (see GAP below) that row 1 shifts that session's
    # trials by, plus its own min/max raw trial number and date/time (for the boundary label).
    GAP = 2  # spacing (in trial-number units) left between consecutive sessions' spans on row 1
    block_data = []
    session_info = []
    trial_offset = 0
    empty_sessions = []
    for sess in sessions:
        available_blocks = np.sort((experiment.Block() & {'subject_id': subject_id, 'session': sess}).fetch('block'))
        if len(available_blocks) == 0:
            # e.g. a session that's been created but has no completed blocks logged yet (still
            # running / not fully ingested) - skip it rather than failing the whole plot
            empty_sessions.append(sess)
            continue
        session_date, session_time = (experiment.Session() & {'subject_id': subject_id, 'session': sess}).fetch1('session_date', 'session_time')

        session_min_trial = None
        session_max_trial = None
        for block in available_blocks:
            key = {'subject_id': subject_id, 'session': sess, 'block': block}
            task_setting_id, target_force_lut = (experiment.TaskSettings() * experiment.Block() & key).fetch1('task_setting_id', 'target_force_lut')
            force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign = _get_block_force_axes(experiment, subject_id, sess, task_setting_id)
            lut, lut_extent, lr_extent, pa_extent = _normalize_lut(target_force_lut, force_axes_dict, lr_idx, pa_idx, lr_sign, pa_sign)

            force_traces_0_query = (experiment.TrialForceTrace() * experiment.TrialForceTrace.TrialForceAxis()
                                     * experiment.BehaviorTrial() * experiment.Block() & {**key, 'force_axis_idx': 0})
            force_trials, force_trace_times, force_traces_0_ = force_traces_0_query.fetch(
                'trial', 'force_trace_time', 'force_trace_value', order_by='trial')
            force_traces_1_ = (experiment.TrialForceTrace.TrialForceAxis() * experiment.BehaviorTrial() * experiment.Block()
                                & {**key, 'force_axis_idx': 1}).fetch('force_trace_value', order_by='trial')
            f0_baseline = np.median(np.concatenate(force_traces_0_))
            f1_baseline = np.median(np.concatenate(force_traces_1_))
            force_traces_0 = [f - f0_baseline for f in force_traces_0_]
            force_traces_1 = [f - f1_baseline for f in force_traces_1_]
            lr_traces, pa_traces = _lr_pa_traces(force_traces_0, force_traces_1, lr_idx, pa_idx, lr_sign, pa_sign)
            sample_interval_s = _estimate_sample_interval(force_trace_times)
            filter_window = ms_to_samples(filter_window_ms, sample_interval_s, minimum=1)
            filter_sigma = ms_to_samples_float(filter_sigma_ms, sample_interval_s, minimum=1e-6)
            lr_traces, pa_traces = _filter_traces(lr_traces, pa_traces, filter_method, window=filter_window,
                                                   sigma=filter_sigma, polyorder=filter_polyorder)
            epoch_windows = _fetch_epoch_windows(experiment, key)
            lr_traces, pa_traces = _filter_traces_by_epochs(force_trials, force_trace_times, lr_traces, pa_traces,
                                                             epoch_windows, epochs)

            histrange = [uniform_force_range[:2], uniform_force_range[2:]] if force_uniform_range else [lr_extent, pa_extent]
            forcehist, binx, biny = _force_histogram(lr_traces, pa_traces, histrange)

            block_trials = (experiment.BehaviorTrial() & key).fetch('trial')
            quiescence_trial, quiescence_value, response_value = _fetch_quiescence_response(experiment, key)

            block_data.append(dict(session=sess, block=block, lut=lut, lut_extent=lut_extent,
                                    forcehist=forcehist, binx=binx, biny=biny,
                                    lr_traces=lr_traces, pa_traces=pa_traces,
                                    block_trials=block_trials,
                                    quiescence_trial=quiescence_trial,
                                    quiescence_value=quiescence_value,
                                    response_value=response_value))
            if len(block_trials):
                lo, hi = int(block_trials.min()), int(block_trials.max())
                session_min_trial = lo if session_min_trial is None else min(session_min_trial, lo)
                session_max_trial = hi if session_max_trial is None else max(session_max_trial, hi)

        session_info.append(dict(session=sess, session_date=session_date, session_time=session_time,
                                  offset=trial_offset, min_trial=session_min_trial, max_trial=session_max_trial))
        if session_min_trial is not None:
            trial_offset += (session_max_trial - session_min_trial + 1) + GAP

    if not block_data:
        # fail with a clear, actionable message here rather than a bare "min() iterable
        # argument is empty" further down
        raise RuntimeError(f"No blocks found for {subject_id} session(s) {', '.join(map(str, empty_sessions))}.")
    if empty_sessions:
        print(f"Skipping {subject_id} session(s) {', '.join(map(str, empty_sessions))}: no blocks found.")
    sessions = [s for s in sessions if s not in empty_sessions]
    multi_session = len(sessions) > 1

    n_blocks = len(block_data)
    block_colors = plt.cm.tab10(np.arange(max(n_blocks, 1)) % 10)
    offset_by_session = {si['session']: si['offset'] for si in session_info}

    lut_vmin = min(np.min(bd['lut']) for bd in block_data)
    lut_vmax = max(np.max(bd['lut']) for bd in block_data)
    hist_vals = [bd['forcehist'] for bd in block_data if bd['forcehist'] is not None]
    hist_vmin = min(np.min(h) for h in hist_vals) if hist_vals else None
    hist_vmax = max(np.max(h) for h in hist_vals) if hist_vals else None

    fig = plt.figure(figsize=(4 * max(n_blocks, 1), 13.5))
    gs = plt.GridSpec(4, max(n_blocks, 1), figure=fig, height_ratios=[1, 1.1, 1.1, 1.1], hspace=0.5, wspace=0.3)

    # --- row 1: quiescence & response durations, blocks highlighted. With multiple sessions,
    # each session's trials are shifted right by its offset (see session_info above) so they sit
    # back-to-back on one shared x-axis instead of overlapping. ---
    ax_perf = fig.add_subplot(gs[0, :])
    for bd, color in zip(block_data, block_colors):
        offset = offset_by_session[bd['session']]
        if len(bd['block_trials']):
            ax_perf.axvspan(bd['block_trials'].min() + offset - 0.5, bd['block_trials'].max() + offset + 0.5,
                             color=color, alpha=0.15)
        _plot_quiescence_response(ax_perf, bd['quiescence_trial'] + offset, bd['quiescence_value'], bd['response_value'],
                                   color=color, smoothing_window=perf_smoothing_window,
                                   log_yscale=perf_log_yscale)
    if multi_session:
        for si in session_info:
            if si['min_trial'] is None:
                continue
            left = si['offset'] - 0.5
            if si is not session_info[0]:
                ax_perf.axvline(left, color='gray', linestyle='--', linewidth=1, alpha=0.7)
            mid = si['offset'] + (si['max_trial'] - si['min_trial']) / 2
            # placed just below the (tick-less, in the multi-session case) x-axis rather than
            # above the plot, so it never collides with the title or with data near the top
            ax_perf.text(mid, -0.04, f"s{si['session']}  {si['session_date']}",
                          transform=ax_perf.get_xaxis_transform(),
                          ha='center', va='top', fontsize=8)
        ax_perf.set_xticks([])
    ax_perf.set_xlabel('trial#' if not multi_session else '')
    if multi_session:
        ax_perf.set_title(f"{subject_id}  ({', '.join(f's{si['session']}' for si in session_info)})")
    else:
        si0 = session_info[0]
        ax_perf.set_title(f"{subject_id} s{si0['session']}  {si0['session_date']} {si0['session_time']}")
    # shrink row 1's own axes and put the marker legend in the freed-up strip to its right,
    # so it never sits on top of the data
    pos = ax_perf.get_position()
    legend_width = 0.15
    ax_perf.set_position([pos.x0, pos.y0, pos.width - legend_width, pos.height])
    _add_quiescence_response_marker_legend(ax_perf, perf_smoothing_window, bbox_to_anchor=(1.02, 1.0),
                                            loc='upper left', ncol=1)

    # --- row 2: target LUTs side by side, shared axes + colormap ---
    axes_lut = []
    im_lut = None
    for bi, (bd, color) in enumerate(zip(block_data, block_colors)):
        ax_lut = fig.add_subplot(gs[1, bi])
        if force_uniform_range:
            lut_disp, lut_disp_extent = _pad_lut_to_range(bd['lut'], bd['lut_extent'], uniform_force_range)
        else:
            lut_disp = bd['lut'].T
            lut_disp_extent = bd['lut_extent']
        im_lut = ax_lut.imshow(lut_disp, extent=lut_disp_extent, origin='lower', cmap='viridis',
                                aspect='auto', vmin=lut_vmin, vmax=lut_vmax)
        if force_uniform_range:
            ax_lut.set_xlim(uniform_force_range[:2])
            ax_lut.set_ylim(uniform_force_range[2:])
        ax_lut.set_title(f"s{bd['session']} b{bd['block']}" if multi_session else f"block {bd['block']}", color=color)
        axes_lut.append(ax_lut)
    if im_lut is not None:
        fig.colorbar(im_lut, ax=axes_lut, label='reward port speed')

    # --- row 3: force histograms side by side, shared axes + colormap ---
    axes_hist = []
    im_hist = None
    for bi, (bd, color) in enumerate(zip(block_data, block_colors)):
        ax_hist = fig.add_subplot(gs[2, bi])
        if bd['forcehist'] is not None:
            im_hist = ax_hist.imshow(bd['forcehist'].T, origin='lower',
                                      extent=[bd['binx'][0], bd['binx'][-1], bd['biny'][0], bd['biny'][-1]],
                                      aspect='auto', vmin=hist_vmin, vmax=hist_vmax)
        elif force_uniform_range:
            ax_hist.set_xlim(uniform_force_range[:2])
            ax_hist.set_ylim(uniform_force_range[2:])
        if bi == 0:
            ax_hist.set_ylabel('Posterior - Anterior (g)')
        axes_hist.append(ax_hist)
    if im_hist is not None:
        fig.colorbar(im_hist, ax=axes_hist, label='fraction of time spent (log)')

    # --- row 4: force trajectories side by side ---
    # one shared colorbar for the whole row: each block's trajectories are already
    # colored by *fractional* trial position (0=first, 1=last), so a single colorbar
    # labeled first...last applies across blocks even though they have different trial counts
    axes_traj = []
    mid_col = max(n_blocks, 1) // 2
    for bi, (bd, color) in enumerate(zip(block_data, block_colors)):
        ax_traj = fig.add_subplot(gs[3, bi])
        _plot_force_trajectories(ax_traj, bd['lr_traces'], bd['pa_traces'], force_uniform_range, uniform_force_range,
                                  title=None, ylabel=False, add_colorbar=False)
        if bi != mid_col:
            ax_traj.set_xlabel('')
        axes_traj.append(ax_traj)
    sm_traj = cm.ScalarMappable(cmap=cm.coolwarm, norm=plt.Normalize(vmin=0, vmax=1))
    sm_traj.set_array([])
    cbar_traj = fig.colorbar(sm_traj, ax=axes_traj, label='trial (within block)')
    cbar_traj.set_ticks([0, 1])
    cbar_traj.set_ticklabels(['first', 'last'])

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        session_tag = '-'.join(str(s) for s in sessions)
        fig.savefig(os.path.join(fig_dir, f'{subject_id}_s{session_tag}_blocks_overview.png'), dpi=150)

    return fig


def plot_water_restriction_overview(lab, highlight_subject_id=None, fig_dir=None):
    """Relative weight, water consumed, and raw weight over time for every subject on water restriction.

    If highlight_subject_id is given, that subject's lines are drawn thicker.
    If fig_dir is given, saves to '{fig_dir}/water_restriction_overview.png'.
    Returns the figure.
    """
    import matplotlib.dates as mdates

    wr_epochs = lab.WaterRestriction().fetch('subject_id', 'water_restriction_epoch_id', 'wr_start_weight', as_dict=True)
    fig = plt.figure(figsize=(12, 8))
    ax_weight = fig.add_subplot(3, 1, 1)
    ax_water = fig.add_subplot(3, 1, 2, sharex=ax_weight)
    ax_weight_real = fig.add_subplot(3, 1, 3, sharex=ax_weight)
    for wr_epoch in wr_epochs:
        subject_id = wr_epoch['subject_id']
        water_restriction_log = lab.WaterRestriction().WaterRestrictionLog() & {
            'subject_id': subject_id, 'water_restriction_epoch_id': wr_epoch['water_restriction_epoch_id']}
        if len(water_restriction_log) == 0:
            continue
        baseline_weight = wr_epoch['wr_start_weight']  # each epoch is relative to its own start weight
        dates = water_restriction_log.fetch('log_datetime')
        weights = np.asarray(water_restriction_log.fetch('weight'), float)
        weights_after = np.asarray(water_restriction_log.fetch('weight_after_watering'), float)
        water_consumed = weights_after - weights
        relative_weights = weights / float(baseline_weight) * 100
        linewidth = 2.5 if subject_id == highlight_subject_id else 1
        ax_weight.plot(dates, relative_weights, 'o-', label=subject_id, linewidth=linewidth)
        ax_water.plot(dates, water_consumed, 'o-', label=subject_id, linewidth=linewidth)
        ax_weight_real.plot(dates, weights, 'o-', label=subject_id, linewidth=linewidth)

    ax_weight.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_weight.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    for label in ax_weight_real.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')
    ax_weight.set_ylabel('Relative weight (%)')
    ax_water.set_ylabel('Water consumed (ml)')
    ax_weight_real.set_ylabel('Weight (g)')
    ax_weight_real.set_xlabel('date')
    ax_weight.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    fig.tight_layout()

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, 'water_restriction_overview.png'), dpi=150)
    return fig


def plot_trials_per_mouse(lab, experiment, subject_ids=None, fig_dir=None):
    """Bar chart of total trial count per subject that has run at least one trial.

    If subject_ids is given, only those subjects are shown (still restricted to ones
    with at least one trial); otherwise every subject with trials is shown.
    If fig_dir is given, saves to '{fig_dir}/trials_per_mouse.png'.
    Returns the figure.
    """
    mouse_ids = np.sort(lab.Subject.fetch('subject_id'))
    trial_nums = np.array([len(experiment.SessionTrial() & {'subject_id': m}) for m in mouse_ids])
    keep = trial_nums > 0
    if subject_ids:
        keep = keep & np.isin(mouse_ids, list(subject_ids))

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(mouse_ids[keep], trial_nums[keep])
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')
    ax.set_xlabel('Mouse ID')
    ax.set_ylabel('Number of Trials')
    fig.tight_layout()

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, 'trials_per_mouse.png'), dpi=150)
    return fig


def _fetch_session_trend(experiment, subject_id, sessions=None):
    """Per-session (date, trial count, session duration, reward count, success rate) arrays
    for one subject, sorted by session.

    duration is in minutes (session length, from session start to the last trial's end);
    success_rate is hit trials / total trials as a percentage (0-100); reward_count is the
    number of 'reward' TrialEvents delivered that session.

    sessions restricts the result to just those session ids (e.g. the ones currently
    selected in the GUI); None (the default) uses every session the subject has.
    """
    available_sessions = np.sort((experiment.Session() & {'subject_id': subject_id}).fetch('session'))
    if sessions:
        wanted = set(int(s) for s in sessions)
        available_sessions = np.array([s for s in available_sessions if int(s) in wanted])
    dates, trial_nums, durations, reward_counts, success_rates = [], [], [], [], []
    for session in available_sessions:
        skey = {'subject_id': subject_id, 'session': int(session)}
        trials = (experiment.SessionTrial() & skey).fetch('trial')
        trial_nums.append(len(trials))
        hits = len(experiment.BehaviorTrial() & {**skey, 'outcome': 'hit'})
        success_rates.append(100 * hits / len(trials) if len(trials) > 0 else np.nan)
        reward_counts.append(len(experiment.TrialEvent() & {**skey, 'trial_event_type': 'reward'}))
        if len(trials) > 0:
            duration_s = float((experiment.SessionTrial() & {**skey, 'trial': int(np.max(trials))}).fetch1('trial_end_time'))
        else:
            duration_s = np.nan
        durations.append(duration_s / 60.0)
        dates.append((experiment.Session() & skey).fetch1('session_date'))
    return dict(session=available_sessions, date=np.array(dates), trial_num=np.array(trial_nums),
                duration_min=np.array(durations, dtype=float), reward_count=np.array(reward_counts),
                success_rate=np.array(success_rates, dtype=float))


def _add_trend_line(ax, sessions, values):
    """Overlay a linear least-squares trend line across sessions (skipping NaNs). The slope,
    shown in the legend, gives an objective read on whether performance is improving
    (positive), flat, or getting worse (negative) session to session."""
    valid = ~np.isnan(values)
    if valid.sum() < 2:
        return
    slope, intercept = np.polyfit(sessions[valid], values[valid], 1)
    ax.plot(sessions, slope * sessions + intercept, '--', color='gray', alpha=0.8,
            label=f'trend ({slope:+.2f}/session)')
    ax.legend(fontsize=7, loc='best')


def _label_sessions_by_date(ax, sessions, dates):
    """Replace an axis's bare session-number ticks with their calendar dates, so the spacing
    between training days is legible at a glance."""
    ax.set_xticks(sessions)
    ax.set_xticklabels([d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d) for d in dates],
                        rotation=45, ha='right', fontsize=8)
    ax.set_xlabel('session date')


def _add_session_hover_cursor(entries):
    """Attach an mplcursors hover tooltip to session-trend line/bar plots.

    entries: list of (artist, label, sessions, dates, values) tuples -- label is shown in
    the tooltip (e.g. a subject_id) or None to omit it. Hovering a point shows its session
    number, date, and value, since the plotted x axis only shows session number/date and the
    raw value otherwise has to be read off a possibly-crowded y axis. Reading the value from
    `values` (rather than the hovered artist's own position) keeps this working the same way
    for both a line (one artist covering every session, nearest-point lookup by x) and a bar
    (one artist per session, so its single entry is used directly).
    """
    import mplcursors

    meta = {artist: (label, sessions, dates, values) for artist, label, sessions, dates, values in entries}

    def _on_add(sel):
        label, sessions, dates, values = meta[sel.artist]
        if len(sessions) == 1:
            idx = 0
        else:
            x, _ = sel.target
            idx = int(np.argmin(np.abs(sessions - x)))
        date = dates[idx]
        date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
        prefix = f"{label}\n" if label else ""
        sel.annotation.set_text(f"{prefix}session {sessions[idx]} ({date_str})\n{values[idx]:.3g}")

    mplcursors.cursor(list(meta), hover=True).connect("add", _on_add)


def _plot_trend_series(ax, sessions, values, dates, color, style='line', label=None):
    """Plot one per-session series on ax as either connected points ('line') or bars ('bar').

    Returns a list of hover entries ready for _add_session_hover_cursor: one per bar (each
    already tied to its own exact session/date/value) for 'bar' style, or a single entry
    covering the whole line (nearest-point lookup at hover time) for 'line' style.
    """
    if style == 'bar':
        bars = ax.bar(sessions, values, width=0.8, color=color, alpha=0.85, label=label)
        return [(bar, label, np.array([s]), np.array([d]), np.array([v]))
                for bar, s, d, v in zip(bars, sessions, dates, values)]
    line, = ax.plot(sessions, values, 'o-', color=color, label=label)
    return [(line, label, sessions, dates, values)]


def plot_subject_behavior_trend(experiment, subject_id, sessions=None, plot_style='line', fig_dir=None):
    """Per-session trial count, session duration, reward count, and success rate for one
    subject -- a learning-curve overview to judge, session to session, whether the animal is
    improving (and so whether the task is ready to be made harder). Hover a point for its
    exact session/date/value. The success-rate panel carries a linear trend line whose slope
    (in the legend) is a single objective improving/flat/worsening number.

    sessions restricts the plot to just those session ids (e.g. the ones currently selected
    in the GUI); None (the default) shows every session the subject has.

    plot_style is 'line' (connected points, default) or 'bar' (one bar per session) -- purely
    cosmetic, same data and trend line either way.

    If fig_dir is given, saves to '{fig_dir}/{subject_id}_behavior_trend.png'.
    Returns the figure.
    """
    import seaborn as sns

    trend = _fetch_session_trend(experiment, subject_id, sessions=sessions)
    session_nums = trend['session']

    with sns.axes_style('whitegrid'):
        fig = plt.figure(figsize=(8, 10))
        ax1 = fig.add_subplot(4, 1, 1)
        ax2 = fig.add_subplot(4, 1, 2, sharex=ax1)
        ax3 = fig.add_subplot(4, 1, 3, sharex=ax1)
        ax4 = fig.add_subplot(4, 1, 4, sharex=ax1)

        hover_entries = []
        hover_entries += _plot_trend_series(ax1, session_nums, trend['trial_num'], trend['date'],
                                             'tab:blue', style=plot_style)
        ax1.set_ylabel('trials')
        ax1.set_title(f'{subject_id} behavior overview')

        hover_entries += _plot_trend_series(ax2, session_nums, trend['duration_min'], trend['date'],
                                             'tab:orange', style=plot_style)
        ax2.set_ylabel('duration (min)')

        hover_entries += _plot_trend_series(ax3, session_nums, trend['reward_count'], trend['date'],
                                             'tab:green', style=plot_style)
        ax3.set_ylabel('rewards')

        hover_entries += _plot_trend_series(ax4, session_nums, trend['success_rate'], trend['date'],
                                             'tab:red', style=plot_style)
        _add_trend_line(ax4, session_nums, trend['success_rate'])
        ax4.set_ylabel('success rate (%)')
        ax4.set_ylim(0, 100)

        for ax in (ax1, ax2, ax3):
            plt.setp(ax.get_xticklabels(), visible=False)
        _label_sessions_by_date(ax4, session_nums, trend['date'])
        _add_session_hover_cursor(hover_entries)
        fig.tight_layout()

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, f'{subject_id}_behavior_trend.png'), dpi=150)
    return fig


def plot_subject_behavior_trends(experiment, subject_ids, plot_style='line', fig_dir=None):
    """Per-session trial count, session duration, reward count, and success rate for multiple
    subjects, overlaid -- lets several animals' learning curves be compared directly.

    Each subject gets its own color and a legend entry; hover a point for its exact
    session/date/value. If subject_ids is empty, returns an empty placeholder figure
    (nothing to fetch/plot).

    plot_style is 'line' (connected points, default) or 'bar' (one bar per session) -- purely
    cosmetic, same data either way. 'line' reads more clearly than 'bar' once more than a
    couple of subjects' sessions overlap on the same x position.

    If fig_dir is given, saves to '{fig_dir}/subject_behavior_trends.png'.
    Returns the figure.
    """
    import seaborn as sns

    with sns.axes_style('whitegrid'):
        fig = plt.figure(figsize=(8, 10))
        ax1 = fig.add_subplot(4, 1, 1)
        ax2 = fig.add_subplot(4, 1, 2, sharex=ax1)
        ax3 = fig.add_subplot(4, 1, 3, sharex=ax1)
        ax4 = fig.add_subplot(4, 1, 4, sharex=ax1)

        if subject_ids:
            colors = sns.color_palette('tab10', n_colors=len(subject_ids))
            hover_entries = []
            for subject_id, color in zip(subject_ids, colors):
                trend = _fetch_session_trend(experiment, subject_id)
                session_nums = trend['session']
                hover_entries += _plot_trend_series(ax1, session_nums, trend['trial_num'], trend['date'],
                                                     color, style=plot_style, label=subject_id)
                hover_entries += _plot_trend_series(ax2, session_nums, trend['duration_min'], trend['date'],
                                                     color, style=plot_style, label=subject_id)
                hover_entries += _plot_trend_series(ax3, session_nums, trend['reward_count'], trend['date'],
                                                     color, style=plot_style, label=subject_id)
                hover_entries += _plot_trend_series(ax4, session_nums, trend['success_rate'], trend['date'],
                                                     color, style=plot_style, label=subject_id)
            ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
            _add_session_hover_cursor(hover_entries)
        else:
            ax2.text(0.5, 0.5, 'Select one or more mice to show session trends',
                      ha='center', va='center', transform=ax2.transAxes, color='gray')

        ax1.set_ylabel('trials')
        ax2.set_ylabel('duration (min)')
        ax3.set_ylabel('rewards')
        ax4.set_ylabel('success rate (%)')
        ax4.set_ylim(0, 100)
        for ax in (ax1, ax2, ax3):
            plt.setp(ax.get_xticklabels(), visible=False)
        ax4.set_xlabel('session')
        fig.tight_layout()

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, 'subject_behavior_trends.png'), dpi=150)
    return fig
