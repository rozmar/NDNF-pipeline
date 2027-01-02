import datajoint as dj
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from ndnf_pipeline.utils.pipeline_tools import get_schema_name
from ndnf_pipeline import experiment, analysis_log

schema = dj.schema(get_schema_name('behavior_analysis'), locals())



@schema
class BlockStatistics(dj.Computed):
    definition = """
    -> experiment.Block
    ---
    time_to_first_reward: decimal(9, 5)  # (s) threshold crossing time in the first rewarded trial
    time_to_last_rewards = null: decimal(9, 5)  # (s) median threshold crossing time over last 5 rewarded trials
    n_rewarded_trials: smallint          # number of rewarded trials in the block
    """

    class ExpFit(dj.Part):
        definition = """
        -> master
        ---
        first_trial_value: float  # (s) fitted time-to-reward at trial 0
        steady_state: float       # (s) asymptotic time-to-reward
        time_constant: float      # (trials) exponential time constant tau
        r_squared: float          # goodness of fit
        """

    class InvFit(dj.Part):
        definition = """
        -> master
        ---
        first_trial_value: float  # (s) fitted time-to-reward at trial 0
        steady_state: float       # (s) asymptotic time-to-reward
        time_constant: float      # (trials) 1/x time constant
        r_squared: float          # goodness of fit
        """

    def make(self, key):
        rewarded_trials, times_to_reward = (
            experiment.TrialEvent() * experiment.BehaviorTrial() * experiment.Block()
            & key & {'trial_event_type': 'threshold crossing'}
        ).fetch('trial', 'trial_event_time', order_by='trial')

        if len(rewarded_trials) == 0:
            return

        times_to_reward = times_to_reward.astype(float)

        # re-index trials from 0 relative to block start
        first_trial = int((experiment.BehaviorTrial() & key).fetch('trial').min())
        trial_in_block = (rewarded_trials - first_trial).astype(float)

        if len(rewarded_trials)<6:
            time_to_last_rewards = np.nan
        else:
            time_to_last_rewards = float(np.median(times_to_reward[-6:-1]))

        self.insert1({**key,
                      'time_to_first_reward': float(times_to_reward[0]),
                      'time_to_last_rewards': time_to_last_rewards,
                      'n_rewarded_trials': len(rewarded_trials)})

        if len(rewarded_trials) < 4:
            return

        t = trial_in_block
        y = times_to_reward
        p0 = [y[0], y[-1], max(len(t) / 3, 1.0)]
        bounds = ([0, 0, 0.1], [np.inf, np.inf, np.inf])

        def exp_decay(t, first_val, steady_state, tau):
            return steady_state + (first_val - steady_state) * np.exp(-t / tau)

        def inv_decay(t, first_val, steady_state, tau):
            return steady_state + (first_val - steady_state) * tau / (t + tau)

        for fit_fn, part_table in [(exp_decay, self.ExpFit()), (inv_decay, self.InvFit())]:
            try:
                popt, _ = curve_fit(fit_fn, t, y, p0=p0, bounds=bounds, maxfev=5000)
                y_pred = fit_fn(t, *popt)
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
                part_table.insert1({**key,
                                    'first_trial_value': float(popt[0]),
                                    'steady_state': float(popt[1]),
                                    'time_constant': float(popt[2]),
                                    'r_squared': r_squared})
            except RuntimeError:
                pass




@schema
class TouchDetectionParams(dj.Lookup):
    definition = """
    touch_param_id: smallint
    ---
    smooth_window_time: float  # (s) boxcar smoothing window applied to each force axis
    sd_window_time: float      # (s) rolling SD window applied to force magnitude
    sd_threshold: float        # (g) SD threshold above which contact is detected
    force_threshold: float     # (g) smoothed force magnitude above which contact is always detected
    """
    contents = [
        {'touch_param_id': 0, 'smooth_window_time': 0.3, 'sd_window_time': 0.05,
         'sd_threshold': 0.05, 'force_threshold': 10.0}
    ]


@schema
class SaturationDetectionParams(dj.Lookup):
    definition = """
    sat_param_id: smallint
    ---
    smooth_window_time: float  # (s) boxcar smoothing window
    sd_window_time: float      # (s) rolling SD window
    force_threshold: float     # (g) |force| on a single axis must exceed this
    sd_threshold: float        # (g) rolling SD must be below this (flatline = saturated)
    """
    contents = [
        {'sat_param_id': 0, 'smooth_window_time': 0.01, 'sd_window_time': 0.01,
         'force_threshold': 120.0, 'sd_threshold': 0.05}
    ]


@schema
class TrialSaturationTimes(dj.Computed):
    definition = """
    -> experiment.TrialForceTrace
    -> SaturationDetectionParams
    ---
    n_saturation_epochs: smallint  # total across all axes
    """

    class SaturationEpoch(dj.Part):
        definition = """
        -> master
        -> experiment.TrialForceTrace.TrialForceAxis
        epoch_idx: smallint
        ---
        start_idx: int
        end_idx: int
        start_time: float    # (s) from trial start
        end_time: float      # (s) from trial start
        duration: float      # (s)
        """

    def make(self, key):
        params = (SaturationDetectionParams & key).fetch1()

        force_trace_time = (experiment.TrialForceTrace & key).fetch1('force_trace_time')
        if len(force_trace_time) < 2:
            self.insert1({**key, 'n_saturation_epochs': 0})
            return
        sample_interval  = float(np.median(np.diff(force_trace_time)))

        smooth_window = max(1, int(params['smooth_window_time'] / sample_interval))
        sd_window     = max(2, int(params['sd_window_time'] / sample_interval))
        half_w        = smooth_window // 2

        axis_indices, axis_values = (experiment.TrialForceTrace.TrialForceAxis & key
                                      & 'force_axis_idx < 2').fetch(
            'force_axis_idx', 'force_trace_value', order_by='force_axis_idx'
        )

        all_epochs = []

        for force_axis_idx, raw in zip(axis_indices, axis_values):
            smoothed = np.convolve(raw, np.ones(smooth_window) / smooth_window, mode='valid')
            sd       = pd.Series(smoothed).rolling(window=sd_window).std()

            saturated = (
                (np.abs(smoothed) > params['force_threshold']) &
                (sd < params['sd_threshold']).fillna(False).values
            )

            smooth_time = force_trace_time[half_w: half_w + len(smoothed)]
            if len(smooth_time) < len(smoothed):
                smooth_time = force_trace_time[0] + np.arange(len(smoothed)) * sample_interval

            if not saturated.any():
                continue

            padded  = np.concatenate([[False], saturated, [False]]).astype(int)
            changes = np.diff(padded)
            starts  = np.where(changes ==  1)[0]
            ends    = np.where(changes == -1)[0] - 1

            for epoch_idx, (start, end) in enumerate(zip(starts, ends)):
                all_epochs.append({
                    **key,
                    'force_axis_idx': int(force_axis_idx),
                    'epoch_idx':      epoch_idx,
                    'start_idx':      int(start),
                    'end_idx':        int(end),
                    'start_time':     float(smooth_time[start]),
                    'end_time':       float(smooth_time[end]),
                    'duration':       float((end - start + 1) * sample_interval),
                })

        self.insert1({**key, 'n_saturation_epochs': len(all_epochs)})
        self.SaturationEpoch.insert(all_epochs)


@schema
class TrialTouchTimes(dj.Computed):
    definition = """
    -> TrialSaturationTimes
    -> TouchDetectionParams
    ---
    n_touch_epochs: smallint  # number of contiguous touch epochs detected
    """

    class TouchEpoch(dj.Part):
        definition = """
        -> master
        is_touch: bool       # True = touch, False = no touch
        epoch_idx: smallint  # index within touch or no-touch epochs separately
        ---
        start_idx: int       # start sample index into the smoothed trace (inclusive)
        end_idx: int         # end sample index into the smoothed trace (inclusive)
        start_time: float    # (s) from trial start
        end_time: float      # (s) from trial start
        duration: float      # (s)
        """

    def make(self, key):
        params = (TouchDetectionParams & key).fetch1()

        force_trace_time = (experiment.TrialForceTrace & key).fetch1('force_trace_time')
        if len(force_trace_time) < 2:
            self.insert1({**key, 'n_touch_epochs': 0})
            return
        sample_interval = float(np.median(np.diff(force_trace_time)))

        smooth_window = max(1, int(params['smooth_window_time'] / sample_interval))
        sd_window     = max(2, int(params['sd_window_time'] / sample_interval))

        axis_indices, axis_values = (experiment.TrialForceTrace.TrialForceAxis & key
                                      & 'force_axis_idx < 2').fetch(
            'force_axis_idx', 'force_trace_value', order_by='force_axis_idx'
        )
        force_axes = {int(idx): val for idx, val in zip(axis_indices, axis_values)}

        smoothed = {
            ax: np.convolve(force_axes[ax], np.ones(smooth_window) / smooth_window, mode='valid')
            for ax in force_axes
        }
        n_smooth = min(len(v) for v in smoothed.values())
        force_magnitude_smooth = np.sqrt(sum(smoothed[ax][:n_smooth] ** 2 for ax in smoothed))

        force_magnitude_smooth_sd = pd.Series(force_magnitude_smooth).rolling(window=sd_window).std()
        # copy: pandas copy-on-write returns read-only arrays, and contact_times is modified in place below
        contact_times = (force_magnitude_smooth_sd > params['sd_threshold']).fillna(False).to_numpy(copy=True)

        # High force magnitude is always touch, regardless of SD
        contact_times |= (force_magnitude_smooth > params['force_threshold'])

        half_w = smooth_window // 2
        smooth_time = force_trace_time[half_w: half_w + n_smooth]
        if len(smooth_time) < n_smooth:
            smooth_time = force_trace_time[0] + np.arange(n_smooth) * sample_interval

        # Saturated windows on any channel are always touch
        sat_starts, sat_ends = (TrialSaturationTimes.SaturationEpoch & key).fetch(
            'start_time', 'end_time'
        )
        for sat_start, sat_end in zip(sat_starts, sat_ends):
            contact_times[
                (smooth_time >= float(sat_start)) & (smooth_time <= float(sat_end))
            ] = True

        if len(contact_times) == 0:
            self.insert1({**key, 'n_touch_epochs': 0})
            return

        changes = np.diff(contact_times.astype(int))
        block_starts = np.concatenate([[0], np.where(changes != 0)[0] + 1])
        block_ends = np.concatenate([np.where(changes != 0)[0], [len(contact_times) - 1]])

        epochs = []
        epoch_counters = {False: 0, True: 0}

        for start, end in zip(block_starts, block_ends):
            is_touch = bool(contact_times[start])
            duration = float((end - start + 1) * sample_interval)
            epochs.append({
                **key,
                'is_touch': is_touch,
                'epoch_idx': epoch_counters[is_touch],
                'start_idx': int(start),
                'end_idx': int(end),
                'start_time': float(smooth_time[start]),
                'end_time': float(smooth_time[end]),
                'duration': duration,
            })
            epoch_counters[is_touch] += 1

        self.insert1({**key, 'n_touch_epochs': epoch_counters[True]})
        self.TouchEpoch.insert(epochs)


@schema
class TrialTiming(dj.Computed):
    definition = """
    -> TrialTouchTimes
    ---
    first_touch_time: float          # (s) from session start, onset of first touch epoch
    trial_length: float              # (s) from first touch to trial end
    time_to_reward = null: float     # (s) from first touch to threshold crossing, null if unrewarded
    """

    @property
    def key_source(self):
        return TrialTouchTimes & 'n_touch_epochs > 0'

    def make(self, key):
        first_touch_in_trial = float(
            (TrialTouchTimes.TouchEpoch & key & {'is_touch': True}).fetch(
                'start_time', order_by='epoch_idx', limit=1
            )[0]
        )

        trial_start, trial_end = (experiment.SessionTrial & key).fetch1(
            'trial_start_time', 'trial_end_time'
        )
        first_touch_time = float(trial_start) + first_touch_in_trial
        trial_length = float(trial_end) - first_touch_time

        events = (experiment.TrialEvent & key & {'trial_event_type': 'threshold crossing'}).fetch(
            'trial_event_time', order_by='trial_event_id'
        )
        time_to_reward = float(events[0]) - first_touch_in_trial if len(events) > 0 else None

        self.insert1({
            **key,
            'first_touch_time': first_touch_time,
            'trial_length': trial_length,
            'time_to_reward': time_to_reward,
        })


@schema
class BlockTiming(dj.Computed):
    definition = """
    -> experiment.Block
    -> TouchDetectionParams
    -> SaturationDetectionParams
    ---
    block_start_time: float  # (s) from session start, first touch of first trial in block
    """

    @property
    def key_source(self):
        # only blocks whose first trial has a touch (TrialTiming entry)
        first_trial = experiment.Block.aggr(experiment.BehaviorTrial, first_trial='min(trial)')
        # proj(): both param tables share secondary attribute names (force_threshold, etc.)
        return (experiment.Block.proj() * TouchDetectionParams.proj() * SaturationDetectionParams.proj()
                & (TrialTiming * experiment.BehaviorTrial * first_trial & 'trial = first_trial'))

    def make(self, key):
        first_trial = int((experiment.BehaviorTrial & key).fetch('trial').min())
        block_start_time = float(
            (TrialTiming & {**key, 'trial': first_trial}).fetch1('first_touch_time')
        )
        self.insert1({**key, 'block_start_time': block_start_time})


# ---------------------------------------------------------------------------
# Submovement detection helpers
# ---------------------------------------------------------------------------

def _menger_curvature_radius(x, y, half_window=5):
    """Radius of curvature at each sample using the three-point Menger formula."""
    n = len(x)
    radius = np.full(n, np.inf)
    for i in range(half_window, n - half_window):
        x1, y1 = x[i - half_window], y[i - half_window]
        x2, y2 = x[i],               y[i]
        x3, y3 = x[i + half_window], y[i + half_window]
        a = np.hypot(x2 - x1, y2 - y1)
        b = np.hypot(x3 - x2, y3 - y2)
        c = np.hypot(x3 - x1, y3 - y1)
        area = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / 2
        if area > 1e-12:
            radius[i] = (a * b * c) / (4 * area)
    return radius


@schema
class SubmovementDetectionParams(dj.Lookup):
    definition = """
    subm_param_id: smallint
    ---
    smooth_window_time: float        # (s) boxcar smoothing for force traces before derivative
    curvature_half_window: int       # samples, half-window for Menger radius (each side)
    min_submovement_duration: float  # (s) minimum distance between segment boundaries
    speed_prominence: float          # minimum prominence of a speed local minimum (g/sample)
    cooccurrence_window_time: float  # (s) max lag between matched speed and curvature minima
    """
    contents = [
        {'subm_param_id': 0,
         'smooth_window_time': 0.03,
         'curvature_half_window': 5,
         'min_submovement_duration': 0.05,
         'speed_prominence': 0.05,
         'cooccurrence_window_time': 0.05}
    ]


@schema
class TrialSubmovements(dj.Computed):
    definition = """
    -> TrialTouchTimes
    -> SubmovementDetectionParams
    ---
    n_submovements: smallint
    """

    class Submovement(dj.Part):
        definition = """
        -> master
        submovement_idx: smallint
        ---
        start_time: float   # (s) from trial start
        end_time: float     # (s) from trial start
        duration: float     # (s)
        peak_speed: float   # (g/sample) max force-change speed during submovement
        """

    def make(self, key):
        from scipy.signal import find_peaks

        params = (SubmovementDetectionParams & key).fetch1()

        force_trace_time = (experiment.TrialForceTrace & key).fetch1('force_trace_time')
        if len(force_trace_time) < 3:
            self.insert1({**key, 'n_submovements': 0})
            return

        sample_interval = float(np.median(np.diff(force_trace_time)))
        smooth_window = max(1, int(params['smooth_window_time'] / sample_interval))
        min_dist      = max(2, int(params['min_submovement_duration'] / sample_interval))
        cooc_win      = max(1, int(params['cooccurrence_window_time'] / sample_interval))
        half_w        = smooth_window // 2
        curv_hw       = int(params['curvature_half_window'])

        axis_indices, axis_values = (
            experiment.TrialForceTrace.TrialForceAxis & key & 'force_axis_idx < 2'
        ).fetch('force_axis_idx', 'force_trace_value', order_by='force_axis_idx')

        if len(axis_values) < 2:
            self.insert1({**key, 'n_submovements': 0})
            return

        f_raw = {int(idx): val for idx, val in zip(axis_indices, axis_values)}
        f_smooth = {
            ax: np.convolve(f_raw[ax], np.ones(smooth_window) / smooth_window, mode='valid')
            for ax in f_raw
        }
        n = min(len(v) for v in f_smooth.values())
        f0, f1 = f_smooth[0][:n], f_smooth[1][:n]

        t = force_trace_time[half_w: half_w + n]
        if len(t) < n:
            t = force_trace_time[0] + np.arange(n) * sample_interval

        # Speed in force space (one sample shorter than trace)
        mag = np.sqrt(np.diff(f0) ** 2 + np.diff(f1) ** 2)
        # Radius of curvature (same length as trace)
        curv_r = _menger_curvature_radius(f0, f1, half_window=curv_hw)

        # Restrict search to is_touch = True epochs only
        touch_starts, touch_ends = (
            TrialTouchTimes.TouchEpoch & key & {'is_touch': True}
        ).fetch('start_time', 'end_time', order_by='epoch_idx')

        all_subm = []
        subm_idx = 0

        for t_start, t_end in zip(touch_starts, touch_ends):
            i0 = int(np.searchsorted(t, float(t_start)))
            i1 = int(np.searchsorted(t, float(t_end)))
            if i1 - i0 < min_dist:
                continue

            # mag is length n-1; curv_r is length n
            j0, j1 = i0, min(i1, len(mag))
            mag_ep  = mag[j0:j1]
            curv_ep = curv_r[i0:i1]

            speed_mins, _ = find_peaks(
                -mag_ep, distance=min_dist, prominence=params['speed_prominence']
            )
            curv_mins, _ = find_peaks(-curv_ep, distance=min_dist)

            # Co-occurring pairs → segment boundaries (epoch-local indices into mag_ep)
            boundaries = set()
            for sm in speed_mins:
                for cm in curv_mins:
                    if abs(int(sm) - int(cm)) <= cooc_win:
                        boundaries.add((int(sm) + int(cm)) // 2)
                        break
            boundaries = sorted(boundaries)

            seg_starts = [0] + [b + 1 for b in boundaries]
            seg_ends   = boundaries + [len(mag_ep) - 1]

            for s, e in zip(seg_starts, seg_ends):
                if e <= s:
                    continue
                abs_s = j0 + s
                abs_e = j0 + e
                if abs_s >= len(t) or abs_e >= len(t):
                    continue
                duration = float(t[abs_e] - t[abs_s])
                peak_spd = float(np.max(mag[abs_s:abs_e])) if abs_e > abs_s else 0.0
                all_subm.append({
                    **key,
                    'submovement_idx': subm_idx,
                    'start_time':      float(t[abs_s]),
                    'end_time':        float(t[abs_e]),
                    'duration':        duration,
                    'peak_speed':      peak_spd,
                })
                subm_idx += 1

        self.insert1({**key, 'n_submovements': subm_idx})
        self.Submovement.insert(all_subm)


@schema
class BlockStatisticsTouch(dj.Computed):
    definition = """
    -> experiment.Block
    -> TouchDetectionParams
    ---
    touch_time_first_reward: float        # (s) total touch time in the first rewarded trial
    touch_time_last_rewards = null: float # (s) median total touch time over last 5 rewarded trials
    n_rewarded_trials: smallint
    """

    class ExpFit(dj.Part):
        definition = """
        -> master
        ---
        first_trial_value: float  # (s) fitted touch time at trial 0
        steady_state: float       # (s) asymptotic touch time
        time_constant: float      # (trials) exponential time constant tau
        r_squared: float
        """

    class InvFit(dj.Part):
        definition = """
        -> master
        ---
        first_trial_value: float  # (s) fitted touch time at trial 0
        steady_state: float       # (s) asymptotic touch time
        time_constant: float      # (trials) 1/x time constant
        r_squared: float
        """

    @property
    def key_source(self):
        return experiment.Block * TouchDetectionParams & TrialTouchTimes

    def make(self, key):
        rewarded_trials = (
            experiment.TrialEvent() * experiment.BehaviorTrial() * experiment.Block()
            & key & {'trial_event_type': 'threshold crossing'}
        ).fetch('trial', order_by='trial')

        if len(rewarded_trials) == 0:
            return

        touch_times = np.array([
            float((TrialTouchTimes.TouchEpoch() & key & {'trial': int(t), 'is_touch': True}
                   ).fetch('duration').astype(float).sum())
            for t in rewarded_trials
        ])

        first_trial = int((experiment.BehaviorTrial() & key).fetch('trial').min())
        trial_in_block = (rewarded_trials - first_trial).astype(float)

        touch_time_last = float(np.median(touch_times[-6:-1])) if len(touch_times) >= 6 else np.nan

        self.insert1({**key,
                      'touch_time_first_reward': float(touch_times[0]),
                      'touch_time_last_rewards': touch_time_last,
                      'n_rewarded_trials': len(rewarded_trials)})

        if len(rewarded_trials) < 4:
            return

        t = trial_in_block
        y = touch_times
        p0 = [y[0], y[-1], max(len(t) / 3, 1.0)]
        bounds = ([0, 0, 0.1], [np.inf, np.inf, np.inf])

        def exp_decay(t, first_val, steady_state, tau):
            return steady_state + (first_val - steady_state) * np.exp(-t / tau)

        def inv_decay(t, first_val, steady_state, tau):
            return steady_state + (first_val - steady_state) * tau / (t + tau)

        for fit_fn, part_table in [(exp_decay, self.ExpFit()), (inv_decay, self.InvFit())]:
            try:
                popt, _ = curve_fit(fit_fn, t, y, p0=p0, bounds=bounds, maxfev=5000)
                y_pred = fit_fn(t, *popt)
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
                part_table.insert1({**key,
                                    'first_trial_value': float(popt[0]),
                                    'steady_state': float(popt[1]),
                                    'time_constant': float(popt[2]),
                                    'r_squared': r_squared})
            except RuntimeError:
                pass


@schema
class BlockResponse(dj.Computed):
    definition = """
    # Outcome and response time of every trial of a block, and attempt times: a run of timeouts is
    # folded into the next crossing (only response-window time, go -> crossing / timeout, is summed;
    # inter-trial intervals and quiescence are not). Attempts never continue into the next block.
    # NOTE: assumes the ingest writes 'threshold crossing' only for real crossings and a 'timeout'
    # event when the response window ends without one (GitHub issue: "Ingest: log threshold crossing
    # only for real crossings"). Until then, timeouts are ingested as crossings at the response-window
    # length and show up here as slow crossed trials.
    -> experiment.Block
    ---
    n_trials: smallint
    n_crossed: smallint
    n_timeout: smallint
    n_no_outcome: smallint
    n_attempts: smallint          # completed attempts (crossed trials)
    """

    class Trial(dj.Part):
        definition = """
        -> master
        -> experiment.BehaviorTrial
        ---
        outcome: enum('crossed', 'timeout', 'no outcome')  # 'no outcome': no go, or neither event
        rewarded: bool
        go_time = null: float            # (s) from session start
        response_time = null: float      # (s) go -> threshold crossing or timeout
        attempt_time = null: float       # (s) summed response time of the attempt that ends on this trial
        attempt_first_trial = null: int  # first trial of that attempt
        attempt_start_time = null: float # (s) from session start, go of its first trial
        n_timeouts_before = null: smallint  # timeouts of the attempt before this trial
        attempt_censored = null: bool    # the attempt did not end with a crossing (block ended, or a trial
                                         # without outcome cut it): attempt_time is a lower bound
        """

    def make(self, key):
        from ndnf_pipeline.utils.block_events import trial_attempts

        trials = (experiment.BehaviorTrial * experiment.SessionTrial & key).fetch(
            'trial', 'trial_start_time', as_dict=True, order_by='trial')
        events = (experiment.TrialEvent * experiment.BehaviorTrial & key
                  & 'trial_event_type in ("go", "threshold crossing", "timeout", "reward")').fetch(
            'trial', 'trial_event_type', 'trial_event_time', as_dict=True)
        rows = [{**key, **r} for r in trial_attempts(trials, events)]
        outcomes = [r['outcome'] for r in rows]
        self.insert1({**key, 'n_trials': len(rows),
                      'n_crossed': outcomes.count('crossed'),
                      'n_timeout': outcomes.count('timeout'),
                      'n_no_outcome': outcomes.count('no outcome'),
                      'n_attempts': outcomes.count('crossed')})
        self.Trial.insert(rows)


@schema
class BlockEventParams(dj.Lookup):
    definition = """
    # Settings of the within-block event detection (ndnf_pipeline.utils.block_events)
    block_event_paramset: tinyint
    ---
    min_attempts: smallint     # completed attempts needed to test a block
    max_components: tinyint    # most exponentials + spikes per block
    alpha: float               # significance of each added component (vs Gaussian noise, whole search)
    min_effect_sd: float       # smallest change kept, in noise SDs
    n_null: smallint           # Gaussian noise series per significance test
    n_boot: smallint           # bootstrap resamples for redetection rate and intervals
    n_tau: tinyint             # time constants tried, log-spaced from 0.2 to 2 x block length (attempts)
    boot_chunk: tinyint        # attempts per resampled residual chunk
    description: varchar(255)
    """
    contents = [
        (0, 8, 6, 0.05, 1.0, 500, 100, 16, 3, 'log10 attempt time; defaults'),
    ]


@schema
class BlockEvents(dj.Computed):
    definition = """
    # Within-block performance events on log10 attempt time (BlockResponse; higher = slower = worse):
    # exponential changes (sudden or slow, anywhere in the block) and single-attempt spikes.
    # A deviant first or last attempt counts as a change at the block edge, not as a spike.
    # Censored attempts (block ended on timeouts, cut by a trial without outcome) are left out.
    -> BlockResponse
    -> BlockEventParams
    ---
    n_attempts: smallint          # attempts in the series
    testable: bool                # n_attempts >= min_attempts
    noise_sd = null: float        # (log10 s) from successive differences
    lag1_autocorr = null: float   # of the residuals after the fit (high: slow fluctuations remain)
    r_squared = null: float       # of the fitted model
    p_any = null: float           # p of the best first move: is there any event at all
    n_events: tinyint
    """

    class Event(dj.Part):
        definition = """
        -> master
        event_idx: tinyint              # by onset
        ---
        event_type: enum('exponential', 'spike')
        direction: enum('improve', 'worsen')
        shape: enum('step', 'gradual', 'drift', 'ambiguous', 'single')
                                        # step / gradual: BIC of the best step vs the exponential (> 2 apart);
                                        # drift: gradual and not 90% complete by the block end
        context: enum('start', 'interior', 'end')  # start: onset at attempt 0 or 1; end: last attempt
        onset_attempt: smallint         # index in the attempt series (0 = first)
        onset_trial: int                # trial that completes the onset attempt
        onset_frac: float               # onset_attempt / (n_attempts - 1)
        onset_time: float               # (s) from block start to the go of the onset attempt
        rewards_before: smallint        # rewarded trials in the block before the onset attempt
        tau = null: float               # (attempts) time constant; null for a spike
        t90 = null: float               # (attempts) tau * ln 10: attempts to 90% of the change
        level_before: float             # (log10 s) model at the onset without this event
        level_after: float              # level_before + change
        amplitude: float                # (log10 s) fitted coefficient (asymptotic change for an exponential)
        change: float                   # (log10 s) change reached within the block; < 0: faster
        fold_change: float              # 10 ** change
        effect_z: float                 # change / noise_sd
        p_value: float                  # of the step that added it, vs Gaussian noise (whole search)
        dbic_step = null: float         # BIC(best step instead) - BIC(model)
        redetect_rate: float            # fraction of bootstrap resamples that find it again
        onset_ci_lo = null: float       # 95% bootstrap interval (attempts)
        onset_ci_hi = null: float
        tau_ci_lo = null: float
        tau_ci_hi = null: float
        change_ci_lo = null: float
        change_ci_hi = null: float
        paired_with = null: tinyint     # event_idx of the opposite change that follows or precedes it
        """

    class Fit(dj.Part):
        definition = """
        # the attempt series and the fitted timecourse
        -> master
        -> BlockResponse.Trial
        ---
        attempt_idx: smallint
        value: float                    # log10 attempt time (s)
        fitted: float
        """

    def make(self, key):
        import zlib
        from ndnf_pipeline.utils.block_events import detect_events

        par = (BlockEventParams & key).fetch1()
        att = (BlockResponse.Trial & key & 'attempt_censored = 0' & 'attempt_time > 0').fetch(
            'trial', 'attempt_time', 'attempt_first_trial', 'attempt_start_time', as_dict=True, order_by='trial')
        n = len(att)
        master = {**key, 'n_attempts': n, 'testable': n >= par['min_attempts'], 'n_events': 0}
        if not master['testable']:
            self.insert1(master)
            return

        y = np.log10([a['attempt_time'] for a in att])
        seed = zlib.crc32('{subject_id}/{session}/{block}'.format(**key).encode())
        res = detect_events(y, max_components=par['max_components'], alpha=par['alpha'],
                            n_null=par['n_null'], n_boot=par['n_boot'], n_tau=par['n_tau'],
                            min_effect_sd=par['min_effect_sd'], boot_chunk=par['boot_chunk'], seed=seed)

        block_start = float((experiment.Block & key).fetch1('block_start_time'))
        rew_trials, rewarded = (BlockResponse.Trial & key).fetch('trial', 'rewarded')
        sigma = res['noise_sd']

        def nan_none(v):
            return None if v is None or not np.isfinite(v) else float(v)

        events = []
        for i, e in enumerate(res['events']):
            a = att[e['onset']]
            events.append({
                **key, 'event_idx': i,
                'event_type': e['kind'],
                'direction': 'improve' if e['change'] < 0 else 'worsen',
                'shape': e['shape'], 'context': e['context'],
                'onset_attempt': e['onset'], 'onset_trial': int(a['trial']),
                'onset_frac': e['onset'] / (n - 1),
                'onset_time': float(a['attempt_start_time']) - block_start,
                'rewards_before': int(rewarded[rew_trials < a['attempt_first_trial']].sum()),
                'tau': e['tau'], 't90': None if e['tau'] is None else e['tau'] * np.log(10),
                'level_before': e['level_before'], 'level_after': e['level_before'] + e['change'],
                'amplitude': e['amplitude'], 'change': e['change'], 'fold_change': 10 ** e['change'],
                'effect_z': e['change'] / sigma,
                'p_value': e['p_value'], 'dbic_step': nan_none(e['dbic_step']),
                'redetect_rate': e['redetect_rate'],
                'onset_ci_lo': nan_none(e['onset_ci'][0]), 'onset_ci_hi': nan_none(e['onset_ci'][1]),
                'tau_ci_lo': nan_none(e['tau_ci'][0]), 'tau_ci_hi': nan_none(e['tau_ci'][1]),
                'change_ci_lo': nan_none(e['change_ci'][0]), 'change_ci_hi': nan_none(e['change_ci'][1]),
                'paired_with': e['paired_with'],
            })
        master.update(noise_sd=res['noise_sd'], lag1_autocorr=nan_none(res['lag1_autocorr']),
                      r_squared=res['r_squared'], p_any=nan_none(res['p_any']), n_events=len(events))
        self.insert1(master)
        self.Event.insert(events)
        self.Fit.insert([{**key, 'trial': int(a['trial']), 'attempt_idx': i, 'value': float(v), 'fitted': float(f)}
                         for i, (a, v, f) in enumerate(zip(att, y, res['fitted']))])


@schema
class WaterModelFit(dj.Manual):
    definition = """
    # A fitted water-restriction weight model (ndnf_pipeline.utils.water_restriction_model).
    # The GUIs and WaterPlanner use the latest fit of each model instead of refitting.
    water_model             : varchar(32)    # key in water_restriction_model.MODELS, e.g. 'interval'
    fit_datetime            : datetime       # when it was fitted
    ---
    model_label             : varchar(128)
    model_description       : varchar(2000)
    formula = ''            : varchar(1000)  # statsmodels formula of the mixed model, if any
    settings                : longblob       # constants used: interval range, outlier rules, model terms (dict)
    data_until              : datetime       # latest weighing used (end of the latest training interval)
    n_intervals             : int            # number of training intervals
    n_mice                  : smallint
    training_intervals      : longblob       # the intervals fitted on: subject_id, water_restriction_epoch_id and
                                             # log_datetime of the watering that starts each (dict of lists)
    parameters              : longblob       # everything needed to predict, plain numbers and strings (dict)
    accuracy = null         : longblob       # forward-in-time validation at fitting time (dict), if computed
    -> [nullable] analysis_log.ExecutionLog  # code version (git hash, diff, packages), user and host
    """
