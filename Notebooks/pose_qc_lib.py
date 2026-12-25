"""Helpers for Notebooks/pose_tracking_qc.ipynb: what the pose model (videography_tracking) has
predicted so far, and whether the tracked lickport agrees with the lickport position Harp logged
(experiment.TrialRewardPortPosition).

Nothing here needs the raw videos: everything comes from the database. Video frames are only
read by `read_frame`, which returns None when the raw data drive or OpenCV is missing.

Lickport comparison, per session x camera
-----------------------------------------
* Harp: TrialRewardPortPosition, (time, mm) samples of the motor position in motor coordinates,
  logged when it changes; held (zero-order) onto the video frame times. Before the first sample of
  a trial the lickport is still where the previous trial left it (option `fill_previous`).
* Video: x, y of a keypoint (lickport, lickportfeedback-top/-bottom), frames with likelihood > LIK.
* Fit: x = ax + bx * harp(t - lag), y = ay + by * harp(t - lag) by least squares on the confident
  frames, with the lag scanned and frames off by > REFIT_MM excluded in a second pass. gain =
  |(bx, by)| px/mm, direction = (bx, by) / gain. The video is then expressed in Harp mm:
  video_mm = ((x, y) - (ax, ay)) . direction / gain, so the error video_mm - harp is in mm.
  The fit is per session, so a single bad trial cannot hide in it, and changes of the camera
  (offset) or of its view (gain, direction) between sessions show up in the fit parameters.
"""
import os
import warnings

import datajoint as dj
import numpy as np
import pandas as pd

MODEL = 'mightymouse_ndnf'
LIK = 0.9                     # confident frame
LICKPORT_KPS = ('lickport', 'lickportfeedback-top', 'lickportfeedback-bottom')
LAGS = np.round(np.arange(-0.3, 0.51, 0.02), 3)   # (s) video lags Harp by `lag`
REFIT_MM = 1.0                # second fit pass excludes frames off by more than this
OK_MM = 0.75                  # trial agrees if its median |error| is below this ...
BAD_FRAME_MM = 1.5            # ... and few frames are off by more than this
MIN_CONF = 0.5                # trial needs this fraction of confident frames to be judged
MIN_MOVE_MM = 1.0             # Harp range below this: lickport did not move in the trial
MAX_RANGE_RATIO = 1.5         # video range above this x the Harp range: keypoint not on the lickport
CACHE_VERSION = 2            # bump when the cached per-session results change format or meaning
TRIAL_LAGS = np.round(np.arange(-0.5, 0.51, 0.1), 3)  # (s) per-trial lag search, around the session lag

vt = videography = experiment = None


def connect(config_path=None):
    """Load the DataJoint config (default: dj_config_path of the repo's local_config.json)."""
    global vt, videography, experiment
    if config_path is None:
        import json
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, '..', 'local_config.json')) as f:
            config_path = json.load(f)['dj_config_path']
    dj.config.load(config_path)
    dj.conn()
    from ndnf_pipeline import videography_tracking as _vt, videography as _v, experiment as _e
    vt, videography, experiment = _vt, _v, _e
    return vt, videography, experiment


def model_key(version=None):
    return {'pose_model_name': MODEL, 'pose_model_version': version or vt.latest_version(MODEL)}


# ---------------------------------------------------------------- inventory

def inventory(model=None):
    """One row per tracked video file: session info, frames, trials."""
    model = model or model_key()
    q = (vt.PoseEstimation & model) * experiment.Session.proj('session_date') * videography.VideoFile.proj('n_frames', 'fps')
    df = q.fetch(format='frame').reset_index()
    df['session_date'] = pd.to_datetime(df['session_date'])
    return df


def coverage(model=None):
    """Per rig x camera x subject: video files with TrialVideo trials, and how many are tracked."""
    model = model or model_key()
    files = (videography.VideoFile & (videography.VideoRecording & videography.TrialVideo)).proj()
    allf = files.fetch(format='frame').reset_index()
    tracked = (files & (vt.PoseEstimation & model)).fetch(format='frame').reset_index()
    allf['tracked'] = allf.set_index(['subject_id', 'session', 'rig', 'device', 'video_file_idx']).index.isin(
        tracked.set_index(['subject_id', 'session', 'rig', 'device', 'video_file_idx']).index)
    return allf


def keypoint_quality(model=None):
    """PoseEstimation.KeypointQuality per file, with session date and whether the keypoint was ingested."""
    model = model or model_key()
    q = (vt.PoseEstimation.KeypointQuality & model) * experiment.Session.proj('session_date')
    df = q.fetch(format='frame').reset_index()
    ing = (vt.PoseKeypoint & model).fetch(format='frame').reset_index()
    idx = ['subject_id', 'session', 'rig', 'device', 'video_file_idx', 'keypoint_name']
    df['ingested'] = df.set_index(idx).index.isin(ing.set_index(idx).index)
    df['session_date'] = pd.to_datetime(df['session_date'])
    return df


def keypoint_positions(cache_path, every_nth_trial=10, model=None):
    """Median x, y and fraction of confident frames per session x camera x keypoint, from every
    n-th trial (reading every trial of every keypoint would be GBs). Cached as a pickle."""
    if cache_path and os.path.exists(cache_path):
        return pd.read_pickle(cache_path)
    model = model or model_key()
    rows = []
    for sess in (experiment.Session & (vt.PoseKeypoint & model)).fetch('KEY'):
        q = vt.PoseKeypoint.Trial & model & sess & f'trial % {int(every_nth_trial)} = 0'
        for r in q.fetch('rig', 'device', 'keypoint_name', 'trial', 'x', 'y', 'likelihood', as_dict=True):
            ok = r['likelihood'] > LIK
            rows.append({**sess, 'rig': r['rig'], 'device': r['device'], 'keypoint_name': r['keypoint_name'],
                         'trial': r['trial'], 'n': int(ok.sum()), 'frac_conf': float(ok.mean()) if len(ok) else np.nan,
                         'x': float(np.median(r['x'][ok])) if ok.any() else np.nan,
                         'y': float(np.median(r['y'][ok])) if ok.any() else np.nan})
    df = pd.DataFrame(rows)
    agg = df.groupby(['subject_id', 'session', 'rig', 'device', 'keypoint_name']).agg(
        x=('x', 'median'), y=('y', 'median'), frac_conf=('frac_conf', 'mean'), n_trials=('trial', 'size')).reset_index()
    dates = experiment.Session.proj('session_date').fetch(format='frame').reset_index()
    agg = agg.merge(dates, on=['subject_id', 'session'])
    agg['session_date'] = pd.to_datetime(agg['session_date'])
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        agg.to_pickle(cache_path)
    return agg


# ---------------------------------------------------------------- lickport: loading

def _hold(sample_t, sample_v, t, before=np.nan):
    """Zero-order hold of (sample_t, sample_v) at times t; `before` ahead of the first sample."""
    out = np.full(len(t), before, dtype=float)
    if len(sample_t):
        i = np.searchsorted(sample_t, t, side='right') - 1
        ok = i >= 0
        out[ok] = np.asarray(sample_v, float)[i[ok]]
    return out


def load_harp(session_key):
    """{trial: (times, mm)} of TrialRewardPortPosition, plus per-trial events (go, threshold crossing,
    reward, licks) and outcome."""
    harp = {}
    for r in (experiment.TrialRewardPortPosition & session_key).fetch(
            'trial', 'reward_port_position_time', 'reward_port_position_values', as_dict=True):
        t = np.asarray(r['reward_port_position_time'], float)
        v = np.asarray(r['reward_port_position_values'], float)
        order = np.argsort(t, kind='stable')
        harp[int(r['trial'])] = (t[order], v[order])
    ev = (experiment.TrialEvent & session_key).fetch(format='frame').reset_index()
    ev['trial_event_time'] = ev['trial_event_time'].astype(float)
    events = {}
    for tr, g in ev.groupby('trial'):
        events[int(tr)] = {k: gg['trial_event_time'].to_numpy() for k, gg in g.groupby('trial_event_type')}
    beh = (experiment.BehaviorTrial * experiment.Block.proj('feedback_type') & session_key).fetch(
        'trial', 'outcome', 'feedback_type', as_dict=True)
    return harp, events, {int(b['trial']): b for b in beh}


def load_lickport(session_key, device, keypoints=LICKPORT_KPS, model=None):
    """Frame-level table of one session x camera: trial, t (s from trial start), and per keypoint
    x, y, lik columns ('lickport_x', ...). Keypoints that were not ingested are left out."""
    model = model or model_key()
    key = {**session_key, 'device': device}
    rows = (vt.PoseKeypoint.Trial & model & key & [{'keypoint_name': k} for k in keypoints]).fetch(
        'trial', 'keypoint_name', 'x', 'y', 'likelihood', as_dict=True)
    if not rows:
        return None
    times = dict(zip(*(videography.TrialVideo & key).fetch('trial', 'trial_frame_times')))
    per_trial = {}
    for r in rows:
        d = per_trial.setdefault(int(r['trial']), {})
        d[r['keypoint_name'] + '_x'] = r['x']
        d[r['keypoint_name'] + '_y'] = r['y']
        d[r['keypoint_name'] + '_lik'] = r['likelihood']
    frames = []
    for tr in sorted(per_trial):
        t = np.asarray(times[tr], float)
        frames.append(pd.DataFrame({'trial': tr, 't': t, **per_trial[tr]}))
    return pd.concat(frames, ignore_index=True)


class HarpFrames:
    """harp_at_frames of one session x camera, memoised per lag (shared by keypoints)."""

    def __init__(self, df, harp, fill_previous=True):
        self.df, self.harp, self.fill_previous, self._cache = df, harp, fill_previous, {}

    def __call__(self, lag):
        lag = round(float(lag), 3)
        if lag not in self._cache:
            self._cache[lag] = harp_at_frames(self.df, self.harp, lag, self.fill_previous)
        return self._cache[lag]


def harp_at_frames(df, harp, lag=0.0, fill_previous=True):
    """Harp position held onto the frames of df, shifted so that the video lags Harp by `lag` s.
    With fill_previous, frames before the first sample of a trial get the last value of the
    previous trial (the lickport stays put between trials)."""
    out = np.full(len(df), np.nan)
    trials = sorted(harp)
    prev_last = {tr: (harp[p][1][-1] if p in harp and len(harp[p][1]) else np.nan)
                 for p, tr in zip([None] + trials[:-1], trials)}
    for tr, idx in df.groupby('trial').indices.items():
        if tr not in harp:
            continue
        ht, hv = harp[tr]
        before = prev_last.get(tr, np.nan) if fill_previous and tr - 1 in harp else np.nan
        out[idx] = _hold(ht, hv, df['t'].to_numpy()[idx] - lag, before=before)
    return out


# ---------------------------------------------------------------- lickport: fit

def _lsq(h, x, y):
    A = np.c_[np.ones(len(h)), h]
    cx = np.linalg.lstsq(A, x, rcond=None)[0]
    cy = np.linalg.lstsq(A, y, rcond=None)[0]
    return cx, cy


def _project(x, y, cx, cy):
    """Video (x, y) in Harp mm along the fitted direction."""
    b = np.array([cx[1], cy[1]])
    gain = np.hypot(*b)
    return ((x - cx[0]) * b[0] + (y - cy[0]) * b[1]) / gain ** 2


def fit_keypoint(df, H, kp, lags=LAGS):
    """Session fit of keypoint `kp` to Harp (H: HarpFrames of the session x camera): dict with
    lag, gain (px/mm), direction, offsets, r, median |error| (mm), n frames used; None if there
    is too little to fit. The lag is searched on a 0.1 s grid, then at 0.02 s around the best."""
    if kp + '_x' not in df:
        return None
    conf = (df[kp + '_lik'] > LIK).to_numpy()
    x, y = df[kp + '_x'].to_numpy(float), df[kp + '_y'].to_numpy(float)

    def score(lag):
        h = H(lag)
        use = conf & np.isfinite(h)
        if use.sum() < 200 or np.ptp(h[use]) < MIN_MOVE_MM:
            return np.inf
        cx, cy = _lsq(h[use], x[use], y[use])
        return float(np.median(np.abs(_project(x[use], y[use], cx, cy) - h[use])))

    coarse = {lag: score(lag) for lag in lags[::5]}
    lag0 = min(coarse, key=coarse.get)
    if not np.isfinite(coarse[lag0]):
        return None
    fine = {lag: score(lag) for lag in lags[np.abs(lags - lag0) <= 0.1]}
    best = (min(fine.values()), min(fine, key=fine.get))
    lag = best[1]
    h = H(lag)
    use = conf & np.isfinite(h)
    cx, cy = _lsq(h[use], x[use], y[use])
    # trimmed refits with a shrinking tolerance: trials where the camera (or Harp) was shifted
    # must not pull the fit of the rest
    keep = use
    for tol in REFIT_MM * np.array([4, 2, 1]):
        k = use & (np.abs(_project(x, y, cx, cy) - h) < tol)
        if k.sum() < 100:
            break
        keep = k
        cx, cy = _lsq(h[keep], x[keep], y[keep])
    vmm = _project(x[use], y[use], cx, cy)
    gain = float(np.hypot(cx[1], cy[1]))
    return {'keypoint_name': kp, 'lag': float(lag), 'gain': gain,
            'dir_x': float(cx[1] / gain), 'dir_y': float(cy[1] / gain),
            'offset_x': float(cx[0]), 'offset_y': float(cy[0]),
            'r': float(np.corrcoef(vmm, h[use])[0, 1]),
            'median_abs_err': float(np.median(np.abs(vmm - h[use]))),
            'frac_kept': float(keep.sum() / max(use.sum(), 1)), 'n_frames': int(use.sum())}


def video_mm(df, fit):
    """Keypoint of `fit` in Harp mm, NaN on frames that are not confident."""
    kp = fit['keypoint_name']
    cx = (fit['offset_x'], fit['dir_x'] * fit['gain'])
    cy = (fit['offset_y'], fit['dir_y'] * fit['gain'])
    v = _project(df[kp + '_x'].to_numpy(float), df[kp + '_y'].to_numpy(float), cx, cy)
    v[~(df[kp + '_lik'] > LIK).to_numpy()] = np.nan
    return v


# ---------------------------------------------------------------- lickport: per trial

def _rolling_median(v, n=5):
    s = pd.Series(v)
    return s.rolling(n, center=True, min_periods=1).median().to_numpy()


def trial_metrics(df, H, events, behavior, fits, trial_lags=TRIAL_LAGS):
    """One row per trial and keypoint (with a session fit): agreement with Harp in mm, and the
    signals used to tell tracking problems from Harp problems.

    The trial is judged on its *active* part, the frames from the first Harp sample of the trial
    on (about 0.5 s before go: the retraction to the start position). Before that the lickport
    should still be where the previous trial left it; that part is scored separately (pre_*),
    since in long trials it would otherwise outweigh the movement itself.

    median_err      median of video - Harp (mm): a constant offset of the trial
    median_abs_err  median |video - Harp| (mm)
    shape_err       median |error - median_err|: what is left after removing the offset
    frac_bad        fraction of frames off by > BAD_FRAME_MM
    frac_jump       fraction of confident frames > BAD_FRAME_MM from the rolling median of their
                    neighbours (isolated jumps of the keypoint)
    video_range,    1st-99th percentile range of the video and of Harp over the same frames (mm)
    harp_range_frames
    trial_lag       lag (s) that fits this trial best (session lag + trial_lags), with
                    err_best_lag its median |error|: timing problems (dropped frames, clocks)
    pre_err         median video - previous trial's last Harp value before the first sample (mm)
    """
    rows = []
    harp = H.harp
    groups = df.groupby('trial').indices
    t_all = df['t'].to_numpy()
    nan = np.nan

    def rng(x):
        x = x[np.isfinite(x)]
        return float(np.subtract(*np.percentile(x, [99, 1]))) if len(x) > 10 else nan

    for kp, fit in fits.items():
        if fit is None:
            continue
        h = H(fit['lag'])
        v = video_mm(df, fit)
        lik = df[kp + '_lik'].to_numpy(float)
        jump_all = np.full(len(v), nan)
        for idx in groups.values():
            jump_all[idx] = np.abs(v[idx] - _rolling_median(v[idx]))
        shifted = {d: H(fit['lag'] + d) for d in trial_lags}
        for tr, idx in groups.items():
            ht, hv = harp.get(tr, (np.array([]), np.array([])))
            ev = events.get(tr, {})
            tc, go = ev.get('threshold crossing', []), ev.get('go', [])
            row = {'trial': int(tr), 'keypoint_name': kp,
                   'outcome': behavior.get(tr, {}).get('outcome'),
                   'feedback_type': behavior.get(tr, {}).get('feedback_type'),
                   'n_frames': len(idx), 'duration': float(t_all[idx][-1]) if len(idx) else nan,
                   'harp_n': len(ht), 'harp_first_t': float(ht[0]) if len(ht) else nan,
                   'harp_range': float(np.ptp(hv)) if len(hv) else nan,
                   'harp_max_gap': float(np.diff(ht).max()) if len(ht) > 1 else nan,
                   'go_t': float(go[0]) if len(go) else nan, 'tc_t': float(tc[0]) if len(tc) else nan,
                   'n_licks': len(ev.get('lick', [])), 'session_lag': fit['lag']}
            active = (t_all[idx] - fit['lag'] >= ht[0]) if len(ht) else np.zeros(len(idx), bool)
            pre = ~active
            hh, vv = h[idx], v[idx]
            # pre: the lickport should sit where the previous trial left it
            pb = pre & np.isfinite(hh) & np.isfinite(vv)
            row.update(pre_n=int(pre.sum()), pre_frac_conf=float(np.mean(lik[idx][pre] > LIK)) if pre.any() else nan,
                       pre_err=float(np.median(vv[pb] - hh[pb])) if pb.sum() > 10 else nan)
            # active part
            ia = idx[active]
            hh, vv, jump = h[ia], v[ia], jump_all[ia]
            both = np.isfinite(hh) & np.isfinite(vv)
            err = vv[both] - hh[both]
            best_lag, best_err = nan, nan
            if both.sum() > 10 and np.ptp(hh[both]) >= MIN_MOVE_MM:
                errs = []
                for d in trial_lags:
                    hs = shifted[d][ia]
                    ok = np.isfinite(hs) & np.isfinite(vv)
                    errs.append(np.median(np.abs(vv[ok] - hs[ok])) if ok.sum() > 10 else np.inf)
                i = int(np.argmin(errs))
                best_lag, best_err = fit['lag'] + trial_lags[i], float(errs[i])
            row.update({
                'n_active': int(active.sum()),
                'frac_conf': float(np.mean(lik[ia] > LIK)) if len(ia) else nan,
                'video_range': rng(vv[both]), 'harp_range_frames': rng(hh[both]),
                'n_both': int(both.sum()),
                'median_abs_err': float(np.median(np.abs(err))) if len(err) else nan,
                'median_err': float(np.median(err)) if len(err) else nan,
                'shape_err': float(np.median(np.abs(err - np.median(err)))) if len(err) else nan,
                'frac_bad': float(np.mean(np.abs(err) > BAD_FRAME_MM)) if len(err) else nan,
                'frac_jump': float(np.nanmean(jump[np.isfinite(vv)] > BAD_FRAME_MM)) if np.isfinite(vv).any() else nan,
                'trial_lag': best_lag, 'err_best_lag': best_err,
                'r': float(np.corrcoef(vv[both], hh[both])[0, 1])
                if both.sum() > 10 and np.std(hh[both]) > 0 and np.std(vv[both]) > 0 else nan,
            })
            rows.append(row)
    return pd.DataFrame(rows)


def session_lickport(session_key, device, fill_previous=True, model=None):
    """Fits and trial metrics of one session x camera; (fits DataFrame, trials DataFrame) or (None, None)."""
    df = load_lickport(session_key, device, model=model)
    if df is None:
        return None, None
    harp, events, behavior = load_harp(session_key)
    H = HarpFrames(df, harp, fill_previous)
    kps = [k for k in LICKPORT_KPS if k + '_x' in df]
    fits = {k: fit_keypoint(df, H, k) for k in kps}
    fit_df = pd.DataFrame([f for f in fits.values() if f is not None])
    if not len(fit_df):
        fit_df = pd.DataFrame({'keypoint_name': kps})
    trials = trial_metrics(df, H, events, behavior, fits)
    # trials with no frames of any fitted keypoint still have Harp: keep them visible
    for d in (fit_df, trials):
        for k, v in {**session_key, 'device': device}.items():
            d[k] = v
    return fit_df, trials


def all_lickport(cache_dir, refresh=False, fill_previous=True, model=None, progress=True):
    """session_lickport for every tracked session x camera with a lickport keypoint, cached per
    session x camera in cache_dir. Returns (fits, trials)."""
    model = model or model_key()
    os.makedirs(cache_dir, exist_ok=True)
    keys = (dj.U('subject_id', 'session', 'device') & (vt.PoseKeypoint & model & {'keypoint_name': 'lickport'})).fetch(
        as_dict=True, order_by=('subject_id', 'session', 'device'))
    fits, trials = [], []
    for i, k in enumerate(keys):
        stem = os.path.join(cache_dir, f"{k['subject_id']}_{k['session']}_{k['device']}_{model['pose_model_version']}_v{CACHE_VERSION}")
        if not refresh and os.path.exists(stem + '_trials.pkl'):
            f, t = pd.read_pickle(stem + '_fits.pkl'), pd.read_pickle(stem + '_trials.pkl')
        else:
            if progress:
                print(f"computing {i + 1}/{len(keys)}: {k['subject_id']} {k['session']} {k['device']}", flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                f, t = session_lickport({'subject_id': k['subject_id'], 'session': k['session']}, k['device'],
                                        fill_previous=fill_previous, model=model)
            if f is None:
                continue
            f.to_pickle(stem + '_fits.pkl')
            t.to_pickle(stem + '_trials.pkl')
        fits.append(f)
        trials.append(t)
    fits = pd.concat(fits, ignore_index=True)
    trials = pd.concat(trials, ignore_index=True)
    sess = experiment.Session.proj('rig', 'session_date').fetch(format='frame').reset_index()
    sess['session_date'] = pd.to_datetime(sess['session_date'])
    return fits.merge(sess, on=['subject_id', 'session']), trials.merge(sess, on=['subject_id', 'session'])


def aligned_lickport(session_key, device, fit, window=(-1.0, 1.5), step=0.01, model=None, df=None, harp=None, events=None):
    """Harp (not lag-shifted) and video lickport around two moments of each trial, normalised to
    the trial's travel: 0 = where the lickport starts its approach (first Harp sample: the
    retraction target), 1 = its final position (last Harp value).

    'retract'  aligned to the first Harp sample: the lickport goes back from the previous trial's
               final position (1) to the start position (0)
    'arrive'   aligned to when Harp first reports the final position: the last part of the approach
    Returns a long DataFrame: trial, align, t (s from the alignment moment), harp, video, tc
    (threshold crossing, s from the alignment moment)."""
    if df is None:
        df = load_lickport(session_key, device, model=model)
        harp, events, _ = load_harp(session_key)
    grid = np.arange(window[0], window[1] + step / 2, step)
    v_all = video_mm(df, fit)
    t_all = df['t'].to_numpy()
    out = []
    trials = sorted(harp)
    for tr, idx in df.groupby('trial').indices.items():
        if tr not in harp or len(harp[tr][0]) < 2:
            continue
        ht, hv = harp[tr]
        start, end = hv[0], hv[-1]
        if abs(end - start) < MIN_MOVE_MM:
            continue
        prev = harp.get(tr - 1, (None, np.array([])))[1]
        tc = events.get(tr, {}).get('threshold crossing', [])
        arrive = ht[np.argmax(np.abs(hv - end) < 1e-6)]
        for name, t0 in (('retract', ht[0]), ('arrive', arrive)):
            tt = t0 + grid
            h = _hold(ht, hv, tt, before=prev[-1] if len(prev) else np.nan)
            ok = np.isfinite(v_all[idx])
            if ok.sum() < 10:
                continue
            v = np.interp(tt, t_all[idx][ok], v_all[idx][ok], left=np.nan, right=np.nan)
            out.append(pd.DataFrame({'trial': tr, 'align': name, 't': grid,
                                     'harp': (h - start) / (end - start), 'video': (v - start) / (end - start),
                                     'tc': (tc[0] - t0) if len(tc) else np.nan}))
    return pd.concat(out, ignore_index=True) if out else None


# ---------------------------------------------------------------- lickport: verdict

def _agrees(r):
    return bool((r['frac_conf'] >= MIN_CONF) and (r['median_abs_err'] < OK_MM) and (r['frac_bad'] < 0.2))


def _offset(r):
    """Follows Harp in shape but shifted by a constant."""
    return bool((r['frac_conf'] >= MIN_CONF) and (abs(r['median_err']) >= OK_MM) and (r['shape_err'] < OK_MM))


def classify(trials, main='lickport'):
    """One verdict per trial and camera, from the main keypoint over the active part of the trial
    (see trial_metrics); pre_ok tells separately whether the lickport sat where the previous trial
    left it before the first Harp sample. Two kinds of witness break ties:
    the lickportfeedback keypoints of the same camera (independent keypoints, same picture), and
    the main keypoint of the other camera of the rig in the same trial (independent picture).

    harp_missing      no Harp samples in the trial
    no_tracking       too few confident frames of the main keypoint
    harp_static_ok    Harp says the lickport did not move, the video agrees
    harp_missed_move  Harp says it did not move, the video sees it move
    ok                video agrees with Harp
    timing            agrees only at another lag: frame times or Harp times off in this trial
    camera_moved      constant offset in this camera only (other camera agrees with Harp)
    harp_offset       the same constant offset in both cameras: the Harp coordinate is shifted
    offset            constant offset, no other camera to tell which
    video_static      Harp moves, the video does not, nor does any witness: the lickport did not
                      move (motor), or this view cannot see the movement
    tracking_stuck    Harp moves, the main keypoint does not, a witness follows Harp
    tracking_jumps    the main keypoint jumps: its range is > MAX_RANGE_RATIO x the Harp range
                      (more than the lickport can travel), or the error is made of isolated jumps
    tracking          main keypoint disagrees, a witness agrees with Harp
    harp              all video witnesses agree with each other, not with Harp
    unresolved        disagreement without a witness to break the tie
    """
    keys = ['subject_id', 'session', 'trial']
    t = trials.copy()
    t['agrees'] = t.apply(_agrees, axis=1)
    t['is_offset'] = t.apply(_offset, axis=1)
    m = t[t['keypoint_name'] == main].copy()
    # same camera, other keypoints
    w = t[t['keypoint_name'] != main].copy()
    w['usable'] = w['frac_conf'] >= MIN_CONF
    w['moves'] = w['usable'] & (w['video_range'] > 0.5 * w['harp_range_frames'])
    same = w.groupby(keys + ['device']).agg(kp_usable=('usable', 'any'), kp_agrees=('agrees', 'any'),
                                            kp_moves=('moves', 'any'), kp_err=('median_err', 'median'))
    m = m.join(same, on=keys + ['device'])
    # other camera, main keypoint
    other = m[keys + ['device', 'frac_conf', 'agrees', 'is_offset', 'median_err', 'video_range', 'harp_range_frames']].copy()
    other['cam_usable'] = other['frac_conf'] >= MIN_CONF
    other = other.rename(columns={'device': 'other_device', 'agrees': 'cam_agrees', 'is_offset': 'cam_offset',
                                  'median_err': 'cam_err', 'video_range': 'cam_range'}).drop(
        columns=['frac_conf', 'harp_range_frames'])
    m = m.merge(other, on=keys, how='left')
    # a camera matches itself too: blank that match, then keep the real other camera if there is one
    self_match = m['other_device'] == m['device']
    cam_cols = ['other_device', 'cam_agrees', 'cam_offset', 'cam_err', 'cam_range', 'cam_usable']
    m[cam_cols] = m[cam_cols].astype(object)
    m.loc[self_match, cam_cols] = np.nan
    m = m.sort_values('other_device', na_position='last').drop_duplicates(keys + ['device'])
    for c in ('kp_usable', 'kp_agrees', 'kp_moves', 'cam_usable', 'cam_agrees', 'cam_offset'):
        m[c] = m[c].astype('boolean').fillna(False).astype(bool)

    def verdict(r):
        if r['harp_n'] == 0:
            return 'harp_missing'
        if not r['frac_conf'] >= MIN_CONF:
            return 'no_tracking'
        hr = r['harp_range_frames']
        if not hr >= MIN_MOVE_MM:
            return 'harp_missed_move' if r['video_range'] > 2 * MIN_MOVE_MM + max(hr, 0) else 'harp_static_ok'
        if r['agrees']:
            return 'ok'
        if r['video_range'] > MAX_RANGE_RATIO * hr:
            return 'tracking_jumps'   # wider than the lickport can travel: the keypoint is elsewhere
        if np.isfinite(r['err_best_lag']) and r['err_best_lag'] < OK_MM and abs(r['trial_lag'] - r['session_lag']) >= 0.1:
            return 'timing'
        if r['video_range'] < 0.3 * hr:
            if (r['kp_usable'] and r['kp_agrees']) or (r['cam_usable'] and r['cam_agrees']):
                return 'tracking_stuck'
            return 'video_static'
        if r['is_offset']:
            if r['cam_usable'] and r['cam_agrees']:
                return 'camera_moved'
            if r['cam_usable'] and r['cam_offset'] and abs(r['cam_err'] - r['median_err']) < OK_MM:
                return 'harp_offset'
            return 'offset'
        if r['frac_jump'] > 0.5 * r['frac_bad'] and r['median_abs_err'] < 2 * OK_MM:
            return 'tracking_jumps'
        if (r['kp_usable'] and r['kp_agrees']) or (r['cam_usable'] and r['cam_agrees']):
            return 'tracking'
        if r['kp_usable'] and np.isfinite(r['kp_err']) and abs(r['kp_err'] - r['median_err']) < OK_MM:
            return 'harp'
        if r['cam_usable'] and np.isfinite(r['cam_err']) and abs(r['cam_err'] - r['median_err']) < OK_MM:
            return 'harp'
        return 'unresolved'

    m['verdict'] = m.apply(verdict, axis=1)
    m['source'] = m['verdict'].map(VERDICT_SOURCE)
    # before the first Harp sample the lickport should be where the previous trial left it
    m['pre_ok'] = (m['pre_err'].abs() < OK_MM).where(m['pre_err'].notna())
    m['trial'] = m['trial'].astype(int)
    return m.reset_index(drop=True)


VERDICT_SOURCE = {'ok': 'agree', 'harp_static_ok': 'agree',
                  'harp_missing': 'Harp', 'harp_missed_move': 'Harp', 'harp': 'Harp', 'harp_offset': 'Harp',
                  'timing': 'timing',
                  'camera_moved': 'camera moved', 'offset': 'offset (?)',
                  'video_static': 'motor / view', 'no_tracking': 'tracking', 'tracking_stuck': 'tracking',
                  'tracking_jumps': 'tracking', 'tracking': 'tracking', 'unresolved': 'unresolved'}


# ---------------------------------------------------------------- speed vs position feedback
#
# Harp logs the lickport *command* (SpoutPosition), not an encoder reading: the first sample of a
# trial is already the retraction target. With speed feedback the command moves slowly, so the
# motor keeps up. With position feedback the command follows the load cells almost every ms and
# can jump across the whole travel. The motor model below lets a position follow the Harp
# command with at most `vmax` mm/s (vmax = inf: the raw Harp trace). If Harp were the real
# position, no finite vmax would fit the video better than the raw trace.

CMD_DT = 0.01                     # (s) grid of the command and the motor model
MOTOR_VMAX = (5, 7.5, 10, 15, 20, 25, 30, 40, 60, np.inf)   # (mm/s) speed limits tried; inf = raw Harp
MOTOR_LAGS = np.round(np.arange(-0.06, 0.21, 0.02), 2)   # (s) video lag after the model
ERR_CAP_MM = 3.0                  # |error| is capped here, so tracking jumps do not dominate means
MOVING_S = 0.3                    # a frame is 'moving' if the command changes within +-MOVING_S
FAR_MM = 3.0                      # static command but video this far away: 'static_far' frame
SPEC_N = 128                      # samples (x CMD_DT) per spectral segment


def harp_command(ht, hv, t0, t1, before, dt=CMD_DT):
    """Harp command held on a regular grid from t0 to t1 (s from trial start)."""
    g = np.arange(t0, t1, dt)
    h = _hold(ht, hv, g, before=before)
    h[~np.isfinite(h)] = hv[0]
    return g, h


def rate_limit(cmd, vmax, dt=CMD_DT):
    """Position that follows `cmd` with at most `vmax` mm/s (starts at cmd[0])."""
    if not np.isfinite(vmax):
        return cmd
    out = np.empty_like(cmd)
    p, step = cmd[0], vmax * dt
    for i, c in enumerate(cmd):
        d = c - p
        p = c if abs(d) <= step else p + (step if d > 0 else -step)
        out[i] = p
    return out


def _window_range(x, n):
    """max - min of x in a centred window of 2n+1 samples."""
    s = pd.Series(x)
    w = 2 * n + 1
    return (s.rolling(w, center=True, min_periods=1).max() - s.rolling(w, center=True, min_periods=1).min()).to_numpy()


def harp_kinematics(harp, behavior, vmax=25.0):
    """Per trial, what Harp asks of the motor between its first and last sample: samples per s,
    path (sum of |steps|) vs net travel, the 10-ms command speed (median, 95th, 99th percentile
    over the bins where it moves), the fraction of the time it asks for more than `vmax` mm/s,
    direction reversals per s, and the fraction of time at the two ends of the trial's range."""
    rows = []
    for tr, (ht, hv) in harp.items():
        if len(ht) < 2 or ht[-1] - ht[0] < 2 * CMD_DT:
            continue
        g, h = harp_command(ht, hv, ht[0], ht[-1], hv[0])
        d = np.diff(h)
        sp = np.abs(d) / CMD_DT
        mv = sp > 0
        dur = ht[-1] - ht[0]
        sgn = np.sign(d[np.abs(d) > 0.01])
        lo, hi = hv.min(), hv.max()
        rows.append({'trial': int(tr), 'feedback_type': behavior.get(tr, {}).get('feedback_type'),
                     'harp_n': len(ht), 'harp_rate_hz': len(ht) / dur, 'active_s': dur,
                     'net_mm': abs(hv[-1] - hv[0]), 'range_mm': hi - lo,
                     'path_mm': float(np.abs(np.diff(hv)).sum()), 'path_10ms_mm': float(np.abs(d).sum()),
                     'speed_p50': np.median(sp[mv]) if mv.any() else 0.0,
                     'speed_p95': np.percentile(sp[mv], 95) if mv.any() else 0.0,
                     'speed_p99': np.percentile(sp[mv], 99) if mv.any() else 0.0,
                     'frac_over_vmax': float((sp > vmax).mean()),
                     'reversals_per_s': float((np.diff(sgn) != 0).sum() / dur),
                     'frac_at_ends': float(((h - lo < 0.1) | (hi - h < 0.1)).mean()) if hi - lo >= MIN_MOVE_MM else np.nan})
    return pd.DataFrame(rows)


def motor_model(df, harp, behavior, fit, vmaxs=MOTOR_VMAX, lags=MOTOR_LAGS, frame_every=3):
    """Video lickport (session fit `fit`) against the speed-limited Harp command, one session x
    camera. Errors are |video - model| capped at ERR_CAP_MM, on the confident frames where the
    command moves (within +-MOVING_S); the lag is chosen per vmax for the whole session.

    Returns (trials, frames, spectra, lags):
      trials   per trial: feedback_type, n_moving, err_v<vmax> (mean capped error on moving
               frames), frac_static_far (fraction of confident frames with a command that has
               not changed for +-MOVING_S where the video is > FAR_MM away from it)
      frames   every `frame_every`-th moving frame: command speed (mm/s, 0.1 s window), and the
               signed error of each model
      spectra  per feedback_type: summed cross spectra of command (x) and video (y) over
               SPEC_N-sample segments (Hann window), for the Harp -> video transfer function
      lags     {vmax: chosen lag}"""
    vmaxs = list(vmaxs)
    v_all = video_mm(df, fit)
    t_all = df['t'].to_numpy()
    trials_sorted = sorted(harp)
    prev_last = {tr: harp[p][1][-1] for p, tr in zip([None] + trials_sorted[:-1], trials_sorted)
                 if p in harp and len(harp[p][1])}
    per_trial = []                       # (trial, fb, models, g, frame t, frame v, moving mask, static mask)
    tot = np.zeros((len(vmaxs), len(lags)))
    cnt = np.zeros(len(lags))
    win = np.hanning(SPEC_N)
    spec = {}
    for tr, idx in df.groupby('trial').indices.items():
        if tr not in harp or len(harp[tr][0]) < 2:
            continue
        ht, hv = harp[tr]
        fb = behavior.get(tr, {}).get('feedback_type')
        g, cmd = harp_command(ht, hv, ht[0] - 0.5, ht[-1] + 0.5, prev_last.get(tr, hv[0]))
        models = [rate_limit(cmd, v) for v in vmaxs]
        n_w = int(round(MOVING_S / CMD_DT))
        moving_g = _window_range(cmd, n_w) > 0.05
        t, v = t_all[idx], v_all[idx]
        conf = np.isfinite(v) & (t >= g[0]) & (t <= g[-1])
        t, v = t[conf], v[conf]
        if len(t) < 20:
            continue
        per_trial.append((tr, fb, models, g, t, v, moving_g))
        for j, lag in enumerate(lags):
            gi = np.clip(np.round((t - lag - g[0]) / CMD_DT).astype(int), 0, len(g) - 1)
            mv = moving_g[gi]
            cnt[j] += mv.sum()
            for i, m in enumerate(models):
                tot[i, j] += np.minimum(np.abs(v[mv] - m[gi[mv]]), ERR_CAP_MM).sum()
        # spectra: video interpolated onto the grid (unshifted), gaps > 30 ms left out
        y = np.interp(g, t, v, left=np.nan, right=np.nan)
        k = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
        y[np.minimum(np.abs(t[k] - g), np.abs(t[k - 1] - g)) > 0.03] = np.nan
        good = np.isfinite(y)
        edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
        s = spec.setdefault(fb, {'pxx': 0.0, 'pyy': 0.0, 'pxy': 0.0, 'n': 0})
        for a, b in zip(edges[::2], edges[1::2]):
            for k0 in range(a, b - SPEC_N + 1, SPEC_N // 2):
                xs, ys = cmd[k0:k0 + SPEC_N], y[k0:k0 + SPEC_N]
                if np.ptp(xs) < 0.05:
                    continue
                X = np.fft.rfft((xs - xs.mean()) * win)
                Y = np.fft.rfft((ys - ys.mean()) * win)
                s['pxx'] = s['pxx'] + np.abs(X) ** 2
                s['pyy'] = s['pyy'] + np.abs(Y) ** 2
                s['pxy'] = s['pxy'] + np.conj(X) * Y
                s['n'] += 1
    if not per_trial:
        return None, None, None, None
    best = {vm: float(lags[int(np.argmin(tot[i] / np.maximum(cnt, 1)))]) for i, vm in enumerate(vmaxs)}
    names = ['raw' if not np.isfinite(vm) else f'v{vm:g}' for vm in vmaxs]
    i_raw = int(np.argmax(~np.isfinite(vmaxs))) if not np.all(np.isfinite(vmaxs)) else len(vmaxs) - 1
    rows, frames = [], []
    for tr, fb, models, g, t, v, moving_g in per_trial:
        raw = models[i_raw]
        # frame classes and command speed at the raw-Harp lag
        gr = np.clip(np.round((t - best[vmaxs[i_raw]] - g[0]) / CMD_DT).astype(int), 0, len(g) - 1)
        moving, static = moving_g[gr], ~moving_g[gr]
        cs = pd.Series(np.abs(np.gradient(raw, CMD_DT))).rolling(
            int(round(0.1 / CMD_DT)), center=True, min_periods=1).mean().to_numpy()
        keep = np.flatnonzero(moving)[::frame_every]
        r = {'trial': int(tr), 'feedback_type': fb, 'n_frames': len(t),
             'n_moving': int(moving.sum()), 'n_static': int(static.sum()),
             'frac_static_far': float((static & (np.abs(v - raw[gr]) > FAR_MM)).sum() / max(static.sum(), 1))}
        fr = pd.DataFrame({'trial': int(tr), 'feedback_type': fb, 't': t[keep], 'cmd_speed': cs[gr[keep]]})
        for name, vm, m in zip(names, vmaxs, models):
            gi = np.clip(np.round((t - best[vm] - g[0]) / CMD_DT).astype(int), 0, len(g) - 1)
            e = v - m[gi]
            r['err_' + name] = float(np.minimum(np.abs(e[moving]), ERR_CAP_MM).mean()) if moving.any() else np.nan
            fr['err_' + name] = e[keep]
        rows.append(r)
        frames.append(fr)
    spectra = []
    freq = np.fft.rfftfreq(SPEC_N, CMD_DT)
    for fb, s in spec.items():
        if s['n']:
            spectra.append(pd.DataFrame({'feedback_type': fb, 'f': freq, 'pxx': s['pxx'], 'pyy': s['pyy'],
                                         'pxy_re': np.real(s['pxy']), 'pxy_im': np.imag(s['pxy']), 'n_seg': s['n']}))
    return (pd.DataFrame(rows), pd.concat(frames, ignore_index=True),
            pd.concat(spectra, ignore_index=True) if spectra else None, best)


def all_motor(fits, cache_dir, refresh=False, model=None, progress=True, session_frames=None):
    """motor_model + harp_kinematics for every session x camera of `fits` (lickport rows with a
    fit), cached per session x camera. `session_frames(subject, session, device)` -> (df, harp,
    events) can be passed to reuse already loaded data. Returns (trials, frames, spectra,
    lags, kinematics), each with subject_id, session, device, rig."""
    model = model or model_key()
    os.makedirs(cache_dir, exist_ok=True)
    fl = fits[(fits['keypoint_name'] == 'lickport')].dropna(subset=['gain'])
    out = {k: [] for k in ('trials', 'frames', 'spectra', 'lags', 'kin')}
    for i, fit in enumerate(fl.to_dict('records')):
        sk = {'subject_id': fit['subject_id'], 'session': int(fit['session'])}
        path = os.path.join(cache_dir, f"{sk['subject_id']}_{sk['session']}_{fit['device']}_{model['pose_model_version']}"
                                       f"_motor_v{CACHE_VERSION}.pkl")
        if os.path.exists(path) and not refresh:
            res = pd.read_pickle(path)
        else:
            if progress:
                print(f"motor model {i + 1}/{len(fl)}: {sk['subject_id']} s{sk['session']} {fit['device']}", flush=True)
            if session_frames is not None:
                df, harp, _ = session_frames(sk['subject_id'], sk['session'], fit['device'])
            else:
                df = load_lickport(sk, fit['device'], keypoints=('lickport',), model=model)
                harp, _, _ = load_harp(sk)
            behavior = {int(b['trial']): b for b in (experiment.BehaviorTrial * experiment.Block.proj('feedback_type') & sk)
                        .fetch('trial', 'feedback_type', as_dict=True)}
            tr, fr, sp, lags = motor_model(df, harp, behavior, fit)
            res = {'trials': tr, 'frames': fr, 'spectra': sp,
                   'lags': pd.DataFrame({'vmax': list(lags), 'lag': list(lags.values())}) if lags else None,
                   'kin': harp_kinematics(harp, behavior)}
            pd.to_pickle(res, path)
        for k, d in res.items():
            if d is not None and len(d):
                d = d.copy()
                for c in ('subject_id', 'session', 'device', 'rig'):
                    d[c] = fit[c]
                out[k].append(d)
    return tuple(pd.concat(out[k], ignore_index=True) if out[k] else None
                 for k in ('trials', 'frames', 'spectra', 'lags', 'kin'))


def position_feedback_sessions(include_humans=False):
    """Sessions with at least one position-feedback block, with rig, date and whether any of
    their videos is tracked by the current model. Human sessions log the projected action
    instead of the motor (motor off), so they are left out by default."""
    b = (experiment.Block * experiment.Session.proj('rig', 'session_date')).fetch(format='frame').reset_index()
    b = b[b['feedback_type'].str.contains('position')]
    s = b.groupby(['subject_id', 'session', 'rig', 'session_date'])['feedback_type'].agg(
        lambda x: ', '.join(sorted(set(x)))).reset_index()
    if not include_humans:
        s = s[~s['subject_id'].str.startswith('human')]
    tracked = pd.DataFrame((vt.PoseEstimation & model_key()).fetch('subject_id', 'session', as_dict=True)).drop_duplicates()
    tracked['tracked'] = True
    s = s.merge(tracked, on=['subject_id', 'session'], how='left')
    s['tracked'] = s['tracked'].eq(True)
    return s.reset_index(drop=True)


def all_kinematics(session_keys, cache_path, refresh=False, progress=True):
    """harp_kinematics of every trial of the given sessions (DataFrame with subject_id, session),
    from Harp only (no video needed); cached in one pickle, extended with new sessions."""
    have = pd.read_pickle(cache_path) if os.path.exists(cache_path) and not refresh else None
    done = set() if have is None else set(zip(have['subject_id'], have['session']))
    out = [] if have is None else [have]
    todo = [k for k in session_keys[['subject_id', 'session']].drop_duplicates().itertuples(index=False)
            if (k.subject_id, k.session) not in done]
    for i, k in enumerate(todo):
        if progress:
            print(f'harp kinematics {i + 1}/{len(todo)}: {k.subject_id} s{k.session}', flush=True)
        sk = {'subject_id': k.subject_id, 'session': int(k.session)}
        harp = {}
        for r in (experiment.TrialRewardPortPosition & sk).fetch(
                'trial', 'reward_port_position_time', 'reward_port_position_values', as_dict=True):
            t = np.asarray(r['reward_port_position_time'], float)
            v = np.asarray(r['reward_port_position_values'], float)
            o = np.argsort(t, kind='stable')
            harp[int(r['trial'])] = (t[o], v[o])
        beh = {int(b['trial']): b for b in (experiment.BehaviorTrial * experiment.Block.proj('feedback_type') & sk)
               .fetch('trial', 'feedback_type', as_dict=True)}
        d = harp_kinematics(harp, beh)
        d['subject_id'], d['session'] = k.subject_id, int(k.session)
        out.append(d)
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if todo:
        res.to_pickle(cache_path)
    return res


def transfer_function(spectra, by):
    """Harp command -> video transfer function from summed cross spectra: gain |Pxy / Pxx|,
    phase, coherence |Pxy|^2 / (Pxx Pyy), per group `by` and frequency."""
    s = spectra.groupby(by + ['f'])[['pxx', 'pyy', 'pxy_re', 'pxy_im', 'n_seg']].sum().reset_index()
    pxy = s['pxy_re'] + 1j * s['pxy_im']
    s['gain'] = np.abs(pxy) / s['pxx']
    s['phase'] = np.angle(pxy)
    s['coherence'] = np.abs(pxy) ** 2 / (s['pxx'] * s['pyy'])
    return s


# ---------------------------------------------------------------- video (optional)

def video_path(file_key):
    """Absolute path of a VideoFile, or None when the raw data folder is not reachable."""
    root = dj.config.get('path.raw_data')
    if not root or not os.path.isdir(root):
        return None
    rel = (videography.VideoFile & file_key).fetch1('file_path').replace('\\', '/')
    path = os.path.join(root, rel)
    return path if os.path.exists(path) else None


def read_frame(trial_key, t):
    """Frame of a trial's video (trial_key: subject_id, session, trial, device) at t s from trial
    start, as an RGB array; None if the video or OpenCV is not available."""
    try:
        import cv2
    except ImportError:
        return None
    tv = (videography.TrialVideo & trial_key).fetch1()
    path = video_path({k: tv[k] for k in ('subject_id', 'session', 'rig', 'device')} | {'video_file_idx': tv['video_file_idx']})
    if path is None:
        return None
    i = int(tv['trial_start_frame'] + np.argmin(np.abs(tv['trial_frame_times'] - t)))
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None
