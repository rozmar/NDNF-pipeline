"""Extract short, multi-view, synchronized video clips for Lightning Pose (LP) labelling.

Clip selection is driven by the DataJoint pipeline: every trial that has video for all requested
cameras is scored by how much the mouse is doing (force-sensor submovements + touch time, from
behavior_analysis.TrialSubmovements / TrialTouchTimes), and clips are sampled per session so the
labelled set spans many mice / sessions / blocks - mostly high-action windows, plus a minority of
random windows so resting / unusual poses are represented too (LP generalizes poorly to poses it
never saw labelled).

Output (LP multi-view convention): <clip_name>_<view>.mp4, where clip_name is e.g.
    M04_session44_block4_trial2_t1234s
and view is the camera (lab.Device) name. The same clip_name is used for every camera, and all
views of a clip contain exactly the same frames (cameras share one hardware trigger, so they share
VideoFileFrameTimes). A manifest CSV maps every clip back to subject/session/block/trial/frames,
so labels (or LP predictions) can be tied back to the pipeline later.

Temporal resolution: clips are written at the native frame rate (no temporal downsampling) -
see the README section / notes in extract_lp_clips' docstring.

Usage
-----
    import datajoint as dj
    dj.config.load(...); dj.conn()
    from ndnf_pipeline.tools.lightning_pose_export import select_lp_clips, extract_lp_clips

    clips = select_lp_clips(cameras=['FrontCamera', 'SideCamera'], n_action_per_session=3,
                            n_random_per_session=1, clip_s=10.0)
    extract_lp_clips(clips, '/path/to/lp_project/videos')


    # or you can manually populate TrialSubmovements for the specific session before selecting clips
    behavior_analysis.TrialSubmovements.populate(
        {'subject_id': 'M025',
        'session':8},
        display_progress=True, 
        suppress_errors=True)  # the activity score needs this
    #this is how it selects the video.. but this might be an overkill
    from tools.lightning_pose_export import select_lp_clips, extract_lp_clips
    #%%
    clips = select_lp_clips(cameras=['FrontCamera', 'SideCamera'],
                            restriction={'subject_id': 'M025', 'session': 8},            # e.g. {'subject_id': 'M034'}
                            clip_s=10.0, n_action_per_session=3, n_random_per_session=1)
    clips.sort_values('score')
    #%%                     # look at what it picked before writing anything
    manifest = extract_lp_clips(clips, '/home/rozsam/temp/LP_Videos')
    #before that you need to populate TrialSubmovements
"""
import os
import subprocess

import cv2
import numpy as np
import pandas as pd
import datajoint as dj

from ndnf_pipeline import experiment, videography, behavior_analysis
from ndnf_pipeline.plot.videography_plots import _resolve_case_insensitive

SESSION_KEY = ['subject_id', 'session']
TRIAL_KEY = ['subject_id', 'session', 'trial']


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _fetch_df(query, *attrs):
    return pd.DataFrame(query.fetch(*attrs, as_dict=True))


def _activity_events(restriction, touch_param_id, sat_param_id, subm_param_id):
    """Session-relative touch intervals and submovement onset times, one fetch each."""
    trial_times = _fetch_df(experiment.SessionTrial & restriction,
                            *TRIAL_KEY, 'trial_start_time')
    if trial_times.empty:
        return pd.DataFrame(), pd.DataFrame()
    trial_times['trial_start_time'] = trial_times['trial_start_time'].astype(float)

    touch = _fetch_df(behavior_analysis.TrialTouchTimes.TouchEpoch & restriction
                      & {'is_touch': 1, 'touch_param_id': touch_param_id,
                         'sat_param_id': sat_param_id},
                      *TRIAL_KEY, 'start_time', 'end_time')
    subm = _fetch_df(behavior_analysis.TrialSubmovements.Submovement & restriction
                     & {'touch_param_id': touch_param_id, 'sat_param_id': sat_param_id,
                        'subm_param_id': subm_param_id},
                     *TRIAL_KEY, 'start_time')

    if not touch.empty:
        touch = touch.merge(trial_times, on=TRIAL_KEY)
        touch['t0'] = touch['start_time'] + touch['trial_start_time']
        touch['t1'] = touch['end_time'] + touch['trial_start_time']
    if not subm.empty:
        subm = subm.merge(trial_times, on=TRIAL_KEY)
        subm['t'] = subm['start_time'] + subm['trial_start_time']
    return touch, subm


def _best_window(t_lo, t_hi, clip_s, touch_iv, subm_t, step_s=0.25):
    """Slide a clip_s window over [t_lo, t_hi]; score = n submovement onsets + touch seconds.

    Both terms are ~O(10) for a 10 s window of active pushing, so neither dominates. Returns
    (window_start, score). If the span is shorter than clip_s the whole span is returned.
    """
    if t_hi - t_lo <= clip_s:
        starts = np.array([t_lo])
    else:
        starts = np.arange(t_lo, t_hi - clip_s + 1e-9, step_s)
    ends = starts + clip_s
    score = np.zeros(len(starts))
    if len(subm_t):
        score += (np.searchsorted(subm_t, ends) - np.searchsorted(subm_t, starts))
    for a, b in touch_iv:
        score += np.clip(np.minimum(ends, b) - np.maximum(starts, a), 0, None)
    i = int(np.argmax(score))
    return float(starts[i]), float(score[i])


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def select_lp_clips(cameras, restriction=None, clip_s=10.0, pad_s=2.0,
                    n_action_per_session=3, n_random_per_session=1, action_quantile=0.75,
                    max_per_block=None, touch_param_id=0, sat_param_id=0, subm_param_id=0,
                    seed=0):
    """Choose clip windows across sessions. Returns a DataFrame (one row per clip, all cameras).

    cameras: list of lab.Device names (views). Only trials with TrialVideo for all are used.
    restriction: any DataJoint restriction on sessions/trials (dict, list of dicts, string, or
        query), e.g. {'subject_id': 'M04'} or 'session_date > "2026-06-01"'.
    clip_s: clip length (s). pad_s: the window may extend this far outside the trial (s), so
        approach / withdrawal around the trial is included.
    n_action_per_session: clips drawn at random from the session's top-scoring trials
        (score >= action_quantile within that session), using each trial's best window.
    n_random_per_session: clips from other trials with a random window (quiet/unusual poses).
    max_per_block: optional cap on clips from one block, to spread clips across blocks.
    """
    rng = np.random.default_rng(seed)
    restriction = {} if restriction is None else restriction

    # trials with video on every requested camera. Restrict (semijoin) per camera rather than
    # joining TrialVideo with itself: 'device' is part of TrialVideo's primary key, so a join of
    # two cameras' rows would match on device too and always come back empty.
    trials_q = (experiment.BehaviorTrial * experiment.SessionTrial) & restriction
    for cam in cameras:
        trials_q = trials_q & (videography.TrialVideo & {'device': cam}).proj()
    trials = _fetch_df(trials_q, *TRIAL_KEY, 'block', 'trial_start_time', 'trial_end_time')
    if trials.empty:
        raise RuntimeError('No trials with video on all of these cameras: %s' % cameras)
    vf = _fetch_df((videography.TrialVideo & trials_q.proj()) & [{'device': c} for c in cameras],
                   *TRIAL_KEY, 'device', 'video_file_idx')
    vf = vf.pivot_table(index=TRIAL_KEY, columns='device', values='video_file_idx',
                        aggfunc='first').add_prefix('vf_').reset_index()
    trials = trials.merge(vf, on=TRIAL_KEY)
    trials[['trial_start_time', 'trial_end_time']] = (
        trials[['trial_start_time', 'trial_end_time']].astype(float))

    touch, subm = _activity_events(trials_q.proj(), touch_param_id, sat_param_id, subm_param_id)
    if subm.empty and touch.empty:
        print('WARNING: no TrialSubmovements / TouchEpoch rows found for these trials - '
              'populate behavior_analysis first; falling back to random windows only.')

    rows = []
    for skey, s_trials in trials.groupby(SESSION_KEY, sort=True):
        s_touch = touch[(touch[SESSION_KEY] == skey).all(axis=1)] if not touch.empty else touch
        s_subm = subm[(subm[SESSION_KEY] == skey).all(axis=1)] if not subm.empty else subm
        touch_iv = s_touch[['t0', 't1']].to_numpy() if not s_touch.empty else np.empty((0, 2))
        subm_t = np.sort(s_subm['t'].to_numpy()) if not s_subm.empty else np.empty(0)

        cand = []
        for _, tr in s_trials.iterrows():
            lo, hi = tr.trial_start_time - pad_s, tr.trial_end_time + pad_s
            in_span = (touch_iv[:, 1] > lo) & (touch_iv[:, 0] < hi)
            start, score = _best_window(lo, hi, clip_s, touch_iv[in_span],
                                        subm_t[(subm_t >= lo) & (subm_t <= hi)])
            cand.append({**tr.to_dict(), 't_start': start, 'score': score,
                         'span_lo': lo, 'span_hi': hi})
        cand = pd.DataFrame(cand)

        def take(pool, n, kind):
            picked = []
            for idx in rng.permutation(pool.index):
                if len(picked) >= n:
                    break
                if max_per_block is not None:
                    used = sum(1 for r in rows + picked
                               if (r['subject_id'], r['session'], r['block']) ==
                               (*skey, cand.at[idx, 'block']))
                    if used >= max_per_block:
                        continue
                r = cand.loc[idx].to_dict()
                if kind == 'random':
                    hi_start = max(r['span_lo'], r['span_hi'] - clip_s)
                    r['t_start'] = float(rng.uniform(r['span_lo'], hi_start))
                r['selection'] = kind
                picked.append(r)
            return picked

        has_scores = cand['score'].max() > 0
        if has_scores:
            thr = cand['score'].quantile(action_quantile)
            action = take(cand[cand['score'] >= thr], n_action_per_session, 'action')
        else:
            action = []
        rows += action
        used_trials = {r['trial'] for r in action}
        n_rand = n_random_per_session + (0 if has_scores else n_action_per_session)
        rows += take(cand[~cand['trial'].isin(used_trials)], n_rand, 'random')

    clips = pd.DataFrame(rows)
    clips['t_end'] = clips['t_start'] + clip_s
    clips['clip_name'] = clips.apply(_clip_name, axis=1)
    keep = [*TRIAL_KEY, 'block', 'selection', 'score', 't_start', 't_end', 'clip_name',
            *[f'vf_{c}' for c in cameras]]
    clips = clips[keep].reset_index(drop=True)
    clips.attrs['cameras'] = list(cameras)
    print(f'Selected {len(clips)} clips from {clips.groupby(SESSION_KEY).ngroups} sessions '
          f'({(clips.selection == "action").sum()} action, '
          f'{(clips.selection == "random").sum()} random).')
    return clips


def _clip_name(r):
    # LP splits the view name off the end of the filename, so the clip name may contain '_',
    # but must be identical across views; spaces are replaced to keep paths shell-friendly
    subject = str(r['subject_id']).replace(' ', '-')
    return (f"{subject}_session{int(r['session'])}_block{int(r['block'])}"
            f"_trial{int(r['trial'])}_t{int(round(r['t_start']))}s")


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _video_path(key, cam, vf_idx):
    rel = (videography.VideoFile & key & {'device': cam, 'video_file_idx': int(vf_idx)}
           ).fetch1('file_path').replace('\\', '/')
    return _resolve_case_insensitive(dj.config['path.raw_data'], rel)


def _write_clip(src, dst, first_frame, n_frames, fps, crf):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f'Could not open {src}')
    # one seek, then sequential reads (see videography_plots._advance_to_frame: per-frame
    # seeking in h264 mkv is ~80x slower)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(first_frame))
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f'Could not read frame {first_frame} of {src}')
    h, w = frame.shape[:2]
    cmd = ['ffmpeg', '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}', '-i', '-',
           # yuv420p needs even dimensions; h264 + yuv420p is what LP's DALI loader expects
           '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
           '-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf), '-pix_fmt', 'yuv420p',
           dst]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n_written = 0
    try:
        while True:
            proc.stdin.write(frame.tobytes())
            n_written += 1
            if n_written >= n_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
    finally:
        cap.release()
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg failed writing {dst}')
    return n_written


def extract_lp_clips(clips, out_dir, cameras=None, crf=18, overwrite=False,
                     manifest_name='clip_manifest.csv'):
    """Write <clip_name>_<camera>.mp4 for every clip and camera, plus a manifest CSV.

    Frame rate: clips keep the native rate (no temporal downsampling). Labelling only touches a
    few hundred frames anyway, and LP's temporal pieces (context/TCN models, temporal loss) and
    later inference should see the same frame rate the model will run on. Spatial size is also
    kept - LP resizes internally (data.image_resize_dims), so no need to rescale here.

    crf: x264 quality (lower = better; 18 is visually lossless, fine for labelling).
    """
    cameras = list(cameras or clips.attrs.get('cameras'))
    os.makedirs(out_dir, exist_ok=True)
    frame_times_cache = {}
    records = []

    for i, c in clips.iterrows():
        key = {'subject_id': c.subject_id, 'session': int(c.session)}

        # common frame range from the first camera's clock; all cameras share the Harp trigger,
        # and we verify that below rather than assume it
        per_cam = {}
        for cam in cameras:
            vf_idx = int(c[f'vf_{cam}'])
            ck = (c.subject_id, int(c.session), cam, vf_idx)
            if ck not in frame_times_cache:
                frame_times_cache[ck] = (videography.VideoFileFrameTimes & key
                                         & {'device': cam, 'video_file_idx': vf_idx}
                                         ).fetch1('frame_times')
            ft = frame_times_cache[ck]
            i0 = int(np.searchsorted(ft, c.t_start))
            i1 = int(np.searchsorted(ft, c.t_end))
            per_cam[cam] = (vf_idx, ft, i0, i1)

        n_frames = min(i1 - i0 for _, _, i0, i1 in per_cam.values())
        if n_frames < 10:
            print(f'[{i + 1}/{len(clips)}] {c.clip_name}: only {n_frames} frames, skipped')
            continue
        ref_t = per_cam[cameras[0]][1][per_cam[cameras[0]][2]]
        for cam, (_, ft, i0, _) in per_cam.items():
            if abs(ft[i0] - ref_t) > 0.5 * np.median(np.diff(ft)):
                print(f'WARNING {c.clip_name}: {cam} first frame is {ft[i0] - ref_t:+.4f}s off '
                      f'from {cameras[0]} - views may not be frame-synchronous')

        for cam, (vf_idx, ft, i0, _) in per_cam.items():
            dst = os.path.join(out_dir, f'{c.clip_name}_{cam}.mp4')
            fps = 1.0 / float(np.median(np.diff(ft[i0:i0 + n_frames])))
            if os.path.exists(dst) and not overwrite:
                n_written = n_frames
            else:
                n_written = _write_clip(_video_path(key, cam, vf_idx), dst, i0, n_frames, fps, crf)
                if n_written < n_frames:
                    print(f'WARNING {dst}: wrote {n_written}/{n_frames} frames (video shorter '
                          f'than its frame_times?)')
            records.append({**c.drop([f'vf_{x}' for x in cameras]).to_dict(), 'camera': cam,
                            'video_file_idx': vf_idx, 'first_frame': i0,
                            'n_frames': n_written, 'fps': fps,
                            'first_frame_time': float(ft[i0]),
                            'file': os.path.basename(dst)})
        print(f'[{i + 1}/{len(clips)}] {c.clip_name} ({c.selection}, score={c.score:.1f}, '
              f'{n_frames} frames)')

    manifest = pd.DataFrame(records)
    manifest.to_csv(os.path.join(out_dir, manifest_name), index=False)
    return manifest
