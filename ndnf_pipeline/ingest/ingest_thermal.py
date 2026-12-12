"""Ingest untriggered (host-clocked) thermal camera recordings into the videography schema.

Triggered cameras get their frame times from the Harp Behavior board while the session is
ingested (ingest_behavior_sessions). A thermal camera has no Harp trigger, so its frames are put
on the session clock afterwards, per raw session folder:

    host time  --(events.csv <-> SoftwareEvents fit)-->  harp time
    harp time  --(this folder's Trial events <-> experiment.SessionTrial starts)-->  session time

The second step only needs the trials already in the database, so sessions ingested before the
thermal camera was added are backfilled the same way as new ones.

Every camera folder under behavior-videos/ that holds recording.json, metadata.csv and
events.csv is treated as such a recording; the folder name is the lab.Device name, and the
device must be registered for the rig (Devices sheet, device type 'camera').
"""
import os

import numpy as np

from .. import lab, experiment, videography
from ..utils import thermal
from .ingest_behavior import _session_raw_folders
from .recover_software_events import RECOVERED_SOFTWARE_EVENTS

_TRIAL_MATCH_TOLERANCE = 1e-3   # (s) folder Trial events vs SessionTrial starts
_MAX_CLOCK_RESIDUAL = 0.01      # (s) warn above this host->harp fit residual


def _softwareevents_dir(session_dir):
    recovered = os.path.join(session_dir, 'behavior', RECOVERED_SOFTWARE_EVENTS)
    if os.path.isdir(recovered):
        return recovered
    return os.path.join(session_dir, 'behavior', 'SoftwareEvents')


def _harp_to_session_offset(trial_harp, session_starts, expected_first_trial):
    """(offset, index after this folder's last trial) such that session_time = harp_time + offset.

    A folder's trials are a contiguous run of the session's trials; find the run whose start
    times match this folder's Trial events. Returns (None, expected_first_trial) if no unique run.
    """
    n = len(trial_harp)
    if n == 0 or n > len(session_starts):
        return None, expected_first_trial
    candidates = [j for j in range(len(session_starts) - n + 1)
                  if np.all(np.abs(session_starts[j:j + n] - trial_harp
                                   - (session_starts[j] - trial_harp[0])) < _TRIAL_MATCH_TOLERANCE)]
    if expected_first_trial in candidates:
        j = expected_first_trial
    elif len(candidates) == 1:
        j = candidates[0]
    else:
        return None, expected_first_trial
    return session_starts[j] - trial_harp[0], j + n


def _thermal_camera_names(session_dirs):
    names = set()
    for session_dir in session_dirs:
        videos_dir = os.path.join(session_dir, 'behavior-videos')
        if not os.path.isdir(videos_dir):
            continue
        for camera in os.listdir(videos_dir):
            if thermal.is_thermal_recording_dir(os.path.join(videos_dir, camera)):
                names.add(camera)
    return sorted(names)


def _session_thermal_entries(dj, session_key, rig, camera, session_dirs, session_starts):
    """Rows to insert for one camera of one session, plus per-folder diagnostics."""
    rows = {'VideoFile': [], 'VideoFileFrameTimes': [], 'ThermalVideoFile': [], 'ThermalFrameStats': []}
    diagnostics = []
    next_trial = 0
    for session_dir in session_dirs:
        camera_dir = os.path.join(session_dir, 'behavior-videos', camera)
        if not thermal.is_thermal_recording_dir(camera_dir):
            continue
        folder = os.path.basename(session_dir)
        info, frames, events = thermal.read_recording(camera_dir)
        softwareevents_dir = _softwareevents_dir(session_dir)
        clock_fit = thermal.fit_host_to_harp(events, softwareevents_dir)
        if clock_fit is None:
            print('{} {}: could not pair events.csv with SoftwareEvents, skipping folder'.format(camera, folder))
            continue
        if clock_fit['max_residual'] > _MAX_CLOCK_RESIDUAL:
            print('{} {}: host->harp clock fit residual is {:.1f} ms'.format(
                camera, folder, clock_fit['max_residual'] * 1000))
        trial_harp = thermal.read_software_event_times(softwareevents_dir, ['Trial']).get('Trial', np.array([]))
        offset, matched_next_trial = _harp_to_session_offset(trial_harp, session_starts, next_trial)
        if offset is None:
            print('{} {}: its {} Trial events do not match the trials of session {}, skipping folder'.format(
                camera, folder, len(trial_harp), session_key))
            continue
        diagnostics.append({'folder': folder, 'first_trial': matched_next_trial - len(trial_harp),
                            'n_trials': len(trial_harp), 'n_frames': len(frames), **clock_fit})
        next_trial = matched_next_trial

        frame_session_times = thermal.host_to_harp(frames['host_time'].values, clock_fit) + offset
        frames = frames.assign(session_time=frame_session_times)
        calibration = info['calibration']
        for file_name, file_frames in frames.groupby('file', sort=True):
            file_frames = file_frames.sort_values('frame_in_file')
            if not np.array_equal(file_frames['frame_in_file'].values, np.arange(len(file_frames))):
                print('{} {}/{}: frame_in_file is not 0..n-1, skipping file'.format(camera, folder, file_name))
                continue
            video_path = os.path.join(camera_dir, file_name)
            if not os.path.exists(video_path):
                print('{} {}: {} listed in metadata.csv but missing'.format(camera, folder, file_name))
                continue
            file_key = {**session_key, 'rig': rig, 'device': camera,
                        'video_file_idx': len(rows['VideoFile'])}
            rows['VideoFile'].append({**file_key,
                                      'file_path': os.path.relpath(video_path, dj.config['path.raw_data']),
                                      'fps': info.get('sensor_fps'),
                                      'n_frames': len(file_frames)})
            rows['VideoFileFrameTimes'].append({**file_key, 'frame_times': file_frames['session_time'].values})
            rows['ThermalVideoFile'].append({**file_key,
                                             'raw_scale': calibration['raw_scale'],
                                             'raw_offset': calibration['raw_offset'],
                                             'frame_layout': info['frame_layout'],
                                             'camera_description': str(info.get('camera', ''))[:256],
                                             'clock_fit_slope': clock_fit['slope'],
                                             'clock_fit_intercept': clock_fit['intercept'],
                                             'clock_fit_n_events': clock_fit['n_events'],
                                             'clock_fit_max_residual': clock_fit['max_residual']})
            to_celsius = lambda col: thermal.raw_to_celsius(file_frames[col].values,
                                                            calibration['raw_scale'], calibration['raw_offset'])
            rows['ThermalFrameStats'].append({**file_key,
                                              'duplicate': file_frames['duplicate'].values.astype(bool),
                                              'temperature_min': to_celsius('raw_min'),
                                              'temperature_max': to_celsius('raw_max'),
                                              'temperature_mean': to_celsius('raw_mean')})
    return rows, diagnostics


def ingest_thermal_cameras(dj, only=None, dry_run=False):
    """Add the thermal camera recordings of every ingested session that does not have them yet.

    only: optional set of (subject_id, session_date) to restrict to.
    dry_run: insert nothing; return {(subject_id, session, camera): per-folder diagnostics}.
    """
    results = {}
    sessions = (experiment.Session & experiment.SessionTrial).fetch(
        'subject_id', 'session', 'session_date', 'rig', as_dict=True, order_by='subject_id, session')
    for session in sessions:
        if only is not None and (session['subject_id'], session['session_date']) not in only:
            continue
        session_key = {'subject_id': session['subject_id'], 'session': session['session']}
        rig = session['rig']
        session_dirs = _session_raw_folders(dj, session['subject_id'], rig, session['session_date'])
        for camera in _thermal_camera_names(session_dirs):
            recording_key = {**session_key, 'rig': rig, 'device': camera}
            if not dry_run and videography.VideoRecording & recording_key:
                continue
            if not dry_run and not lab.Device & {"rig": rig, "device": camera}:
                print('{} is not a registered device of rig {} (add it to the Devices sheet as a camera), '
                      'skipping session {}'.format(camera, rig, session_key))
                continue
            session_starts = np.asarray((experiment.SessionTrial & session_key).fetch(
                'trial_start_time', order_by='trial'), dtype=float)
            rows, diagnostics = _session_thermal_entries(dj, session_key, rig, camera, session_dirs, session_starts)
            if dry_run:
                results[(session['subject_id'], session['session'], camera)] = diagnostics
                continue
            if not rows['VideoFile']:
                continue
            with dj.conn().transaction:
                print('uploading {} videos of session {}'.format(camera, session_key))
                videography.VideoRecording.insert1(recording_key)
                videography.VideoFile.insert(rows['VideoFile'])
                videography.VideoFileFrameTimes.insert(rows['VideoFileFrameTimes'])
                videography.ThermalVideoFile.insert(rows['ThermalVideoFile'])
                videography.ThermalFrameStats.insert(rows['ThermalFrameStats'])
    if dry_run:
        return results
