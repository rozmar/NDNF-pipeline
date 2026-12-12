"""Reading and clock-aligning thermal camera recordings (no DataJoint connection needed).

The thermal camera (Topdon TC001, UVC) is not triggered by the Harp clock: a separate host
process grabs frames and writes, per recording folder (behavior-videos/<camera>/):

    recording.json   frame layout, raw->celsius calibration, fps, list of files
    metadata.csv     one row per written frame: frame, file, frame_in_file, host_time,
                     harp_time_est, trial, last_event, duplicate, raw_min, raw_max, raw_mean
    events.csv       the Bonsai software events the process received, with the host time
                     of receipt (host_time_received) and, if known, their harp_time
    video_NNN.mkv    ffv1 gray16le videos; a new file is started every N trials

Frames only carry host (Unix epoch) times. Each software event is logged twice: in
events.csv with its host receive time, and in behavior/SoftwareEvents/<name>.json with its
Harp timestamp. Matching the two gives a linear host->harp clock map (~1 ms residuals).
"""
import json
import os
import subprocess

import numpy as np
import pandas as pd

RECORDING_INFO_FILE = 'recording.json'
FRAME_METADATA_FILE = 'metadata.csv'
EVENTS_FILE = 'events.csv'

_MATCH_WINDOW = 0.1        # (s) max distance between a host-received event and its harp twin
_OUTLIER_RESIDUAL = 0.01   # (s) pairs further than this from the first fit are dropped


def is_thermal_recording_dir(camera_dir):
    return all(os.path.exists(os.path.join(camera_dir, f))
               for f in (RECORDING_INFO_FILE, FRAME_METADATA_FILE, EVENTS_FILE))


def read_recording(camera_dir):
    """(recording_info dict, frame metadata DataFrame, events DataFrame) of one recording folder."""
    with open(os.path.join(camera_dir, RECORDING_INFO_FILE)) as f:
        info = json.load(f)
    frames = pd.read_csv(os.path.join(camera_dir, FRAME_METADATA_FILE))
    events = pd.read_csv(os.path.join(camera_dir, EVENTS_FILE))
    return info, frames, events


def read_software_event_times(softwareevents_dir, names):
    """{event name: array of harp timestamps} for the given SoftwareEvents/<name>.json files."""
    times = {}
    for name in names:
        path = os.path.join(softwareevents_dir, name + '.json')
        if not os.path.exists(path):
            continue
        ts = []
        with open(path) as f:
            for line in f:
                try:
                    ts.append(json.loads(line)['timestamp'])
                except (json.JSONDecodeError, KeyError):
                    continue
        times[name] = np.asarray(ts, dtype=float)
    return times


def fit_host_to_harp(events, softwareevents_dir):
    """Linear map harp_time = slope * host_time + intercept for one recording folder.

    Returns dict(slope, intercept, n_events, max_residual), or None if fewer than 3 events
    could be paired. Events are paired by name: a coarse offset comes from event types whose
    counts agree in both logs, then every host event is paired with the nearest harp event of
    the same name.
    """
    events = events.dropna(subset=['host_time_received'])
    if 'harp_time' in events and events['harp_time'].notna().sum() >= 3:
        paired = events.dropna(subset=['harp_time'])
        host, harp = paired['host_time_received'].values, paired['harp_time'].values
    else:
        harp_times = read_software_event_times(softwareevents_dir, events['name'].unique())
        coarse = [events.loc[events['name'] == name, 'host_time_received'].values - t
                  for name, t in harp_times.items()
                  if len(t) and (events['name'] == name).sum() == len(t)]
        if not coarse:
            return None
        offset = np.median(np.concatenate(coarse))
        host, harp = [], []
        for name, t in harp_times.items():
            if not len(t):
                continue
            for h in events.loc[events['name'] == name, 'host_time_received'].values:
                nearest = t[np.argmin(np.abs(t - (h - offset)))]
                if abs(nearest - (h - offset)) < _MATCH_WINDOW:
                    host.append(h)
                    harp.append(nearest)
        host, harp = np.asarray(host), np.asarray(harp)
    if len(host) < 3:
        return None
    # fit on host times relative to their mean: epoch seconds (~1.8e9) would lose precision
    host0 = host.mean()
    p = np.polyfit(host - host0, harp, 1)
    keep = np.abs(harp - np.polyval(p, host - host0)) < _OUTLIER_RESIDUAL
    if keep.sum() >= 3:
        p = np.polyfit(host[keep] - host0, harp[keep], 1)
        host, harp = host[keep], harp[keep]
    residuals = harp - np.polyval(p, host - host0)
    return {'slope': p[0], 'intercept': p[1] - p[0] * host0,
            'n_events': int(len(host)), 'max_residual': float(np.abs(residuals).max())}


def host_to_harp(host_time, clock_fit):
    return clock_fit['slope'] * np.asarray(host_time, dtype=float) + clock_fit['intercept']


# the camera is mounted rotated: its sensor image shows the scene turned 90° to the left, so
# temperature images are turned 90° clockwise (np.rot90 k=-1) to show the scene upright
THERMAL_ROT90_K = -1


def orient(image):
    """Upright view of a thermal image (or a stack of them, frames on the first axis)."""
    return np.rot90(image, k=THERMAL_ROT90_K, axes=(-2, -1))


def raw_to_celsius(raw, raw_scale, raw_offset):
    return np.asarray(raw, dtype=np.float32) * raw_scale + raw_offset


def read_frames(video_path, frame_layout, start=0, stop=None):
    """Raw uint16 frames [start, stop) of one thermal video, shape (n, height, width).

    The full frame holds the camera's 8-bit preview image, the radiometric thermal image and a
    few metadata columns side by side; use split_frames() to get the parts.
    """
    height, width = frame_layout['shape']
    select = 'gte(n\\,{})'.format(start) if stop is None else 'between(n\\,{}\\,{})'.format(start, stop - 1)
    cmd = ['ffmpeg', '-v', 'error', '-i', str(video_path), '-vf', 'select=' + select,
           '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray16le', '-']
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype='<u2').reshape(-1, height, width)


def split_frames(frames, frame_layout):
    """(thermal raw values, preview image) column blocks of frames from read_frames()."""
    t0, t1 = frame_layout['thermal_cols']
    i0, i1 = frame_layout['image_cols']
    return frames[..., t0:t1], frames[..., i0:i1]


def read_thermal_celsius(video_path, frame_layout, raw_scale, raw_offset, start=0, stop=None):
    """Upright temperature images (°C, float32) of frames [start, stop) of one thermal video."""
    thermal, _ = split_frames(read_frames(video_path, frame_layout, start, stop), frame_layout)
    return orient(raw_to_celsius(thermal, raw_scale, raw_offset))
