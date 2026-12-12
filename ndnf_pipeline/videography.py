import os
import datajoint as dj
import numpy as np
from ndnf_pipeline.utils.pipeline_tools import get_schema_name
from ndnf_pipeline import lab, experiment
from ndnf_pipeline.utils import thermal

schema = dj.schema(get_schema_name('videography'), locals())


@schema
class VideoRecording(dj.Manual):
    """A camera (lab.Device with device_type='camera') recording for a session."""
    definition = """
    -> experiment.Session
    -> lab.Device
    """


@schema
class VideoFile(dj.Manual):
    definition = """
    -> VideoRecording
    video_file_idx  : smallint      # file index within session for this device, ordered chronologically
    ---
    file_path       : varchar(1000) # path relative to dj.config['path.raw_data']
    fps = null      : float         # nominal frames per second (for reference)
    n_frames = null : int           # total number of frames (for reference)
    """


@schema
class VideoFileFrameTimes(dj.Manual):
    """Frame timestamps for a video file — kept separate to avoid loading large blobs unnecessarily."""
    definition = """
    -> VideoFile
    ---
    frame_times : longblob  # (s) timestamp of each frame relative to session start
    """


@schema
class ThermalVideoFile(dj.Manual):
    """A video file of an untriggered thermal camera (e.g. ThermalCamera): how to turn its
    pixels into temperatures, and how well its host clock was mapped to the Harp clock.
    VideoFileFrameTimes of these files are host frame-arrival times mapped to session time."""
    definition = """
    -> VideoFile
    ---
    raw_scale           : float          # celsius = raw * raw_scale + raw_offset
    raw_offset          : float
    frame_layout        : longblob       # dict from recording.json: shape, thermal_cols, image_cols, metadata_cols
    camera_description  : varchar(256)
    clock_fit_slope     : double         # harp_time = slope * host_time + intercept
    clock_fit_intercept : double
    clock_fit_n_events  : int            # software events paired between events.csv and SoftwareEvents
    clock_fit_max_residual : float       # (s) largest residual of the paired events
    """


@schema
class ThermalFrameStats(dj.Manual):
    """Per-frame summary of the thermal image, as logged by the recording process."""
    definition = """
    -> ThermalVideoFile
    ---
    duplicate        : longblob   # bool, frame repeats the previous sensor frame
    temperature_min  : longblob   # (°C) per frame
    temperature_max  : longblob   # (°C) per frame
    temperature_mean : longblob   # (°C) per frame
    """


@schema
class TrialVideo(dj.Computed):
    definition = """
    -> experiment.SessionTrial
    -> VideoRecording
    ---
    video_file_idx    : smallint   # which VideoFile this trial falls in
    trial_start_frame : int        # index of first frame within that file
    trial_end_frame   : int        # index of last frame within that file
    trial_frame_times : longblob   # (s) timestamp of each frame relative to trial start
    """

    @property
    def key_source(self):
        return experiment.SessionTrial * VideoRecording & VideoFileFrameTimes

    def make(self, key):
        trial_start, trial_end = (experiment.SessionTrial & key).fetch1(
            'trial_start_time', 'trial_end_time')
        trial_start = float(trial_start)
        trial_end   = float(trial_end)

        vid_idxs, frame_times_list = (VideoFile * VideoFileFrameTimes & key).fetch(
            'video_file_idx', 'frame_times', order_by='video_file_idx')

        # a trial can straddle two files (thermal cameras start a new file every few trials,
        # and its last frames before the switch can land just after the trial start): keep the
        # file holding most of the trial
        masks = [(frame_times >= trial_start) & (frame_times <= trial_end) for frame_times in frame_times_list]
        n_in_trial = [int(m.sum()) for m in masks]
        if not any(n_in_trial):
            return
        best = int(np.argmax(n_in_trial))
        indices = np.where(masks[best])[0]
        self.insert1({**key,
                      'video_file_idx':    int(vid_idxs[best]),
                      'trial_start_frame': int(indices[0]),
                      'trial_end_frame':   int(indices[-1]),
                      'trial_frame_times': frame_times_list[best][masks[best]] - trial_start})


def load_trial_thermal(key, pad_start=0.0, pad_end=0.0):
    """Temperature images of one trial of a thermal camera.

    key: restricts TrialVideo to one trial of one thermal camera (subject_id, session, trial, device).
    pad_start / pad_end: (s) extra time before / after the trial, within the same video file.
    Returns (frame_times (s, relative to trial start), celsius array (n, height, width)).
    """
    trial_start, trial_end = (experiment.SessionTrial & key).fetch1('trial_start_time', 'trial_end_time')
    trial_start, trial_end = float(trial_start), float(trial_end)
    file_key = (VideoFile & (TrialVideo & key)).fetch1('KEY')
    file_path = (VideoFile & file_key).fetch1('file_path').replace('\\', '/')
    frame_times = (VideoFileFrameTimes & file_key).fetch1('frame_times')
    raw_scale, raw_offset, frame_layout = (ThermalVideoFile & file_key).fetch1(
        'raw_scale', 'raw_offset', 'frame_layout')
    indices = np.where((frame_times >= trial_start - pad_start) & (frame_times <= trial_end + pad_end))[0]
    celsius = thermal.read_thermal_celsius(os.path.join(dj.config['path.raw_data'], file_path),
                                           frame_layout, raw_scale, raw_offset,
                                           start=indices[0], stop=indices[-1] + 1)
    return frame_times[indices] - trial_start, celsius
