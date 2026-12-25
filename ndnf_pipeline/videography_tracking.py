"""Keypoint tracking (Lightning Pose) of the behavior videos, stored per trial.

The predictions themselves are files written by tools/pose_predict.py (one csv per video
file and model state, all keypoints, every frame); they are the source of truth, and these
tables can be dropped and populated again from them at any time.

    PoseModel                one model state (name + version = checkpoint), registered from the
                             model_info.json of its prediction folder
      .Keypoint              all keypoints the model predicts
    PoseEstimation           one VideoFile tracked by one PoseModel: bookkeeping, no traces
      .KeypointQuality       per keypoint: fraction of confident frames, median likelihood
    PoseKeypoint             one keypoint of one tracked file - only keypoints that pass the
                             ingest rule of their view (model x rig x camera)
      .Trial                 x, y, likelihood over one TrialVideo trial (one value per frame
                             of TrialVideo.trial_frame_times)

Ingest rule (MIN_FRAC, KEYPOINT_MIN_FRAC, MIN_FILES below): a keypoint is ingested on a view
if it is confident (likelihood > LIKELIHOOD) in at least MIN_FRAC of the frames of that view's
indexed files, pooled. It is decided per view because what a camera can see is fixed by where
it is (the FrontCamera of Behavior_0 sees the left side of the face, that of Behavior_1 the
right side), while deciding per session would make the data depend on behavior. The rule is
evaluated whenever PoseKeypoint is populated and never deletes anything: loosen it and populate
adds what is missing; tighten it and nothing new is added (delete specific entries by hand).
view_quality() shows the pooled numbers the rule uses.

Usage
-----
    from ndnf_pipeline import videography_tracking as vt
    vt.PoseModel.register_all()           # every model folder under the prediction root
    vt.PoseEstimation.delete_outdated()   # files predicted again / trials changed since ingest
    vt.PoseEstimation.populate(display_progress=True, reserve_jobs=True, suppress_errors=True)
    vt.PoseKeypoint.populate(display_progress=True, reserve_jobs=True, suppress_errors=True)

    df = vt.load_trial_pose({'subject_id': 'M034', 'session': 3, 'trial': 36,
                             'device': 'FrontCamera'}, 'mightymouse_ndnf', min_likelihood=0.9)

Frames outside trials are only in the prediction files. Size: 12 bytes per keypoint per frame
(x, y, likelihood as float32), ~0.25 MB per 7 s trial and camera with 30 keypoints.
"""
import glob
import json
import os

import datajoint as dj
import numpy as np
import pandas as pd

from ndnf_pipeline import videography
from ndnf_pipeline.utils.pose_paths import output_stem, pose_root
from ndnf_pipeline.utils.pipeline_tools import get_schema_name

schema = dj.schema(get_schema_name('videography_tracking'), locals())

LIKELIHOOD = 0.9  # a frame counts as confident for a keypoint above this likelihood

# Ingest rule for PoseKeypoint: a keypoint is ingested on a view (model x rig x camera) if it is
# confident in at least MIN_FRAC of the frames of that view's indexed files, pooled; keypoints
# listed in KEYPOINT_MIN_FRAC use their own, lower threshold: the tongue is only out during
# licks, and the digits are often hidden behind the bar or the other paw, so they are rarely
# visible but informative when they are. A view needs MIN_FILES indexed files before the rule
# applies to it.
MIN_FRAC = 0.2
DIGITS = [f'd{i}_tip_{side}' for i in range(1, 5) for side in ('left', 'right')]
KEYPOINT_MIN_FRAC = {'tongue_tip': 0.05, **{d: 0.05 for d in DIGITS}}
MIN_FILES = 10


@schema
class PoseModel(dj.Manual):
    definition = """
    pose_model_name     : varchar(64)    # folder name under the prediction root
    pose_model_version  : varchar(128)   # model state: <checkpoint>_<sha1[:8]>
    ---
    pose_dir            : varchar(1000)  # folder holding this model state's predictions
    keypoint_names      : longblob       # all keypoints the model predicts, in model order
    checkpoint_sha1     : char(40)
    model_info          : longblob       # contents of model_info.json
    """

    class Keypoint(dj.Part):
        definition = """
        -> master
        keypoint_name   : varchar(64)
        ---
        keypoint_idx    : smallint       # position in the model's output (and prediction csv)
        """

    @classmethod
    def register(cls, pose_dir):
        """Register the model state whose predictions are in pose_dir."""
        pose_dir = os.path.abspath(os.path.expanduser(pose_dir))
        with open(os.path.join(pose_dir, 'model_info.json')) as f:
            info = json.load(f)
        names = list(info['keypoint_names'])
        key = {'pose_model_name': info['model_name'], 'pose_model_version': info['model_version']}
        if cls & key:
            return
        with cls.connection.transaction:
            cls.insert1({**key, 'pose_dir': pose_dir, 'keypoint_names': names,
                         'checkpoint_sha1': info['checkpoint_sha1'], 'model_info': info})
            cls.Keypoint.insert([{**key, 'keypoint_name': k, 'keypoint_idx': i}
                                 for i, k in enumerate(names)])

    @classmethod
    def register_all(cls, root=None):
        """Register every <root>/<model_name>/<model_version>/model_info.json not yet registered."""
        root = root or pose_root()
        for info in sorted(glob.glob(os.path.join(root, '*', '*', 'model_info.json'))):
            cls.register(os.path.dirname(info))


def _completed_sidecars(pose_dir):
    """Sidecars of the complete prediction files under pose_dir, each with its csv path."""
    sides = []
    for dirpath, _, files in os.walk(pose_dir):
        for name in files:
            if not name.endswith('.json') or name == 'model_info.json':
                continue
            try:
                with open(os.path.join(dirpath, name)) as f:
                    side = json.load(f)
            except (OSError, ValueError):
                continue
            if side.get('status') == 'complete':
                side['csv_path'] = os.path.join(dirpath, name[:-5] + '.csv')
                sides.append(side)
    return sides


def _read_predictions(csv_path, every_nth=1):
    """Prediction csv as a DataFrame with (keypoint, coord) columns; every_nth frame only if > 1."""
    skip = (lambda i: i > 3 and i % every_nth) if every_nth > 1 else None
    df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0, skiprows=skip)
    df.columns = df.columns.droplevel(0)  # scorer
    return df


def _file_trials(key):
    """TrialVideo rows (trial, first and last frame) whose frames are in the video file `key`."""
    rec = {k: key[k] for k in ('subject_id', 'session', 'rig', 'device')}
    return (videography.TrialVideo & rec & {'video_file_idx': key['video_file_idx']}).fetch(
        'trial', 'trial_start_frame', 'trial_end_frame', as_dict=True, order_by='trial')


@schema
class PoseEstimation(dj.Imported):
    """One video file tracked by one model: bookkeeping and per-keypoint quality, no traces."""
    definition = """
    -> videography.VideoFile
    -> PoseModel
    ---
    pose_file         : varchar(1000)  # prediction csv, relative to PoseModel.pose_dir
    pose_file_mtime   : double         # (unix time) of the csv when ingested
    n_frames_pred     : int            # rows in the csv; missing last frames are NaN
    n_trials          : smallint       # TrialVideo trials in this file when ingested
    pose_time = CURRENT_TIMESTAMP : timestamp
    """

    class KeypointQuality(dj.Part):
        definition = """
        -> master
        -> PoseModel.Keypoint
        ---
        frac_confident    : float      # fraction of the file's frames with likelihood > LIKELIHOOD
        median_likelihood : float
        """

    @property
    def key_source(self):
        """Video files with a complete prediction of a registered model, once TrialVideo exists."""
        # matched by the raw path of the video, not by the session number in the sidecar: session
        # numbers are assigned at ingest and can differ after the database is repopulated
        files = {}
        for row in videography.VideoFile.proj('file_path').fetch(as_dict=True):
            files.setdefault(row.pop('file_path').replace('\\', '/'), []).append(row)
        keys = []
        for model in PoseModel.fetch('KEY', 'pose_dir', as_dict=True):
            pose_dir = model.pop('pose_dir')
            keys += [{**video, **model} for s in _completed_sidecars(pose_dir)
                     for video in files.get(s['file_path'].replace('\\', '/'), [])]
        if not keys:
            return (videography.VideoFile * PoseModel).proj() & 'FALSE'
        with_trials = videography.VideoFile & (videography.VideoRecording & videography.TrialVideo)
        return (with_trials * PoseModel).proj() & keys

    def make(self, key):
        pose_dir = (PoseModel & key).fetch1('pose_dir')
        names = (PoseModel.Keypoint & key).fetch('keypoint_name', order_by='keypoint_idx')
        csv_path = output_stem(pose_dir, (videography.VideoFile & key).fetch1('file_path')) + '.csv'
        mtime = os.path.getmtime(csv_path)
        df = _cached_predictions(csv_path, mtime)
        quality = []
        for kp in names:
            lik = df[(kp, 'likelihood')].to_numpy(dtype=np.float32)
            quality.append({**key, 'keypoint_name': kp, 'frac_confident': float((lik > LIKELIHOOD).mean()),
                            'median_likelihood': float(np.median(lik))})
        self.insert1({**key, 'pose_file': os.path.relpath(csv_path, pose_dir), 'pose_file_mtime': mtime,
                      'n_frames_pred': len(df), 'n_trials': len(_file_trials(key))})
        self.KeypointQuality.insert(quality)

    @classmethod
    def outdated(cls, restriction=None):
        """Entries whose prediction csv changed or disappeared, or whose file now has a different
        number of TrialVideo trials, since they were ingested."""
        query = (cls * PoseModel.proj('pose_dir')) & (restriction or {})
        stale = []
        for row in query.fetch('KEY', 'pose_dir', 'pose_file', 'pose_file_mtime', 'n_trials', as_dict=True):
            key = {k: row[k] for k in cls.primary_key}
            path = os.path.join(row['pose_dir'], row['pose_file'])
            if (not os.path.isfile(path) or os.path.getmtime(path) != row['pose_file_mtime']
                    or len(_file_trials(key)) != row['n_trials']):
                stale.append(key)
        return cls & stale if stale else cls & 'FALSE'

    @classmethod
    def delete_outdated(cls, restriction=None, safemode=True):
        """Delete outdated entries (and their PoseKeypoint traces), so populate ingests them again."""
        stale = cls.outdated(restriction)
        if len(stale):
            stale.delete(safemode=safemode)


def view_quality(restriction=None):
    """Per model x rig x camera x keypoint: number of indexed files and the fraction of confident
    frames pooled over them (from PoseEstimation.KeypointQuality)."""
    q = (PoseEstimation.KeypointQuality * PoseEstimation.proj('n_frames_pred')) & (restriction or {})
    return dj.U('pose_model_name', 'pose_model_version', 'rig', 'device', 'keypoint_name').aggr(
        q, n_files='count(*)', frac_confident='sum(frac_confident * n_frames_pred) / sum(n_frames_pred)')


def eligible_keypoints(min_frac=None, keypoint_min_frac=None, min_files=None):
    """The (model, rig, camera, keypoint) combinations that pass the ingest rule."""
    min_frac = MIN_FRAC if min_frac is None else min_frac
    keypoint_min_frac = KEYPOINT_MIN_FRAC if keypoint_min_frac is None else keypoint_min_frac
    min_files = MIN_FILES if min_files is None else min_files
    threshold = ' '.join(f"WHEN '{k}' THEN {float(v)}" for k, v in keypoint_min_frac.items())
    threshold = f'CASE keypoint_name {threshold} ELSE {float(min_frac)} END' if threshold else str(float(min_frac))
    return view_quality() & f'n_files >= {int(min_files)}' & f'frac_confident >= {threshold}'


_CACHE = {}


def _cached_predictions(csv_path, mtime):
    """The last prediction csv read, kept in memory: populate goes through the keypoints of a
    file one after another, so each file is parsed once."""
    if _CACHE.get('key') != (csv_path, mtime):
        _CACHE.clear()
        _CACHE.update(key=(csv_path, mtime), df=_read_predictions(csv_path))
    return _CACHE['df']


@schema
class PoseKeypoint(dj.Imported):
    """One keypoint of one tracked video file, cut into the file's trials.

    Only keypoints that pass the ingest rule of their view are populated (see key_source);
    changing the rule never deletes anything: loosening it lets populate add what is missing,
    tightening it only stops new ones. Specific entries can always be deleted or populated
    by restriction, e.g. PoseKeypoint.populate({'keypoint_name': 'tongue_tip'}).
    """
    definition = """
    -> PoseEstimation
    -> PoseModel.Keypoint
    """

    class Trial(dj.Part):
        definition = """
        -> master
        -> videography.TrialVideo
        ---
        x                 : longblob   # (px) float32, one value per frame of TrialVideo.trial_frame_times
        y                 : longblob   # (px) float32
        likelihood        : longblob   # float32, 0-1
        median_likelihood : float      # over the trial
        """

    @property
    def key_source(self):
        return (PoseEstimation * PoseModel.Keypoint).proj() & eligible_keypoints().proj()

    def make(self, key):
        pose_dir = (PoseModel & key).fetch1('pose_dir')
        pose_file, mtime = (PoseEstimation & key).fetch1('pose_file', 'pose_file_mtime')
        df = _cached_predictions(os.path.join(pose_dir, pose_file), mtime)
        kp, n_pred = key['keypoint_name'], len(df)
        values = {c: df[(kp, c)].to_numpy(dtype=np.float32) for c in ('x', 'y', 'likelihood')}

        def segment(v, first, last):
            out = np.full(last - first + 1, np.nan, dtype=np.float32)
            stop = min(last + 1, n_pred)
            if stop > first:
                out[:stop - first] = v[first:stop]
            return out

        rows = []
        for t in _file_trials(key):
            first, last = int(t['trial_start_frame']), int(t['trial_end_frame'])
            seg = {c: segment(values[c], first, last) for c in values}
            lik = seg['likelihood']
            rows.append({**key, 'trial': t['trial'], **seg,
                         'median_likelihood': float(np.nanmedian(lik)) if np.isfinite(lik).any() else np.nan})
        self.insert1(key)
        self.Trial.insert(rows)


def latest_version(pose_model_name):
    """The most recently registered version of a model (by checkpoint time)."""
    rows = (PoseModel & {'pose_model_name': pose_model_name}).fetch('pose_model_version', 'model_info', as_dict=True)
    if not rows:
        raise ValueError(f'no PoseModel named {pose_model_name}')
    return max(rows, key=lambda r: r['model_info'].get('checkpoint_mtime', ''))['pose_model_version']


def load_trial_pose(key, pose_model_name, pose_model_version=None, keypoints=None, min_likelihood=None):
    """Pose of one trial of one camera, as a DataFrame indexed by time from trial start.

    key: restricts TrialVideo to one trial of one camera (subject_id, session, trial, device).
    pose_model_version: default the latest registered version of pose_model_name.
    keypoints: subset of the ingested keypoints (default all).
    min_likelihood: if given, x and y of frames with a lower likelihood are set to NaN.
    Columns: (keypoint, 'x' | 'y' | 'likelihood').
    """
    version = pose_model_version or latest_version(pose_model_name)
    model = {'pose_model_name': pose_model_name, 'pose_model_version': version}
    tv_key, times = (videography.TrialVideo & key).fetch1('KEY', 'trial_frame_times')
    query = PoseKeypoint.Trial & tv_key & model
    if keypoints:
        query = query & [{'keypoint_name': k} for k in keypoints]
    rows = query.fetch('keypoint_name', 'x', 'y', 'likelihood', as_dict=True)
    if not rows:
        raise ValueError(f'no pose for {tv_key} with {model}')
    data = {}
    for r in rows:
        x, y, lik = r['x'].copy(), r['y'].copy(), r['likelihood']
        if min_likelihood is not None:
            low = ~(lik >= min_likelihood)
            x[low], y[low] = np.nan, np.nan
        data.update({(r['keypoint_name'], 'x'): x, (r['keypoint_name'], 'y'): y,
                     (r['keypoint_name'], 'likelihood'): lik})
    df = pd.DataFrame(data, index=pd.Index(times, name='time'))
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=['keypoint', 'coord'])
    return df
