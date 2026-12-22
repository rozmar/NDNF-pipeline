"""Run a Lightning Pose model on the behavior videos listed in DataJoint, newest session first.

This module only READS DataJoint (to find the videos); the predictions are written as files.
`ndnf_pipeline.videography_tracking` ingests those files (cut into trials) into DataJoint, so the database can be
(re)populated from them at any time.

Where the predictions go
------------------------
    <pose_root>/<model_name>/<model_version>/
        model_info.json            what produced these files (model dir, checkpoint, sha1,
                                   keypoints, Lightning Pose version, ...)
        config.yaml                the model's config, as it was when predicting
        <raw path of the video without extension>.csv    LP predictions, one row per frame
        <raw path of the video without extension>.json   sidecar: status, frame counts, timing

`model_version` names the state of the model: the checkpoint file and the first 8 characters
of its sha1 (e.g. ``epoch-299-step-1200-best_1a2b3c4d``). If the model is trained further, its
checkpoint changes and the new predictions go to a new version folder; old ones are kept.

`pose_root` is ``dj.config['path.pose_data']`` if set, else ``ProcessedData/LightningPose``
next to ``dj.config['path.raw_data']`` (i.e. /mnt/cs16/ProcessedData/LightningPose).

Order: sessions sorted by date, newest first, across all subjects; within a session every
requested camera and file. Files that already have a complete prediction for this model
version are skipped, so the run can be stopped and restarted at any time. A ``.lock`` file
next to the output marks a file being predicted, so several GPUs / machines can share the work.

Usage (pipeline environment; Lightning Pose itself runs from its own conda environment)
--------------------------------------------------------------------------------------
    python -m ndnf_pipeline.pose_predict \
        --dj-config /home/rozsam/Secrets/dj_local_conf_NDNF_behavior_HUN-REN_cloud.json \
        --model-dir ~/LPProjects/test_marton_mm/models/mightymouse_ndnf

    # or from Python, after dj.conn():
    from ndnf_pipeline.pose_predict import predict_sessions
    predict_sessions('~/LPProjects/test_marton_mm/models/mightymouse_ndnf', max_files=2)

Speed: about 100 frames/s on an A10 for a ViT-B model at bf16 (the GPU is the limit).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import datajoint as dj
import yaml

DEFAULT_LITPOSE = os.path.expanduser('~/miniforge3/envs/litpose/bin/litpose')
DEFAULT_DEVICES = ('FrontCamera', 'SideCamera')
DEFAULT_RESTRICTION = 'subject_id not like "human%%"'
FRAME_TOLERANCE = 2  # allowed difference between predicted rows and VideoFile.n_frames
VIDEO_KEY = ('subject_id', 'session', 'rig', 'device', 'video_file_idx')


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def pose_root():
    """Root folder of all pose predictions."""
    root = dj.config.get('path.pose_data')
    if root:
        return os.path.expanduser(root)
    raw = dj.config['path.raw_data'].rstrip('/\\')
    return os.path.join(os.path.dirname(raw), 'ProcessedData', 'LightningPose')


def raw_video_path(file_path):
    """Absolute path of a VideoFile.file_path (Windows separators and case tolerated)."""
    from ndnf_pipeline.plot.videography_plots import _resolve_case_insensitive
    return _resolve_case_insensitive(dj.config['path.raw_data'], file_path.replace('\\', '/'))


def output_stem(version_dir, file_path):
    """Output path without extension: the raw path of the video under the version folder."""
    rel = os.path.splitext(file_path.replace('\\', '/'))[0]
    return os.path.join(version_dir, rel)


# ---------------------------------------------------------------------------
# Model identity
# ---------------------------------------------------------------------------

def resolve_checkpoint(model_dir):
    """The weights `litpose predict` will use for model_dir (same rule as Lightning Pose):
    model.safetensors if present, else the latest tb_logs/*/version_N, its *-best.ckpt (else
    the highest step)."""
    model_dir = Path(model_dir)
    if (model_dir / 'model.safetensors').is_file():
        return model_dir / 'model.safetensors'
    ckpts = list(model_dir.glob('tb_logs/*/version_*/checkpoints/*.ckpt'))
    if not ckpts:
        raise FileNotFoundError(f'no model.safetensors or tb_logs/*/version_*/checkpoints/*.ckpt in {model_dir}')

    def version(p):
        return int(p.parent.parent.name.split('_')[-1])

    latest = max(version(p) for p in ckpts)
    ckpts = [p for p in ckpts if version(p) == latest]
    best = [p for p in ckpts if p.stem.endswith('-best')] or ckpts

    def step(p):
        m = re.search(r'step=(\d+)', p.name)
        return int(m.group(1)) if m else -1

    return max(best, key=step)


def sha1_of(path, chunk=1 << 22):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def litpose_version(litpose_bin):
    python = os.path.join(os.path.dirname(litpose_bin), 'python')
    try:
        out = subprocess.run([python, '-c', 'import lightning_pose; print(lightning_pose.__version__)'],
                             capture_output=True, text=True, timeout=120)
        return out.stdout.strip() or None
    except Exception:
        return None


def model_identity(model_dir, model_name=None, litpose_bin=DEFAULT_LITPOSE):
    """Name, version and description of the model state in model_dir."""
    model_dir = Path(os.path.expanduser(model_dir)).resolve()
    ckpt = resolve_checkpoint(model_dir)
    sha1 = sha1_of(ckpt)
    stem = ckpt.stem.replace('=', '-')
    with open(model_dir / 'config.yaml') as f:
        cfg = yaml.safe_load(f)
    return {
        'model_name': model_name or model_dir.name,
        'model_version': f'{stem}_{sha1[:8]}',
        'model_dir': str(model_dir),
        'checkpoint': str(ckpt),
        'checkpoint_sha1': sha1,
        'checkpoint_mtime': datetime.fromtimestamp(ckpt.stat().st_mtime).isoformat(),
        'keypoint_names': list(cfg['data']['keypoint_names']),
        'backbone': cfg['model'].get('backbone'),
        'image_resize_dims': cfg['data'].get('image_resize_dims'),
        'lightning_pose_version': litpose_version(litpose_bin),
        'created': datetime.now().isoformat(),
    }


def prepare_version_dir(identity, root=None):
    """Create <root>/<model_name>/<model_version>/ with model_info.json and config.yaml."""
    version_dir = os.path.join(root or pose_root(), identity['model_name'], identity['model_version'])
    os.makedirs(version_dir, exist_ok=True)
    info_path = os.path.join(version_dir, 'model_info.json')
    if os.path.isfile(info_path):
        with open(info_path) as f:
            old = json.load(f)
        if old['checkpoint_sha1'] != identity['checkpoint_sha1']:
            raise RuntimeError(f'{info_path} belongs to another checkpoint')
    else:
        with open(info_path, 'w') as f:
            json.dump(identity, f, indent=1)
        shutil.copy(os.path.join(identity['model_dir'], 'config.yaml'),
                    os.path.join(version_dir, 'config.yaml'))
    return version_dir


# ---------------------------------------------------------------------------
# Work list
# ---------------------------------------------------------------------------

def video_files(devices=DEFAULT_DEVICES, restriction=DEFAULT_RESTRICTION):
    """VideoFile rows of the requested cameras, newest session first (list of dicts)."""
    from ndnf_pipeline import experiment, videography
    query = (videography.VideoFile * experiment.Session.proj('session_date', 'session_time')
             & [{'device': d} for d in devices])
    if restriction is not None:
        query = query & restriction
    rows = query.fetch(as_dict=True)
    order = {d: i for i, d in enumerate(devices)}
    rows.sort(key=lambda r: (str(r['session_date']), str(r['session_time'])), reverse=True)
    # stable sort keeps the date order; group the files of a session together
    seen, sessions = {}, []
    for r in rows:
        s = (r['subject_id'], r['session'])
        if s not in seen:
            seen[s] = []
            sessions.append(s)
        seen[s].append(r)
    out = []
    for s in sessions:
        out += sorted(seen[s], key=lambda r: (order.get(r['device'], 99), r['video_file_idx']))
    return out


def read_sidecar(stem):
    """The sidecar of a prediction, or None if there is none (or it records no status)."""
    try:
        with open(stem + '.json') as f:
            side = json.load(f)
    except (OSError, ValueError):
        return None
    return side if side.get('status') else None


# ---------------------------------------------------------------------------
# Locking (several workers may share the work list)
# ---------------------------------------------------------------------------

def acquire_lock(stem, stale_hours):
    lock = stem + '.lock'
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) > stale_hours * 3600:
        os.remove(lock)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    with os.fdopen(fd, 'w') as f:
        f.write(f'{socket.gethostname()} pid {os.getpid()} {datetime.now().isoformat()}\n')
    return lock


# ---------------------------------------------------------------------------
# Prediction of one file
# ---------------------------------------------------------------------------

def litpose_env():
    """Environment for the litpose subprocess. A Jupyter / VS Code interactive session sets
    MPLBACKEND to its inline backend, which the litpose environment does not have (matplotlib
    then fails on import), so plotting is set to the non-interactive Agg backend."""
    env = dict(os.environ)
    env['MPLBACKEND'] = 'Agg'
    return env


def count_csv_rows(csv_path):
    with open(csv_path) as f:
        return sum(1 for _ in f) - 3  # scorer / bodyparts / coords header rows


def predict_file(row, identity, version_dir, litpose_bin=DEFAULT_LITPOSE, precision='bf16',
                 batch_size=16, tmp_root=None, stale_hours=12.0, retry_failed=False):
    """Predict one VideoFile row. Returns the status written to the sidecar, or a skip reason."""
    stem = output_stem(version_dir, row['file_path'])
    side = read_sidecar(stem)
    if side and (side['status'] == 'complete' or (side['status'] != 'complete' and not retry_failed)):
        return f'skip ({side["status"]})'
    lock = acquire_lock(stem, stale_hours)
    if lock is None:
        return 'skip (locked)'

    video = raw_video_path(row['file_path'])
    key = {k: row[k] for k in VIDEO_KEY}
    info = {**key, 'file_path': row['file_path'], 'video': video, 'csv': os.path.basename(stem) + '.csv',
            'model_name': identity['model_name'], 'model_version': identity['model_version'],
            'n_frames_db': row.get('n_frames'), 'host': socket.gethostname(),
            'precision': precision, 'started': datetime.now().isoformat()}
    tmp = tempfile.mkdtemp(prefix='pose_', dir=tmp_root)
    t0 = time.time()
    try:
        if not os.path.isfile(video):
            raise FileNotFoundError(video)
        # LP accepts .mp4 names only; OpenCV reads the .mkv behind the link (no copy, verified to
        # give identical predictions to a remuxed .mp4)
        name = f'{row["subject_id"]}_s{row["session"]}_{row["device"]}_{row["video_file_idx"]}'
        link = os.path.join(tmp, name + '.mp4')
        os.symlink(video, link)
        cmd = [litpose_bin, 'predict', identity['model_dir'], link, '--output-dir', os.path.join(tmp, 'out'),
               '--skip_viz', '--reader', 'opencv', '--precision', precision, '--batch_size', str(batch_size)]
        with open(os.path.join(tmp, 'predict.log'), 'w') as log:
            ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=litpose_env()).returncode
        pred = os.path.join(tmp, 'out', 'video_preds', name + '.csv')
        if ret != 0 or not os.path.isfile(pred):
            with open(os.path.join(tmp, 'predict.log')) as f:
                tail = f.read()[-3000:]
            raise RuntimeError(f'litpose predict exit {ret}\n{tail}')

        n_pred = count_csv_rows(pred)
        info['n_frames_pred'] = n_pred
        n_db = row.get('n_frames')
        ok = n_db is None or abs(n_pred - n_db) <= FRAME_TOLERANCE
        shutil.copy(pred, stem + '.csv.part')
        os.replace(stem + '.csv.part', stem + '.csv')
        norm = pred.replace('.csv', '_temporal_norm.csv')
        if os.path.isfile(norm):
            shutil.copy(norm, stem + '_temporal_norm.csv')
        info['status'] = 'complete' if ok else 'failed_frame_count'
    except Exception as e:  # recorded in the sidecar; the run goes on with the next file
        info['status'] = 'failed'
        info['error'] = f'{type(e).__name__}: {e}'
    finally:
        # interrupted (Ctrl+C, kill): no status, so write no sidecar and the file is predicted
        # again on the next run
        if 'status' in info:
            info['seconds'] = round(time.time() - t0, 1)
            info['finished'] = datetime.now().isoformat()
            # written to a temporary name and renamed: a reader never sees a half-written sidecar
            with open(stem + '.json.part', 'w') as f:
                json.dump(info, f, indent=1, default=str)
            os.replace(stem + '.json.part', stem + '.json')
        shutil.rmtree(tmp, ignore_errors=True)
        os.remove(lock)
    return info['status']


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def predict_sessions(model_dir, model_name=None, devices=DEFAULT_DEVICES, restriction=DEFAULT_RESTRICTION,
                     root=None, litpose_bin=DEFAULT_LITPOSE, precision='bf16', batch_size=16,
                     max_files=None, max_hours=None, tmp_root=None, retry_failed=False, dry_run=False):
    """Predict all matching video files that have no complete prediction for this model state.

    model_dir: Lightning Pose model directory (config.yaml + tb_logs checkpoint, or
        model.safetensors). model_name: folder name for it (default: the directory name).
    devices: cameras (lab.Device names). restriction: DataJoint restriction on VideoFile *
        Session (default: no human subjects), e.g. {'subject_id': 'M034'}.
    max_files / max_hours: stop after this many predicted files / this much time.
    retry_failed: predict again files whose sidecar says failed.
    dry_run: only report what would be predicted.
    """
    identity = model_identity(model_dir, model_name, litpose_bin)
    rows = video_files(devices, restriction)
    version_dir = os.path.join(root or pose_root(), identity['model_name'], identity['model_version'])
    todo = []
    for r in rows:
        side = read_sidecar(output_stem(version_dir, r['file_path']))
        if not side or (side['status'] != 'complete' and retry_failed):
            todo.append(r)
    n_frames = sum(r['n_frames'] or 0 for r in todo)
    print(f'{identity["model_name"]} / {identity["model_version"]}\n  -> {version_dir}\n'
          f'{len(rows)} video files, {len(todo)} to predict ({n_frames / 1e6:.1f} M frames, '
          f'~{n_frames / 100 / 3600:.0f} h at 100 frames/s)')
    if dry_run:
        for r in todo[:20]:
            print('  ', r['session_date'], r['subject_id'], r['session'], r['device'], r['video_file_idx'], r['n_frames'])
        return todo
    prepare_version_dir(identity, root)

    t_start, done = time.time(), 0
    for r in todo:
        if max_files is not None and done >= max_files:
            break
        if max_hours is not None and time.time() - t_start > max_hours * 3600:
            break
        status = predict_file(r, identity, version_dir, litpose_bin, precision, batch_size,
                              tmp_root=tmp_root, retry_failed=retry_failed)
        if status.startswith('skip'):
            continue
        done += 1
        print(f'[{datetime.now():%m-%d %H:%M}] {r["session_date"]} {r["subject_id"]} s{r["session"]} '
              f'{r["device"]} #{r["video_file_idx"]} ({r["n_frames"]} frames): {status}', flush=True)
    print(f'done: {done} files in {(time.time() - t_start) / 3600:.2f} h')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dj-config', required=True, help='DataJoint config json')
    ap.add_argument('--model-dir', required=True, help='Lightning Pose model directory')
    ap.add_argument('--model-name', help='name of the model folder (default: model dir name)')
    ap.add_argument('--devices', nargs='+', default=list(DEFAULT_DEVICES))
    ap.add_argument('--subjects', nargs='+', help='only these subject_ids')
    ap.add_argument('--root', help='pose root folder (default: dj.config path.pose_data or /mnt/cs16/ProcessedData/LightningPose)')
    ap.add_argument('--litpose', default=DEFAULT_LITPOSE, help='litpose executable')
    ap.add_argument('--precision', default='bf16', choices=['bf16', 'fp16', 'fp32'])
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--max-files', type=int)
    ap.add_argument('--max-hours', type=float)
    ap.add_argument('--tmp-root', help='local folder for temporary files (default: system tmp)')
    ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    dj.config.load(args.dj_config)
    dj.conn()
    restriction = DEFAULT_RESTRICTION
    if args.subjects:
        restriction = [{'subject_id': s} for s in args.subjects]
    predict_sessions(args.model_dir, args.model_name, args.devices, restriction, args.root,
                     args.litpose, args.precision, args.batch_size, args.max_files, args.max_hours,
                     args.tmp_root, args.retry_failed, args.dry_run)


if __name__ == '__main__':
    sys.exit(main())
