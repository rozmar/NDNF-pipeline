"""Where pose predictions live: shared by tools/pose_predict.py (writes them) and
ndnf_pipeline.videography_tracking (ingests them). No database access."""
import os

import datajoint as dj

VIDEO_KEY = ('subject_id', 'session', 'rig', 'device', 'video_file_idx')
POSE_FOLDER = 'LightningPose'  # under dj.config['path.processed_data']


def pose_root():
    """Root folder of all pose predictions: <dj.config['path.processed_data']>/LightningPose."""
    processed = dj.config.get('path.processed_data')
    if not processed:
        raise KeyError("dj.config has no 'path.processed_data': add the root folder of processed "
                       "data to your DataJoint config file, e.g. \"path.processed_data\": "
                       "\"/mnt/cs16/ProcessedData/\"")
    return os.path.join(os.path.expanduser(processed), POSE_FOLDER)


def output_stem(version_dir, file_path):
    """Output path without extension: the raw path of the video under the version folder."""
    rel = os.path.splitext(file_path.replace('\\', '/'))[0]
    return os.path.join(version_dir, rel)
