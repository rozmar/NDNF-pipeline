"""Ingest everything videography-related, in dependency order, with one call.

    from ndnf_pipeline.ingest.ingest_videography import ingest_videography
    ingest_videography(dj)

Run it after ingest_behavior_sessions (which ingests the video files and their frame times):

  1. thermal cameras (aligned to the SessionTrial trials)
  2. videography.TrialVideo: which frames of which file belong to each trial
  3. pose tracking (videography_tracking), from the prediction files of tools/pose_predict.py:
     register new model folders, drop entries whose csv or trials changed, index the newly
     predicted files, and ingest the traces of the keypoints that pass the ingest rule

The pose predictions themselves (GPU, runs for days) are made separately by
tools/pose_predict.py; this only ingests whatever has been predicted so far.
"""
from ndnf_pipeline import videography, videography_tracking
from ndnf_pipeline.ingest.ingest_thermal import ingest_thermal_cameras


def ingest_videography(dj, thermal=True, pose=True, reserve_jobs=True):
    """Ingest thermal cameras, TrialVideo and pose tracking.

    thermal / pose: set False to skip that part.
    reserve_jobs: let several processes populate at the same time.
    """
    populate = dict(display_progress=True, reserve_jobs=reserve_jobs, suppress_errors=True)
    if thermal:
        ingest_thermal_cameras(dj)  # after the trials exist: thermal frames are aligned to SessionTrial
    videography.TrialVideo.populate(**populate)
    if pose:
        if reserve_jobs:
            # a populate that failed (e.g. the file share hiccuped) is recorded in the jobs table and
            # would be skipped by every later run; these entries come from files, so retry them
            clear_pose_errors()
        videography_tracking.PoseModel.register_all()
        # entries derived from a csv that was predicted again, or from trials that changed, are
        # deleted without asking: they are re-ingested from the files right below
        videography_tracking.PoseEstimation.delete_outdated(safemode=False)
        videography_tracking.PoseEstimation.populate(**populate)
        videography_tracking.PoseKeypoint.populate(**populate)


def clear_pose_errors():
    """Remove the error records of the pose tables from the schema's jobs table, so populate
    retries those files (an error that persists is recorded again, with its message)."""
    jobs = videography_tracking.schema.jobs
    tables = [videography_tracking.PoseEstimation.table_name, videography_tracking.PoseKeypoint.table_name]
    errors = jobs & 'status = "error"' & [{'table_name': t} for t in tables]
    if len(errors):
        print(f'retrying {len(errors)} pose entries that failed before')
        errors.delete_quick()
