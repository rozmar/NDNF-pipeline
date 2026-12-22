"""Ingest everything videography-related, in dependency order, with one call.

    from ndnf_pipeline.ingest.ingest_videography import ingest_videography
    ingest_videography(dj)

Run it after ingest_behavior_sessions (which ingests the video files and their frame times):

  1. thermal cameras (aligned to the SessionTrial trials)
  2. videography.TrialVideo: which frames of which file belong to each trial
  3. pose tracking (videography_tracking), from the prediction files of pose_predict:
     register new model folders, drop entries whose csv or trials changed, index the newly
     predicted files, and ingest the traces of the keypoints that pass the ingest rule

The pose predictions themselves (GPU, runs for days) are made separately by
ndnf_pipeline.pose_predict; this only ingests whatever has been predicted so far.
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
        videography_tracking.PoseModel.register_all()
        # entries derived from a csv that was predicted again, or from trials that changed, are
        # deleted without asking: they are re-ingested from the files right below
        videography_tracking.PoseEstimation.delete_outdated(safemode=False)
        videography_tracking.PoseEstimation.populate(**populate)
        videography_tracking.PoseKeypoint.populate(**populate)
