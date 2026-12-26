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

The tables are populated with as many processes as "populate.processes" in the DataJoint config
file of the machine (see ndnf_pipeline.utils.parallel).
"""
from ndnf_pipeline import videography, videography_tracking
from ndnf_pipeline.ingest.ingest_thermal import ingest_thermal_cameras
from ndnf_pipeline.utils.parallel import clear_unfinished_jobs, populate


def ingest_videography(dj, thermal=True, pose=True, reserve_jobs=True):
    """Ingest thermal cameras, TrialVideo and pose tracking.

    thermal / pose: set False to skip that part.
    reserve_jobs: let several processes populate at the same time.
    """
    if thermal:
        ingest_thermal_cameras(dj)  # after the trials exist: thermal frames are aligned to SessionTrial
    # a populate that failed (e.g. the file share hiccuped) or was stopped stays in the jobs table and
    # would be skipped by every later run; everything here comes from files, so retry
    if reserve_jobs:
        clear_unfinished_jobs(videography.schema, [videography.TrialVideo])
    populate(videography.TrialVideo, reserve_jobs=reserve_jobs)
    if pose:
        if reserve_jobs:
            clear_unfinished_jobs(videography_tracking.schema, [videography_tracking.PoseEstimation,
                                                                videography_tracking.PoseKeypoint])
        videography_tracking.PoseModel.register_all()
        # entries derived from a csv that was predicted again, or from trials that changed, are
        # deleted without asking: they are re-ingested from the files right below
        videography_tracking.PoseEstimation.delete_outdated(safemode=False)
        populate(videography_tracking.PoseEstimation, reserve_jobs=reserve_jobs)
        # all keypoints of a file by the same process, so each file is read once
        populate(videography_tracking.PoseKeypoint, reserve_jobs=reserve_jobs,
                 group_by=videography_tracking.PoseEstimation.primary_key)
