# this script downloads metadata, ingests data
#%% 1: connect to datajoint, with this machine's config file (asked for on the first run and
#    remembered in local_config.json; to change it: python -m ndnf_pipeline.utils.local_config)
from ndnf_pipeline.utils.local_config import connect
dj = connect()
#%% 2: update metadata from google drive
from ndnf_pipeline.utils.google_notebook import update_metadata
for metadata_spreadsheet in dj.config['metadata.spreadsheet_names']:
    update_metadata(metadata_spreadsheet, 
                    dj.config['path.metadata'], 
                    dj.config['path.google_creds_json'])
# check the metadata sheets for logging errors: printed as warnings, and written to
# metadata_check/metadata_errors.html - fix them in the google sheets
from ndnf_pipeline.utils.metadata_check import run_check
ogr_answers = run_check(dj.config)
#%% 3: ingest metadata, behavior sessions
from ndnf_pipeline.ingest.ingest_metadata import ingest_metadata
from ndnf_pipeline.ingest.ingest_behavior import ingest_behavior_sessions, populate_behavior_analysis
from ndnf_pipeline.ingest.ingest_videography import ingest_videography
from ndnf_pipeline import behavior_analysis,videography
from ndnf_pipeline.utils.parallel import populate  # with "populate.processes" (DataJoint config file) processes
#%%
ingest_metadata(dj, ogr_answers)
ingest_behavior_sessions(dj)
ingest_videography(dj)  # thermal cameras, TrialVideo, pose tracking (whatever is predicted so far)
#%%
# every behavior_analysis table, upstream first; TrialSubmovements and BlockStatisticsTouch are
# populated by hand for now (see tools/lightning_pose_export.py)
populate_behavior_analysis()#exclude=('TrialSubmovements', 'BlockStatisticsTouch'))
