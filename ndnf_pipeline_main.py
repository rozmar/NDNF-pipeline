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
ogr_answers = run_check(dj.config['path.metadata'], dj.config.get('ogr.token'))
#%% 3: ingest metadata, behavior sessions
from ndnf_pipeline.ingest.ingest_metadata import ingest_metadata
from ndnf_pipeline.ingest.ingest_behavior import ingest_behavior_sessions
from ndnf_pipeline.ingest.ingest_videography import ingest_videography
from ndnf_pipeline import behavior_analysis,videography
#%%
ingest_metadata(dj, ogr_answers)
ingest_behavior_sessions(dj)
ingest_videography(dj)  # thermal cameras, TrialVideo, pose tracking (whatever is predicted so far)
#%%
behavior_analysis.BlockStatistics.populate(display_progress=True, suppress_errors=True)
behavior_analysis.TrialSaturationTimes.populate(display_progress=True, suppress_errors=True)
behavior_analysis.TrialTouchTimes.populate(display_progress=True, suppress_errors=True)
behavior_analysis.TrialTiming.populate(display_progress=True, suppress_errors=True)
behavior_analysis.BlockTiming.populate(display_progress=True, suppress_errors=True)
