"""Bring only the water restriction log or only the environment sensors up to date, without the rest
of the nightly run (ndnf_pipeline_main.py) - behind the Refresh / Reload data buttons of the GUIs.

    refresh('water_restriction', dj)   # or 'environment'

download() needs no database connection, so it can run on another thread; ingest() uses the shared
one. Neither raises: what went wrong is returned as a list of messages, so the caller can still show
what is in the database (e.g. without internet, or on a computer without the metadata folder). Neither
hangs on an unreachable folder or on Google: see timeouts.py.
"""
import threading
import traceback

from ..utils.google_notebook import update_metadata
from ..utils.timeouts import call_with_timeout, reachable

DOWNLOAD_TIMEOUT_S = 30   # for the whole download, including the login and the retries
# what to download for each kind: spreadsheet -> tabs. The hourly sensor readings are not on Google
# Drive: they are written directly into <path.metadata>/environment_sensors, and only ingested here.
SOURCES = {
    # the WR epochs (start / end dates and weights) are columns of the Surgeries tab
    'water_restriction': ('NDNF procedures', ['Surgeries', 'Water Restriction']),
    'environment': ('NDNF sensor locations', ['Sheet1']),
    # only to check the sheets for errors (download() only)
    'procedures': ('NDNF procedures', None),
}
_download_lock = threading.Lock()   # the web GUI serves several users from one process


def _missing_setup(config):
    """Why the metadata cannot be downloaded on this computer, or None if it can."""
    folder, credentials = config.get('path.metadata'), config.get('path.google_creds_json')
    if not reachable(folder):
        return (f'The metadata folder ({folder or "path.metadata is not set"}) is not reachable from this computer, '
                'so nothing was updated: showing what is already in the database.')
    if not reachable(credentials):
        return (f'No Google Drive credentials on this computer ({credentials or "path.google_creds_json is not set"}), '
                'so nothing was downloaded: using the metadata files as they were last synced.')
    return None


def download(kind, config):
    """Update the metadata csv files of this kind from Google Drive; returns a list of problems."""
    spreadsheet, tabs = SOURCES[kind]
    try:
        missing = _missing_setup(config)
        if missing:
            return [missing]

        def update():
            with _download_lock:
                update_metadata(spreadsheet, config['path.metadata'], config['path.google_creds_json'],
                                sheets=tabs, max_retries=2, timeout=20)

        call_with_timeout(update, DOWNLOAD_TIMEOUT_S, 'the download')
    except Exception as exc:
        traceback.print_exception(exc)
        return [f"Downloading '{spreadsheet}' from Google Drive failed: {type(exc).__name__}: {exc}"]
    return []


def ingest(kind, dj):
    """Ingest the metadata csv files of this kind into DataJoint; returns a list of problems.
    Without the metadata folder there is nothing to do (download() reports that)."""
    if not reachable(dj.config.get('path.metadata')):
        return []
    try:
        from .ingest_metadata import ingest_environment, ingest_water_restriction   # needs a connection
        return {'water_restriction': ingest_water_restriction,
                'environment': ingest_environment}[kind](dj) or []
    except Exception as exc:
        traceback.print_exception(exc)
        return [f'Ingesting the metadata into DataJoint failed: {type(exc).__name__}: {exc}']


def refresh(kind, dj):
    """download() + ingest(); returns a list of problems."""
    return download(kind, dj.config) + ingest(kind, dj)
