"""Bring only the water restriction log or only the environment sensors up to date, without the rest
of the nightly run (ndnf_pipeline_main.py) - behind the Refresh / Reload data buttons of the GUIs.

    refresh('water_restriction', dj)   # or 'environment'

download() needs no database connection, so it can run on another thread; ingest() uses the shared
one. Neither raises: what went wrong is returned as a list of messages, so the caller can still show
what is in the database (e.g. without internet, or on a computer without the metadata folder).
"""
import os
import threading
import traceback

from ..utils.google_notebook import update_metadata

# what to download for each kind: spreadsheet -> tabs. The hourly sensor readings are not on Google
# Drive: they are written directly into <path.metadata>/environment_sensors, and only ingested here.
SOURCES = {
    # the WR epochs (start / end dates and weights) are columns of the Surgeries tab
    'water_restriction': ('NDNF procedures', ['Surgeries', 'Water Restriction']),
    'environment': ('NDNF sensor locations', ['Sheet1']),
}
_download_lock = threading.Lock()   # the web GUI serves several users from one process


def _missing_setup(config):
    """Why the metadata cannot be updated on this computer, or None if it can."""
    for name, exists in (('path.metadata', os.path.isdir), ('path.google_creds_json', os.path.isfile)):
        path = config.get(name)
        if not path or not exists(path):
            return f'{name} ({path or "not set in the DataJoint config"}) is not reachable'
    return None


def download(kind, config):
    """Update the metadata csv files of this kind from Google Drive; returns a list of problems."""
    spreadsheet, tabs = SOURCES[kind]
    try:
        missing = _missing_setup(config)
        if missing:
            return [f'Not downloaded from Google Drive: {missing}']
        with _download_lock:
            update_metadata(spreadsheet, config['path.metadata'], config['path.google_creds_json'],
                            sheets=tabs, max_retries=2, timeout=20)
    except Exception as exc:
        traceback.print_exception(exc)
        return [f"Downloading '{spreadsheet}' from Google Drive failed: {type(exc).__name__}: {exc}"]
    return []


def ingest(kind, dj):
    """Ingest the metadata csv files of this kind into DataJoint; returns a list of problems."""
    path = dj.config.get('path.metadata')
    if not path or not os.path.isdir(path):
        return [f'Nothing ingested: path.metadata ({path or "not set"}) is not reachable']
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
