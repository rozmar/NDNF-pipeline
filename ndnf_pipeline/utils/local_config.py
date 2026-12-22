"""Machine-specific settings, kept out of git: one file for the scripts and the GUIs.

The settings live in local_config.json at the root of the repository (git-ignored):
- dj_config_path: the DataJoint config file (dj_local_conf*.json, the one with the database
  credentials), which differs between computers. The first time it is needed, the user is
  asked for it - with a file dialog where there is a display, otherwise in the terminal
  (e.g. over ssh) - and the answer is saved.
- the GUIs' settings (GUIs/dj_connection.py reads and writes this same file): video_output_dir,
  download_dirs, presets_dir, query_cache_mb, query_cache_ttl_min, query_cache_disk_mb,
  query_cache_dir.

The GUIs used to keep their settings in GUIs/gui_config.json; on first use its contents are
moved here and the old file is renamed to gui_config.json.migrated.

    from ndnf_pipeline.utils.local_config import connect
    dj = connect()          # loads the DataJoint config of this machine and connects

    python -m ndnf_pipeline.utils.local_config   # (re)select the DataJoint config file
"""
import json
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
LOCAL_CONFIG_PATH = REPO_DIR / 'local_config.json'
# where the GUIs kept their settings before; migrated into LOCAL_CONFIG_PATH on first use
_OLD_GUI_CONFIG_PATH = REPO_DIR / 'GUIs' / 'gui_config.json'


def _migrate_gui_config():
    """Move the settings of the old GUIs/gui_config.json into local_config.json (keys already in
    local_config.json win) and rename the old file, so there is only one place to look."""
    if not _OLD_GUI_CONFIG_PATH.is_file():
        return
    try:
        with open(_OLD_GUI_CONFIG_PATH) as f:
            old = json.load(f)
    except (OSError, ValueError):
        return
    config = {}
    if LOCAL_CONFIG_PATH.is_file():
        with open(LOCAL_CONFIG_PATH) as f:
            config = json.load(f)
    save_local_config({**old, **config})
    _OLD_GUI_CONFIG_PATH.rename(_OLD_GUI_CONFIG_PATH.with_name(_OLD_GUI_CONFIG_PATH.name + '.migrated'))
    print(f'moved the settings of {_OLD_GUI_CONFIG_PATH} into {LOCAL_CONFIG_PATH}')


def load_local_config():
    _migrate_gui_config()
    if LOCAL_CONFIG_PATH.is_file():
        with open(LOCAL_CONFIG_PATH) as f:
            return json.load(f)
    return {}


def save_local_config(config):
    """Write the settings (to a temporary name first, so a crash never leaves a broken file)."""
    tmp = LOCAL_CONFIG_PATH.with_name(LOCAL_CONFIG_PATH.name + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(config, f, indent=2)
    os.replace(tmp, LOCAL_CONFIG_PATH)


def _has_display():
    return sys.platform in ('win32', 'darwin') or bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))


def _suggestion():
    """The previously saved DataJoint config, if it still exists (offered as the default)."""
    path = load_local_config().get('dj_config_path')
    return path if path and os.path.isfile(path) else None


def _ask_dialog(suggestion):
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askopenfilename(
        title='Select your DataJoint config file (dj_local_conf*.json)',
        initialdir=os.path.dirname(suggestion) if suggestion else str(Path.home()),
        initialfile=os.path.basename(suggestion) if suggestion else '',
        filetypes=[('DataJoint config', '*.json'), ('All files', '*')])
    root.destroy()
    return path or None


def _ask_terminal(suggestion):
    hint = f' [{suggestion}]' if suggestion else ''
    path = input(f'Path of your DataJoint config file (dj_local_conf*.json){hint}: ').strip().strip('"\'')
    return os.path.expanduser(path) if path else suggestion


def set_dj_config_path(path):
    config = load_local_config()
    config['dj_config_path'] = os.path.abspath(path)
    save_local_config(config)
    return config['dj_config_path']


def select_dj_config_path():
    """Ask for the DataJoint config file and save its path in local_config.json."""
    suggestion = _suggestion()
    path = None
    if _has_display():
        try:
            path = _ask_dialog(suggestion)
        except Exception as e:  # no tkinter, or no usable display
            print(f'file dialog not available ({e}); asking in the terminal')
            path = _ask_terminal(suggestion)
    else:
        path = _ask_terminal(suggestion)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f'no DataJoint config file selected (got {path!r})')
    path = set_dj_config_path(path)
    print(f'saved {path} in {LOCAL_CONFIG_PATH}')
    return path


def dj_config_path():
    """The DataJoint config file of this machine; asks for it if not known yet (or gone)."""
    path = load_local_config().get('dj_config_path')
    if path and os.path.isfile(path):
        return path
    if path:
        print(f'DataJoint config {path} (from {LOCAL_CONFIG_PATH}) no longer exists')
    return select_dj_config_path()


def connect():
    """Load this machine's DataJoint config, connect, and return the datajoint module."""
    import datajoint as dj
    dj.config.load(dj_config_path())
    dj.conn()
    return dj


if __name__ == '__main__':
    select_dj_config_path()
