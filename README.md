# NDNF Pipeline

A shared DataJoint pipeline for the Neuronal Diversity in Network Function (NDNF) lab. This package provides common schemas and utilities for managing lab data, including subjects, surgeries, mouse lines, and experimental metadata.

## Installation

### Prerequisites

- Python >= 3.13
- MySQL server (for DataJoint database)
- Graphviz (for schema visualization)
- ffmpeg (for generating trial videos in the GUIs)

### Install from GitHub

```bash
pip install git+https://github.com/rozmar/NDNF-pipeline.git
```

### Install for Development

```bash
git clone https://github.com/rozmar/NDNF-pipeline.git
cd NDNF-pipeline
pip install -e .
```

### System Dependencies

For schema visualization, install Graphviz:

```bash
# macOS
brew install graphviz

# Ubuntu/Debian
sudo apt-get install graphviz

# Windows
# Download from https://graphviz.org/download/
```

For generating trial videos in the GUIs (`GUIs/behavior_gui.py` / `GUIs/behavior_gui_web.py`), install ffmpeg -
`ndnf_pipeline.plot.videography_plots.render_trial_video` shells out to whatever `ffmpeg` it finds on `PATH`:

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

## Configuration

### DataJoint Configuration

Create a `dj_local_conf.json` file with your database credentials:

```json
{
    "database.host": "cs16-datajoint.koki.local",
    "database.user": "your-username",
    "database.password": "your-password",
    "database.use_tls": false,
    "loglevel": "INFO",
    "safemode": true,
    "display.limit": 7,
    "display.width": 14,
    "display.show_tuple_count": true,
    "project": "behavior",
    "custom": {
        "database.prefix": "pipeline_"
        },
     "metadata.spreadsheet_names":["NDNF viruses plasmids",
                                  "NDNF animals",
                                  "NDNF experimenters",
                                  "NDNF procedures",
                                  "NDNF behavior notes"],
    "ogr.url": "address-of-the-KOKI-animal-database-api",
    "ogr.token": "token-of-the-KOKI-animal-database",
    "path.metadata": "path-to-metadta",
    "path.raw_data": "path-to-raw-data",
    "path.processed_data": "path-to-processed-data",
    "path.google_creds_json": "path-to-credentials-json",
    "populate.processes": 1
}
```

`populate.processes` is the number of processes this computer uses to populate the video, pose tracking and
analysis tables. Leave it at 1 on the rigs; on a Linux machine with many cores 8 is a good start (on Windows
and macOS it is always 1).

Load the configuration in your code:

```python
import datajoint as dj
dj.config.load('path/to/dj_local_conf.json')
dj.conn()
```

### Google Sheets Integration (Optional)

For Google Sheets metadata synchronization, you'll need:

1. Google API credentials (JSON file)
2. Service account with appropriate permissions


## Usage

### Basic Import

```python
from ndnf_pipeline import lab
from ndnf_pipeline.utils import update_metadata
```

### Visualize Schema

```python
import datajoint as dj
from ndnf_pipeline import lab

# Display entire schema
dj.Diagram(lab.schema)
```

### Sync Metadata from Google Sheets

```python
from ndnf_pipeline.utils import update_metadata

update_metadata(
    notebook_name='Lab Metadata',
    metadata_dir='/path/to/metadata',
    google_creds_json='/path/to/google_creds.json'
)
```

### Running the web GUI

`GUIs/run_web_server.sh` serves the behavior GUI (`GUIs/behavior_gui_web.py`) on port 5006 at `/behavior_gui_web`.
To keep it running after the terminal closes, and restart it automatically after a crash, run this once from the
repository root:

```bash
setsid nohup bash -c 'while true; do GUIs/run_web_server.sh 5006; echo "server exited, restarting in 5s"; sleep 5; done' >> GUIs/behavior_gui_web.log 2>&1 < /dev/null &
```

Check it:

```bash
curl -s -o /dev/null -w '%{http_code}\n' localhost:5006/behavior_gui_web   # 200 = running
tail -f GUIs/behavior_gui_web.log
```

Restart it after code changes (the loop starts it again within about 5 seconds):

```bash
pkill -f -- '--port 5006'
```

Stop it (the loop first, otherwise it restarts the server):

```bash
pkill -f 'while true; do GUIs/run_web_server.sh'
pkill -f -- '--port 5006'
```

The server does not come back after a container restart; run the start command again. There is no login: anyone who
can reach port 5006 can use the GUI with the configured database account.

## Acknowledgments

Built with [DataJoint](https://datajoint.com/) for Python.