#!/bin/bash
# Wipe the pipeline_* schemas and repopulate them from scratch. Run it inside tmux:
#   tmux new -s rebuild 'bash tools/rebuild_database.sh; exec bash'
# If it stops after the drop, continue (without dropping again) with:
#   tmux new -s rebuild 'bash tools/rebuild_database.sh --resume; exec bash'
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p ~/Logs
BEFORE=~/Logs/ndnf_rebuild_before.json   # row counts before the wipe
LOG=~/Logs/ndnf_rebuild_$(date +%Y-%m-%d_%H%M%S).log
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONPATH=.

# the lock of the nightly cron job: while this runs, the 1 AM job does not start
exec 9>/tmp/ndnf_pipeline_nightly.lock
flock -n 9 || { echo "The nightly pipeline (or another rebuild) is running, try later."; exit 1; }

phase() { .venv/bin/python tools/rebuild_database.py "$1" "$BEFORE" </dev/null 2>&1 | tee -a "$LOG"; }

if [ "${1:-}" != --resume ]; then
    echo "This PERMANENTLY DROPS the seven pipeline_* schemas, without a backup. ephys_* is not touched."
    echo "Nobody may run the pipeline on another computer until it is done."
    read -rp "Type WIPE to go on: " answer
    [ "$answer" = WIPE ] || { echo "Nothing was done."; exit 1; }
    echo "You can detach now (Ctrl-b, then d) and log out. Log: $LOG"
    phase check
    phase drop
fi

ok=0
for attempt in 1 2 3; do
    echo "=== ndnf_pipeline_main.py, attempt $attempt, $(date)" | tee -a "$LOG"
    if .venv/bin/python ndnf_pipeline_main.py </dev/null 2>&1 | tee -a "$LOG"; then ok=1; break; fi
    sleep 60
done
[ $ok = 1 ] || { echo "STOP: the ingest failed 3 times, see $LOG; fix it and use --resume" | tee -a "$LOG"; exit 1; }
phase verify
echo "=== done $(date)" | tee -a "$LOG"
