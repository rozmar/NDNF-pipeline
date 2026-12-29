"""What the Problems tab of both GUIs shows: whatever went wrong while the GUI was open (ProblemLog), and
the logging errors in the metadata sheets (check_sheets)."""
import threading
import time
from datetime import datetime

import dj_connection  # noqa: F401 - puts the repository root on sys.path
from ndnf_pipeline.utils.timeouts import call_with_timeout, reachable

CHECK_TIMEOUT_S = 40
CHECK_VALID_S = 300
SHEET_COLUMNS = ["severity", "sheet", "row", "Mouse ID", "column", "value", "expected", "problem"]
LOG_COLUMNS = ["time", "source", "problem"]
_checked = None   # (when, rows, note): shared by the users of the web server
_check_lock = threading.Lock()


class ProblemLog:
    """The newest first, each problem once (with the time it last happened)."""

    def __init__(self):
        self.rows = []

    def add(self, source, messages):
        now = datetime.now().strftime("%m-%d %H:%M:%S")
        for message in messages:
            self.rows = [r for r in self.rows if (r["source"], r["problem"]) != (source, message)]
            self.rows.insert(0, {"time": now, "source": source, "problem": message})
        del self.rows[200:]


def check_sheets(config, force=False):
    """(rows, note): the problems in the metadata sheets, certain errors first, and a sentence on the check
    itself. Needs no database. Never raises, and gives up after CHECK_TIMEOUT_S."""
    global _checked
    with _check_lock:
        if not force and _checked is not None and time.monotonic() - _checked[0] < CHECK_VALID_S:
            return _checked[1:]
        folder = config.get("path.metadata")
        if not reachable(folder):
            return [], f"Not checked: the metadata folder ({folder or 'path.metadata is not set'}) " \
                       "is not reachable from this computer."

        def check():
            from ndnf_pipeline.utils import metadata_check
            answers, failure = metadata_check.fetch_ogr_answers(config)
            return metadata_check.check_metadata(folder, answers), failure

        try:
            found, failure = call_with_timeout(check, CHECK_TIMEOUT_S, "checking the metadata sheets")
        except Exception as exc:
            return [], f"The check failed: {type(exc).__name__}: {exc}"
        rows = [{c: "" if p[c] is None else p[c] for c in SHEET_COLUMNS}
                for p in sorted(found, key=lambda p: p["severity"] != "error")]
        note = f"Checked at {datetime.now():%H:%M}: {count_errors(rows)} errors, " \
               f"{len(rows) - count_errors(rows)} suspicious values."
        if failure:
            note += f" Without the animal house data ({failure})."
        _checked = (time.monotonic(), rows, note)
        return rows, note


def count_errors(rows):
    return sum(r["severity"] == "error" for r in rows)


def tab_title(log, sheet_rows):
    """'Problems', or with a warning sign and the counts if there is anything to see."""
    counts = [text for n, text in ((len(log.rows), f"{len(log.rows)} new"),
                                   (count_errors(sheet_rows), f"{count_errors(sheet_rows)} in sheets")) if n]
    return f"⚠ Problems ({', '.join(counts)})" if counts else "Problems"
