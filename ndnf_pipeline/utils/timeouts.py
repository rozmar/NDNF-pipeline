"""Time limits for things that can block for minutes: a disconnected network share, Google without internet."""
import os
import threading
import time

_RETRY_AFTER_S = 60
_blocked = {}   # path -> when it last did not answer in time
_lock = threading.Lock()


def call_with_timeout(fn, seconds, what='the operation'):
    """fn(), or TimeoutError if it takes longer. The abandoned call goes on in a daemon thread (Python
    cannot stop it), which does not keep the program from exiting."""
    outcome = {}

    def run():
        try:
            outcome['result'] = fn()
        except BaseException as exc:
            outcome['error'] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f'{what} did not finish in {seconds:g} s')
    if 'error' in outcome:
        raise outcome['error']
    return outcome['result']


def reachable(path, timeout=5):
    """Whether this file or folder exists; False if there is no answer in time (and then for the next
    minute without asking again, so that a disconnected share costs one timeout, not one per click)."""
    if not path:
        return False
    path = str(path)
    with _lock:
        if time.monotonic() - _blocked.get(path, -_RETRY_AFTER_S) < _RETRY_AFTER_S:
            return False
    try:
        return call_with_timeout(lambda: os.path.exists(path), timeout)
    except TimeoutError:
        with _lock:
            _blocked[path] = time.monotonic()
        return False
