"""Populate DataJoint tables with several processes.

The number of processes is a setting of the machine, in its DataJoint config file:

    "populate.processes": 8        # missing or 1: one process, as table.populate() does

    from ndnf_pipeline.utils.parallel import populate
    populate(behavior_analysis.TrialTouchTimes)

DataJoint's own populate(processes=n) is not used: DataJoint 0.14.9 crashes on connections without
TLS, and it hands out keys one by one, so keys that share a big file (the keypoints of a video)
would make every process read it.
"""
import ctypes
import multiprocessing
import signal
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import datajoint as dj
from tqdm import tqdm

SETTING = 'populate.processes'
CHUNK = 20  # keys a process takes at a time, when they are not grouped
TRANSIENT = ('Deadlock', 'Lock wait timeout')  # MySQL errors that go away when tried again


def n_processes():
    """The number of processes set for this machine (always 1 on Windows and macOS)."""
    n = int(dj.config.get(SETTING) or 1)
    if n > 1 and not sys.platform.startswith('linux'):
        print(f'{SETTING} = {n} is ignored: populating in parallel works on Linux only')
        return 1
    return max(n, 1)


def _reconnect(connection):
    connection.connect()
    # DataJoint writes this id in the job reservations, but does not update it when reconnecting
    connection.connection_id = connection.query('SELECT connection_id()').fetchone()[0]


def _start_worker(table, kwargs):
    global _table, _kwargs
    _table, _kwargs = table, kwargs
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # stop if the main process dies (PR_SET_PDEATHSIG)
    _reconnect(table.connection)  # every process needs its own connection


def _populate_keys(keys):
    result = _table.populate(keys=keys, **_kwargs)
    return len(keys), result['success_count'], result['error_list']


def _groups(keys, group_by):
    if not group_by:
        return [keys[i:i + CHUNK] for i in range(0, len(keys), CHUNK)]
    groups = {}
    for key in keys:
        groups.setdefault(tuple(key[k] for k in group_by), []).append(key)
    return list(groups.values())


def populate(table, *restrictions, group_by=None, processes=None, reserve_jobs=False):
    """table.populate(*restrictions) with a progress bar, in parallel if the machine is set to.

    Errors do not stop it: they are summarized at the end and those keys stay unpopulated.
    group_by: attributes; keys that agree in all of them are populated by the same process, in order.
    processes: overrides the setting of the machine.
    """
    table = table() if isinstance(table, type) else table
    processes = processes or n_processes()
    name, kwargs = type(table).__name__, dict(suppress_errors=True, reserve_jobs=reserve_jobs)
    if processes == 1:
        result = table.populate(*restrictions, display_progress=True, **kwargs)
        errors, success = list(result['error_list']), result['success_count']
    else:
        keys = (table._jobs_to_do(restrictions) - table.target).fetch('KEY')
        errors, success = [], 0
        if keys:
            errors, success = _run(table, _groups(keys, group_by), len(keys), processes, name, kwargs)
        again = [key for key, message in errors if any(t in message for t in TRANSIENT)]
        if again:  # processes got in each other's way: once more, one by one
            print(f'{name}: trying {len(again)} keys again')
            if reserve_jobs:
                jobs = table.connection.schemas[table.database].jobs
                for key in again:
                    jobs.complete(table.table_name, table._job_key(key))
            errors = [e for e in errors if not any(t in e[1] for t in TRANSIENT)]
            result = table.populate(keys=again, **kwargs)
            errors, success = errors + list(result['error_list']), success + result['success_count']
    for message, n in Counter(message[:200] for _, message in errors).most_common(5):
        print(f'{name}: {n} keys failed with {message}')
    return {'success_count': success, 'error_list': errors}


def _run(table, groups, n_keys, processes, name, kwargs):
    errors, success = [], 0
    table.connection.close()  # the processes must not share the connection
    pool = ProcessPoolExecutor(min(processes, len(groups)), multiprocessing.get_context('fork'),
                               _start_worker, (table, kwargs))
    try:
        with tqdm(total=n_keys, desc=f'{name} ({processes} processes)') as bar:
            for done in as_completed([pool.submit(_populate_keys, g) for g in groups]):
                n, ok, err = done.result()
                success += ok
                errors += err
                bar.update(n)
    finally:
        pool.shutdown(cancel_futures=True)
        _reconnect(table.connection)
    return errors, success


def clear_unfinished_jobs(schema, tables):
    """Make the keys that a reserve_jobs populate skips available again: those that failed, and
    those reserved by a run that was stopped (its database connection is gone)."""
    jobs = schema.jobs
    connection = schema.connection
    rows = (jobs & [{'table_name': t.table_name} for t in tables]).fetch(
        'table_name', 'key_hash', 'status', 'user', 'connection_id', as_dict=True)
    # without special rights only the connections of the same database user are listed
    alive = {r[0] for r in connection.query('SELECT id FROM information_schema.processlist')}
    me = connection.get_user().split('@')[0]
    old = [{'table_name': r['table_name'], 'key_hash': r['key_hash']} for r in rows
           if r['status'] == 'error' or (r['status'] == 'reserved' and r['user'].split('@')[0] == me
                                         and r['connection_id'] not in alive)]
    if old:
        print(f'retrying {len(old)} entries that failed or were interrupted before')
        (jobs & old).delete_quick()
