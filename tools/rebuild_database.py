"""Phases of a full wipe + rebuild of the pipeline_* schemas; run through tools/rebuild_database.sh.

    check     download the metadata, list the sessions a rebuild would not find; stops if there are many
    drop      save the row counts to a file, then DROP the seven pipeline_* schemas in SCHEMAS;
              every other schema on the server (ephys_*, ...) is left alone, and that is verified
    verify    compare sessions (by date and time) and row counts with those before the wipe

Only what ndnf_pipeline_main.py builds comes back.
"""
import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from ndnf_pipeline.utils.local_config import connect

# children before parents: MySQL refuses to drop a schema that others still reference
SCHEMAS = ['pipeline_videography_tracking', 'pipeline_videography', 'pipeline_behavior_analysis',
           'pipeline_environment', 'pipeline_experiment', 'pipeline_lab', 'pipeline_analysis_log']

MAX_LOST = 5  # sessions with trials the rebuild may fail to find


def count(c, schema, table):
    return list(c.query(f'SELECT COUNT(*) FROM `{schema}`.`{table}`'))[0][0]


def tables(c, schema):
    return [r[0] for r in c.query("SELECT table_name FROM information_schema.tables WHERE table_schema='"
                                  + schema + "' AND table_type='BASE TABLE' ORDER BY 1") if r[0][0] != '~']


def other_tables(c):
    """Every table on the server outside SCHEMAS that this user can see."""
    names = ', '.join(f"'{x}'" for x in SCHEMAS)
    return sorted(tuple(r) for r in c.query('SELECT table_schema, table_name, create_time FROM '
                  f'information_schema.tables WHERE table_schema NOT IN ({names}, '
                  "'information_schema', 'mysql', 'performance_schema', 'sys')"))


def check(dj, before):
    """Replays the session search of ingest_behavior_sessions: which sessions would not come back."""
    from ndnf_pipeline import experiment
    from ndnf_pipeline.ingest import ingest_behavior as ib
    from ndnf_pipeline.utils.google_notebook import update_metadata
    meta, raw = dj.config['path.metadata'], dj.config['path.raw_data']
    for sheet in dj.config['metadata.spreadsheet_names']:
        update_metadata(sheet, meta, dj.config['path.google_creds_json'])

    subjects = pd.read_csv(meta + 'NDNF procedures_Surgeries.csv')[1:]['Mouse ID'].tolist()
    wr = pd.read_csv(meta + 'NDNF procedures_Water Restriction.csv')
    wr = wr[wr['Training type'].apply(ib._is_valid_training_type)]
    seconds = lambda t: int(pd.Timedelta(str(t)).total_seconds() + 0.5)  # the database rounds times
    new = {}
    for s in subjects:
        days = []
        notes = f'{meta}NDNF behavior notes_{s}.csv'
        if os.path.exists(notes):
            days = [(datetime.strptime(r['Date'], '%Y/%m/%d').date(), r['Rig'])
                    for _, r in pd.read_csv(notes).iterrows()]
        known = {d for d, _ in days}
        for _, r in wr[wr['Mouse ID'] == s].iterrows():
            try:
                day = datetime.strptime(str(r['Timestamp']).strip(), '%m/%d/%Y %H:%M:%S').date()
            except ValueError:
                continue
            if day in known:
                continue
            known.add(day)
            rig = r['Rig'] if not pd.isna(r['Rig']) else ib._resolve_rig_for_subject(dj, s)
            if not pd.isna(rig):
                days.append((day, rig))
        n = 0
        for day, rig in days:
            folder = os.path.join(raw, 'behavior', str(rig), s)
            if not os.path.exists(folder):
                continue
            starts = [ib._session_folder_datetime(s, rig, f)[0] for f in np.sort(os.listdir(folder))
                      if f.startswith(s + '_')]
            starts = [t.time() for t in starts if t.date() == day]
            if starts and (s, day, seconds(min(starts))) not in new:
                new[(s, day, seconds(min(starts)))] = n
                n += 1

    old = {(r['subject_id'], r['session_date'], seconds(r['session_time'])): r['session']
           for r in experiment.Session.fetch(as_dict=True)}
    lost = [(k[0], v, str(k[1]), len(experiment.SessionTrial & {'subject_id': k[0], 'session': v}))
            for k, v in old.items() if k not in new]
    print(f'{len(old)} sessions now, {len(new)} after a rebuild')
    for s, n, day, trials in lost:
        print(f'  would be LOST: {s} session {n} ({day}), {trials} trials')
    n = sum(l[3] > 0 for l in lost)
    if n > MAX_LOST:
        sys.exit(f'STOP: {n} sessions with trials would not come back. Is the raw data share mounted?')


def drop(dj, before):
    from ndnf_pipeline import experiment
    c = dj.conn()
    sessions = [[r['subject_id'], str(r['session_date']), str(r['session_time'])]
                for r in experiment.Session.fetch(as_dict=True)]
    counts = {f'{s}.{t}': count(c, s, t) for s in SCHEMAS for t in tables(c, s)}
    if not sessions:
        sys.exit('STOP: there are no sessions in the database, was it dropped already? Then use --resume')
    with open(before, 'w') as f:
        json.dump({'sessions': sessions, 'counts': counts}, f, indent=1)
    others = other_tables(c)
    for schema in SCHEMAS:
        c.query(f'DROP DATABASE `{schema}`')
        print(f'  dropped {schema}')
    gone = set(others) - set(other_tables(c))
    if gone:
        print('WARNING: tables outside the pipeline_* schemas changed meanwhile, please check:', sorted(gone))
    else:
        print(f'the {len(others)} tables of the other schemas are untouched:', sorted({t[0] for t in others}))


def verify(dj, before):
    c = dj.conn()
    with open(before) as f:
        old = json.load(f)
    now = {(r[0], str(r[1]), str(r[2])) for r in
           c.query('SELECT subject_id, session_date, session_time FROM `pipeline_experiment`.`session`')}
    bad = [s for s in old['sessions'] if tuple(s) not in now]
    print(f'{len(bad)} sessions missing:', bad[:20])
    print(f'{"before":>10} {"now":>10}  table (only those that differ)')
    have = {s: tables(c, s) for s in SCHEMAS}
    for name, n in old['counts'].items():
        schema, table = name.split('.', 1)
        m = count(c, schema, table) if table in have[schema] else 0
        if m != n:
            print(f'{n:>10} {m:>10}  {name}{"   <-- FEWER" if m < n else ""}')


PHASES = {'check': check, 'drop': drop, 'verify': verify}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('phase', choices=PHASES)
    ap.add_argument('before', help='json file for the sessions and row counts before the wipe')
    a = ap.parse_args()
    print(f'=== {a.phase} {datetime.now():%Y-%m-%d %H:%M}')
    PHASES[a.phase](connect(), a.before)
