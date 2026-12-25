"""Look for human logging errors in the metadata sheets (the csv copies in dj.config['path.metadata']).

run_check does everything; it is called by ndnf_pipeline_main.py after updating the metadata and by
tools/check_animal_metadata.py. Only reads the csv
files; corrections belong in the google sheets. Problems have a severity:
- error: certainly wrong, or it makes the ingestion skip or alter something
- check: suspicious, needs a human to decide
"""
import html
import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .ogr import KOKI_ID, fetch_animals, normalize_id

REPORT_DIR = Path(__file__).resolve().parents[2] / 'metadata_check'
SURGERIES = 'NDNF procedures_Surgeries'
WATER = 'NDNF procedures_Water Restriction'
NOTES = 'NDNF behavior notes_'
DEATH_CAUSES = ('perfusion', 'natural', 'euthanasia', 'accident', 'unknown', 'other')
STATUSES = ('recovering', 'sacrificed', 'perfused', 'training', 'in training', 'retired')
SEX_CODES = {'11': 'M', '21': 'F'}
COLUMNS = ['severity', 'sheet', 'row', 'Mouse ID', 'column', 'value', 'expected', 'problem']
SHOWN = ['Mouse ID', 'Institute', 'animal#', 'sex', 'DOB', 'genotype_1', 'genotype_2', 'genotype_3',
         'surgery date (1)', 'Death date', 'Death cause', 'status', 'project', 'comment']


def blank(value):
    return value.strip() in ('', '-')


def parse_date(text):
    """date, or None if it is not a real date"""
    for fmt in ('%Y/%m/%d', '%Y.%m.%d', '%Y.%m.%d.', '%Y-%m-%d'):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            pass
    return None


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def is_koki_mouse(row):
    return row['Institute'] == 'KOKI' and 'human participant' not in row['comment'].lower()


def read_sheet(metadata_dir, name):
    """All cells as stripped text, or None if there is no such file. 'row' is the google sheet's."""
    path = Path(metadata_dir) / f'{name}.csv'
    if not path.is_file():
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False).apply(lambda column: column.str.strip())
    df['row'] = df.index + 2   # row 1 is the header
    return df


def read_animals(metadata_dir):
    df = read_sheet(metadata_dir, SURGERIES)
    df = df[1:]   # skip explanation row
    return df[df['Mouse ID'] != '']


class Problems(list):
    def add(self, sheet, row, column, problem, expected='', severity='error', mouse=None):
        self.append(dict(zip(COLUMNS, (severity, sheet, int(row['row']),
                                       row.get('Mouse ID', '') if mouse is None else mouse,
                                       column, row.get(column, ''), str(expected), problem))))

    def check_date(self, sheet, row, column, mouse=None):
        """The date in the cell; None (and a problem, unless the cell is blank) if there is none."""
        if blank(row[column]):
            return None
        value = parse_date(row[column])
        if value is None:
            self.add(sheet, row, column, 'not a valid date', mouse=mouse)
        else:
            if not re.fullmatch(r'\d{4}/\d{1,2}/\d{1,2}', row[column]):
                self.add(sheet, row, column, 'date format, should be YYYY/MM/DD', mouse=mouse)
            if value > date.today():
                self.add(sheet, row, column, 'date in the future', mouse=mouse)
        return value


# ---------------------------------------------------------------- Surgeries
def check_animals(df, ogr, people, mouse_lines, viruses, problems):
    ids = df['animal#'].map(lambda a: normalize_id(a) or a)
    surgeries = [c for c in df.columns if re.fullmatch(r'surgery date \(\d+\)', c)]
    genotypes = [c for c in df.columns if re.fullmatch(r'genotype_\d+', c)]
    epochs = sorted(int(m[1]) for m in (re.fullmatch(r'water restriction start date \((\d+)\)', c)
                                        for c in df.columns) if m)
    for index, row in df.iterrows():
        def add(column, problem, expected='', severity='error'):
            problems.add(SURGERIES, row, column, problem, expected, severity)

        for column, values in (('Mouse ID', df['Mouse ID']), ('animal#', ids)):
            if values[index] and (values == values[index]).sum() > 1:
                add(column, 'used for more than one animal')
        for column in ('Institute', 'animal#', 'sex', 'DOB', 'project'):
            if not row[column]:
                add(column, 'missing')
        if 'human participant' in row['comment'].lower():
            continue

        if row['sex'] and row['sex'] not in ('M', 'F', 'Unknown'):
            add('sex', 'should be M, F or Unknown')
        if row['Surgeon (1)'] and people and row['Surgeon (1)'] not in people:
            add('Surgeon (1)', 'not in "NDNF experimenters_People"')
        if row['status'] not in STATUSES:
            add('status', 'unknown status', ' / '.join(STATUSES), 'check')
        weight = number(row['weigth'])
        if not blank(row['weigth']) and (weight is None or not 8 <= weight <= 60):
            add('weigth', 'not a plausible weight in g')

        dob = problems.check_date(SURGERIES, row, 'DOB')
        death = problems.check_date(SURGERIES, row, 'Death date')
        answer = ogr.get(row['animal#'], {})
        # judge the other dates by the true birth date, not by a wrong one in the sheet
        id_match = KOKI_ID.match(row['animal#']) if is_koki_mouse(row) else None
        born = answer['data']['date_of_birth'] if 'data' in answer else \
            (id_match and parse_date('20{}{}/{}{}/{}{}'.format(*id_match['dob']))) or dob

        # death
        dead = row['status'] in ('sacrificed', 'perfused')
        if dead and blank(row['Death date']):
            add('Death date', f'{row["status"]}, but no death date')
        if death and not dead:
            add('status', f'has a death date ({row["Death date"]}) but is not sacrificed', severity='check')
        if death and born and death < born:
            add('Death date', f'before birth ({born:%Y/%m/%d})')
        if not blank(row['Death cause']) and row['Death cause'] not in DEATH_CAUSES:
            close = 'euthanasia' if row['Death cause'].lower().startswith('euth') else ' / '.join(DEATH_CAUSES)
            add('Death cause', 'not one of the allowed causes, would be ingested as "other"', close)
        if death and blank(row['Death cause']):
            add('Death cause', 'missing')

        # surgeries
        for column in surgeries:
            surgery = problems.check_date(SURGERIES, row, column)
            if surgery is None:
                continue
            n = column[len('surgery date '):]
            if born and (surgery - born).days < 21:
                add(column, 'before birth' if surgery < born else f'only {(surgery - born).days} days after birth',
                    f'after {born:%Y/%m/%d}', 'error' if surgery < born else 'check')
            if death and surgery > death:
                add(column, f'after death ({row["Death date"]})')
            if not re.fullmatch(r'\d{1,2}:\d{2}', row[f'surgery time {n}']):
                add(f'surgery time {n}', 'missing or not HH:MM, the surgery is not ingested')
            if not row[f'surgery length (min) {n}'].isdigit():
                add(f'surgery length (min) {n}', 'missing or not a number, the surgery is not ingested')
        for column in df.columns:
            if re.fullmatch(r'virus inj virus id \(\d+\)', column) and not blank(row[column]) and viruses:
                for virus in re.findall(r'[\w-]+', row[column]):
                    if virus not in viruses:
                        add(column, f'{virus} is not in the virus aliquots / mixtures')

        # water restriction and enrichment
        previous_end = None
        for n in epochs:
            start_col, end_col = f'water restriction start date ({n})', f'water restriction end date ({n})'
            weight_col = f'water restriction start weight ({n})'
            start = problems.check_date(SURGERIES, row, start_col)
            end = problems.check_date(SURGERIES, row, end_col)
            if blank(row[start_col]):
                for column in (end_col, weight_col):
                    if not blank(row[column]):
                        add(column, f'given, but there is no start date ({n})')
                continue
            if number(row[weight_col]) is None:
                add(weight_col, 'missing or not a number, the water restriction is not ingested')
            if start and end and end < start:
                add(end_col, f'before the start ({row[start_col]})')
            if start and born and start < born:
                add(start_col, f'before birth ({born:%Y/%m/%d})')
            if start and previous_end and start <= previous_end:
                add(start_col, f'overlaps with water restriction {n - 1}')
            if death and (start and start > death or end and end > death):
                add(end_col if end else start_col, f'after death ({row["Death date"]})')
            if dead and blank(row[end_col]):
                add(end_col, f'{row["status"]}, but the water restriction has no end date')
            previous_end = end
        for column in df.columns:
            if re.fullmatch(r'Enrichment date \(\d+\)', column):
                enriched = problems.check_date(SURGERIES, row, column)
                if enriched and death and enriched > death:
                    add(column, f'after death ({row["Death date"]})')

        # genotype and institutional data
        lines = {row[c] for c in genotypes if not blank(row[c])}
        for column in genotypes:
            if not blank(row[column]) and mouse_lines and row[column] not in mouse_lines:
                add(column, 'not in "NDNF animals_Mouse lines"')
        if is_koki_mouse(row):
            _check_koki_id(row, dob, 'data' in answer, add)
            if 'error' in answer:
                add('animal#', f'not checked with OGR: {answer["error"]}')
            elif 'data' in answer:
                _check_ogr(row, dob, lines, answer['data'], mouse_lines, add)


def _check_koki_id(row, dob, has_ogr, add):
    m = KOKI_ID.match(row['animal#'])
    if not m:
        if row['animal#']:
            add('animal#', 'not a KOKI animal ID')
        return
    if len(m['number']) != 3 or (m['rest'] and not m['rest'].startswith(':')):
        add('animal#', 'ID format', normalize_id(row['animal#'])
            + (':' + m['rest'].lstrip(': ') if m['rest'] else ''))
    if has_ogr:
        return   # OGR knows better than the ID
    id_dob = parse_date('20{}{}/{}{}/{}{}'.format(*m['dob']))
    if id_dob and dob and dob != id_dob:
        add('DOB', 'differs from the date in the animal#', f'{id_dob:%Y/%m/%d}')
    if m['sex'] in SEX_CODES and row['sex'] and row['sex'] != SEX_CODES[m['sex']]:
        add('sex', 'differs from the sex in the animal#', SEX_CODES[m['sex']])


def _check_ogr(row, dob, lines, animal, mouse_lines, add):
    if dob != animal['date_of_birth']:
        add('DOB', 'differs from OGR', f'{animal["date_of_birth"]:%Y/%m/%d}')
    if row['sex'] != animal['sex']:
        add('sex', 'differs from OGR', animal['sex'])
    for name in animal['unknown_lines']:
        add('genotype_1', f'OGR line "{name}" has no name of ours yet, add it to MOUSE_LINES in '
                          'ndnf_pipeline/utils/ogr.py', severity='check')
    if not animal['unknown_lines'] and lines != set(animal['lines']):
        missing = [line for line in animal['lines'] if mouse_lines and line not in mouse_lines]
        add('genotype_1', 'mouse lines differ from OGR'
            + (f' (also add {", ".join(missing)} to "NDNF animals_Mouse lines")' if missing else ''),
            ' + '.join(animal['lines']))
    written = KOKI_ID.match(row['animal#'])['rest'].lstrip(': ')
    if written and written != animal['genotype']:
        add('animal#', 'genotype differs from OGR', f'{animal["id"]}:{animal["genotype"]}')


# ---------------------------------------------------------------- the other sheets
def check_water_log(df, animals, people, rigs, problems):
    def add(row, column, problem, expected='', severity='error'):
        problems.add(WATER, row, column, problem, expected, severity)

    epochs = {}   # as the ingestion sees them: valid start date and weight needed
    for mouse, row in animals.iterrows():
        for column in animals.columns:
            m = re.fullmatch(r'water restriction start date \((\d+)\)', column)
            start = parse_date(row[column]) if m else None
            if start and number(row[f'water restriction start weight ({m[1]})']) is not None:
                end = parse_date(row[f'water restriction end date ({m[1]})'])
                epochs.setdefault(mouse, []).append((start, end if end and end >= start else None))

    seen, outside, days, weights = set(), {}, {}, {}
    for _, row in df.iterrows():
        mouse = row['Mouse ID']
        if not mouse:
            if any(row[c] for c in df.columns if c not in ('Unnamed: 0', 'row')):
                add(row, 'Mouse ID', 'missing, the row is not ingested')
            continue
        if mouse not in animals.index:
            add(row, 'Mouse ID', 'not in the Surgeries sheet')
            continue
        if people and row['Experimenter'] not in people:
            add(row, 'Experimenter', 'not in "NDNF experimenters_People"')
        if not blank(row['Rig']) and rigs and row['Rig'] not in rigs:
            add(row, 'Rig', 'not in "NDNF experimenters_Rigs"')
        try:
            when = datetime.strptime(row['Timestamp'], '%m/%d/%Y %H:%M:%S')
        except ValueError:
            add(row, 'Timestamp', 'not MM/DD/YYYY HH:MM:SS, the row is not ingested')
            continue
        if when > datetime.now() + timedelta(days=1):
            add(row, 'Timestamp', 'in the future')
        if (mouse, when) in seen:
            add(row, 'Timestamp', 'second entry for this mouse with the same time, not ingested')
        seen.add((mouse, when))
        if not any(start <= when.date() and (end is None or when.date() <= end)
                   for start, end in epochs.get(mouse, [])):
            outside.setdefault(mouse, []).append((when.date(), row))
        days.setdefault(mouse, {}).setdefault(when.date(), []).append(row)

        values = {}
        for column, low, high in (('Weight (g)', 8, 60), ('Final Weight (g)', 8, 60), ('Water given (ml)', 0, 5),
                                  ('Water earned during the task (ml)', 0, 5)):
            if blank(row[column]):
                if column == 'Weight (g)':
                    add(row, column, 'missing')
                continue
            values[column] = number(row[column])
            if values[column] is None or not low <= values[column] <= high:
                add(row, column, f'not a plausible number ({low}-{high})')
                values.pop(column)
        weight, final = values.get('Weight (g)'), values.get('Final Weight (g)')
        if weight is not None:
            weights.setdefault(mouse, []).append((when, weight, row))
        if weight is not None and final is not None:
            if final < weight - 0.3:
                add(row, 'Final Weight (g)', f'lower than before drinking ({weight:g} g)', severity='check')
            elif final - weight > 4:
                add(row, 'Final Weight (g)', f'{final - weight:.1f} g more than before drinking ({weight:g} g)',
                    severity='check')
        if len(row['Notes']) > 256:
            add(row, 'Notes', 'longer than 256 characters, does not fit in the database')

    # one line per mouse, otherwise a wrong start or end date floods the report
    for mouse, rows in outside.items():
        rows.sort(key=lambda r: r[0])
        add(rows[0][1], 'Timestamp', f'{len(rows)} entries of {mouse} are outside its water restriction periods '
            f'({", ".join(sorted({f"{d:%m/%d}" for d, _ in rows}))}), they are not ingested: '
            'check the start / end dates in the Surgeries sheet')
    # a weight unlike both neighbours is a typo; a real change stays
    for rows in weights.values():
        rows.sort(key=lambda r: r[0])
        for (_, before, _), (_, weight, row), (_, after, _) in zip(rows, rows[1:], rows[2:]):
            if abs(before - after) < 1.5 and min(abs(weight - before), abs(weight - after)) > 2.5:
                add(row, 'Weight (g)', f'typo? The entries before and after are {before:g} and {after:g} g',
                    severity='check')
    # days without an entry: once for the days when no mouse was logged, per mouse for the others
    logged_days = {d for logged in days.values() for d in logged}
    nobody = {}
    for mouse, mouse_epochs in epochs.items():
        for start, end in mouse_epochs:
            logged = days.get(mouse, {})
            first = min((d for d in logged if d >= start), default=None)
            # the newest entry bounds it: the csv may be older than today
            last = min(end or date.max, max(logged, default=start), date.today())
            if first is None:
                continue
            missing = [first + timedelta(i) for i in range((last - first).days + 1)]
            for d in missing:
                if d not in logged_days:
                    nobody.setdefault(d, []).append(mouse)
            missing = [d for d in missing if d in logged_days and d not in logged]
            if missing:
                problems.add(SURGERIES, animals.loc[mouse].copy(), 'Mouse ID',
                             f'no Water Restriction entry on {len(missing)} day(s) of the period starting '
                             f'{start:%Y/%m/%d}, although other mice were logged: {", ".join(f"{d:%m/%d}" for d in missing)}',
                             severity='check', mouse=mouse)
    if nobody:
        problems.append(dict(zip(COLUMNS, (
            'check', WATER, '', '', 'Timestamp', '', '',
            f'{len(nobody)} days without any entry while mice were on water restriction (weekends, or not '
            f'logged?): {", ".join(f"{d:%a %m/%d}" for d in sorted(nobody))}'))))


def check_dated_sheet(df, sheet, animals, born, problems, mouse=None, people=None, rigs=None):
    """Sheets with a date per row for one mouse (behavior notes), or with a mouse column."""
    mouse_column = next((c for c in ('Mouse ID', 'Mouse') if c in df.columns), None)
    if mouse is not None and mouse not in animals.index:
        problems.append(dict(zip(COLUMNS, ('error', sheet, '', mouse, '', '', '',
                                          'has a behavior notes sheet, but is not in the Surgeries sheet'))))
    for _, row in df.iterrows():
        subject = mouse if mouse is not None else row[mouse_column]
        when = problems.check_date(sheet, row, 'Date', subject)
        if subject not in animals.index:
            if mouse is None:
                problems.add(sheet, row, mouse_column, 'not in the Surgeries sheet', mouse=subject)
            continue
        death = parse_date(animals.loc[subject, 'Death date'])
        if when and born.get(subject) and when < born[subject]:
            problems.add(sheet, row, 'Date', f'before birth ({born[subject]:%Y/%m/%d}), wrong year or month?',
                         mouse=subject)
        if when and death and when > death:
            problems.add(sheet, row, 'Date', f'after death ({death:%Y/%m/%d})', mouse=subject)
        for column, known in (('Experimenter', people), ('experimenter', people), ('Rig', rigs)):
            if column in df.columns and known and not blank(row[column]) and row[column] not in known:
                problems.add(sheet, row, column, 'not in the experimenters sheets', mouse=subject)
        if 'Series' in df.columns:
            count = Counter(row['Series'].upper())
            for column, letter in (('Pellet taken with left hand', 'L'), ('Pellet taken with right hand', 'R')):
                if row[column] != str(count[letter]):
                    problems.add(sheet, row, column, f'the Series {row["Series"]} has {count[letter]} {letter}',
                                 count[letter], mouse=subject)


def check_viruses(aliquots, mixtures, stocks, problems):
    if aliquots is not None and stocks is not None:
        for _, row in aliquots.iterrows():
            if row['Origin ID'] not in set(stocks['Virus ID']):
                problems.add('NDNF viruses plasmids_Virus aliquots', row, 'Origin ID', 'not in the virus stocks')
    if mixtures is not None and aliquots is not None:
        sheet = 'NDNF viruses plasmids_Virus mixtures'
        for _, row in mixtures.iterrows():
            parts = [c for c in mixtures.columns if re.fullmatch(r'Origin ID \d+', c) and not blank(row[c])]
            for column in parts:
                if row[column] not in set(aliquots['Aliquot ID']):
                    problems.add(sheet, row, column, 'not in the virus aliquots')
            fractions = [number(row['Fraction ' + c.split()[-1]]) for c in parts]
            if None in fractions or abs(sum(fractions) - 1) > 0.01:
                problems.add(sheet, row, 'Fraction 1', 'the fractions do not add up to 1', severity='check')


def check_metadata(metadata_dir, ogr):
    """All problems of all sheets. ogr: {animal#: answer} of ogr.fetch_animals ({} if not available)."""
    def column(name, column):
        df = read_sheet(metadata_dir, name)
        return set(df[column]) - {''} if df is not None else set()

    problems = Problems()
    animals = read_animals(metadata_dir)
    people = column('NDNF experimenters_People', 'ID')
    rigs = column('NDNF experimenters_Rigs', 'Rig ID')
    check_animals(animals, ogr, people, column('NDNF animals_Mouse lines', 'Mouse Line ID'),
                  column('NDNF viruses plasmids_Virus aliquots', 'Aliquot ID')
                  | column('NDNF viruses plasmids_Virus mixtures', 'Mixture ID'), problems)

    by_mouse = animals.drop_duplicates('Mouse ID').set_index('Mouse ID', drop=False)
    born = {}
    for mouse, row in by_mouse.iterrows():
        answer = ogr.get(row['animal#'], {})
        born[mouse] = answer['data']['date_of_birth'] if 'data' in answer else parse_date(row['DOB'])
    water = read_sheet(metadata_dir, WATER)
    if water is not None:
        check_water_log(water, by_mouse, people, rigs, problems)
    for name in ('NDNF procedures_Health checks', 'NDNF procedures_Handedness'):
        df = read_sheet(metadata_dir, name)
        if df is not None:
            check_dated_sheet(df, name, by_mouse, born, problems, people=people)
    for path in sorted(Path(metadata_dir).glob(NOTES + '*.csv')):
        df = read_sheet(metadata_dir, path.stem)
        if 'Date' in df.columns:   # not the Task_protocol_metadata sheets
            check_dated_sheet(df, path.stem, by_mouse, born, problems, path.stem[len(NOTES):], people, rigs)
    check_viruses(*(read_sheet(metadata_dir, f'NDNF viruses plasmids_{n}')
                    for n in ('Virus aliquots', 'Virus mixtures', 'Virus stocks')), problems)
    problems.sort(key=lambda p: (p['sheet'] != SURGERIES, p['sheet'] != WATER, p['sheet'], p['row'] or 0))
    return problems


# ---------------------------------------------------------------- report
def write_report(problems, animals, ogr, out_dir=REPORT_DIR, ogr_failure=None):
    """metadata_errors.csv and metadata_errors.html in out_dir; returns the path of the html."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(problems, columns=COLUMNS).to_csv(out_dir / 'metadata_errors.csv', index=False,
                                                    encoding='utf-8-sig')

    def table_row(cells, tag='td'):
        return '<tr>' + ''.join(f'<{tag}>{html.escape(str(c))}</{tag}>' for c in cells) + '</tr>'

    counts = Counter(p['severity'] for p in problems)
    lines = ['<!DOCTYPE html><meta charset="utf-8"><title>Metadata errors</title><style>'
             'body{font:13px sans-serif;margin:16px}table{border-collapse:collapse}td,th{border:1px solid #ccc;'
             'padding:3px 6px;text-align:left;vertical-align:top}th{background:#eee;position:sticky;top:0}'
             '.error{background:#ffc9c9}.check{background:#fff0b3}td small{display:block;color:#900}</style>',
             f'<h1>Metadata errors, {datetime.now():%Y/%m/%d %H:%M}</h1>'
             f'<p><span class="error">{counts["error"]} errors</span> (certainly wrong, or not ingested as '
             f'written) and <span class="check">{counts["check"]} to check</span> (suspicious). '
             'Row numbers are those of the google sheets. Fix the google sheets, not the csv files.</p>']
    if ogr_failure:
        lines.append(f'<p class="error">OGR was not available ({html.escape(ogr_failure)}): '
                     'birth date, sex and mouse line were not compared with it.</p>')
    for sheet in dict.fromkeys(p['sheet'] for p in problems):
        rows = [p for p in problems if p['sheet'] == sheet]
        lines.append(f'<h2>{html.escape(sheet)} ({len(rows)})</h2><table>'
                     + table_row(['row', 'Mouse ID', 'column', 'now', 'should be', 'problem'], 'th'))
        for p in rows:
            cells = table_row([p[c] for c in ('row', 'Mouse ID', 'column', 'value', 'expected', 'problem')])
            lines.append(cells.replace('<tr>', f'<tr class="{p["severity"]}">', 1))
        lines.append('</table>')

    notes = {}
    for p in problems:
        if p['sheet'] == SURGERIES:
            notes.setdefault((p['row'], p['column']), []).append(p)
    columns = SHOWN + [c for c in animals.columns if c not in SHOWN and any(c == key[1] for key in notes)]
    lines.append('<h2>The animals, with the wrong cells highlighted</h2><table>'
                 + table_row(['row'] + columns + ['OGR'], 'th'))
    for _, row in animals.iterrows():
        cells = [f'<td>{row["row"]}</td>']
        for column in columns:
            found = notes.get((row['row'], column), [])
            css = f' class="{min((p["severity"] for p in found), key=("error", "check").index)}"' if found else ''
            cells.append(f'<td{css}>{html.escape(row[column])}' + ''.join(
                '<small>' + html.escape(p['problem'] + (f' → {p["expected"]}' if p['expected'] else ''))
                + '</small>' for p in found) + '</td>')
        animal = ogr.get(row['animal#'], {}).get('data')
        cells.append('<td>' + (html.escape(f'{animal["date_of_birth"]:%Y/%m/%d} {animal["sex"]} '
                     + ' + '.join(f'{line} ({z})' for line, z in animal['lines'].items())) if animal else '') + '</td>')
        lines.append('<tr>' + ''.join(cells) + '</tr>')
    path = out_dir / 'metadata_errors.html'
    path.write_text('\n'.join(lines + ['</table>']), encoding='utf-8')
    return path


def print_warning(message):
    print(f'\033[93mWARNING: {message}\033[0m')   # yellow


def fetch_ogr_answers(config):
    """What OGR knows about the KOKI mice of the Surgeries sheet: ({animal#: answer}, None), or
    ({}, why) if OGR can not be used."""
    animals = read_animals(config['path.metadata'])
    mice = animals[animals.apply(is_koki_mouse, axis=1)]
    answers, failure = fetch_animals(config, mice['animal#'])
    if failure:
        print_warning(f'OGR is not available ({failure}) - '
                      'birth date, sex and mouse lines can only be taken from the csv')
    else:
        print(f'OGR data for {sum("data" in a for a in answers.values())} of {len(mice)} KOKI mice')
    return answers, failure


def run_check(config, out_dir=REPORT_DIR, offline=False):
    """Check all sheets, print every problem as a warning and write the report.

    config: dj.config, or the DataJoint config file as a dict. Returns the OGR answers, to be passed on to ingest_metadata. A failure of the check itself is
    only a warning too, so it never stops the pipeline."""
    print('checking the metadata sheets')
    metadata_dir = config['path.metadata']
    answers, failure = ({}, 'not asked') if offline else fetch_ogr_answers(config)
    try:
        problems = check_metadata(metadata_dir, answers)
        for p in problems:
            where = ', '.join(str(part) for part in (p['sheet'], p['row'] and f'row {p["row"]}', p['Mouse ID'],
                                                     p['column']) if part)
            value = f' "{p["value"]}"' if p['value'] and p['value'] != p['Mouse ID'] else ''
            expected = f' -> {p["expected"]}' if p['expected'] else ''
            print_warning(f'{"(to check) " if p["severity"] == "check" else ""}{where}{value}: {p["problem"]}{expected}')
        path = write_report(problems, read_animals(metadata_dir), answers, out_dir, failure)
        errors = sum(p['severity'] == 'error' for p in problems)
        print(f'{errors} errors and {len(problems) - errors} suspicious values in the metadata sheets, report: {path}')
    except Exception as e:
        print_warning(f'the metadata check failed: {type(e).__name__}: {e}')
    return answers
