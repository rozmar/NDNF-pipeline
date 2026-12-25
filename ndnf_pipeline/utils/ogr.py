"""Animal data (birth date, sex, strain, genotype) from the KOKI animal house database, OGR (issue #19).

Needs "ogr.url" and "ogr.token" in the DataJoint config file (dj_local_conf*.json).
"""
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

# KOKI animal IDs, e.g. 592-26-260620-21-011:c/+;Tg/+ - 260620 is the birth date, 11 / 21 male / female
KOKI_ID = re.compile(r'^(?P<strain>\d{3}-\d{2})-(?P<dob>\d{6})-(?P<sex>\d{2})-(?P<number>\d+)(?P<rest>.*)$')
SEXES = {'hím': 'M', 'nőstény': 'F'}
# OGR name -> 'Mouse Line ID' in "NDNF animals_Mouse lines.csv" (lab.MouseLine).
# Extend it when a new line arrives; the ingestion reports names that are missing here.
MOUSE_LINES = {
    'C57BL/6NTac': 'C57BL/6NTac',
    'C57Bl/6J': 'C57BL/6J',
    'vGAT/IRES-cre': 'vGAT-IRES-Cre',
    'Gt(ROSA)26Sor/CAG/LSL_chr2(H134R)/eyfp': 'Ai32',
}


def normalize_id(animal_id):
    """The ID without the genotype, with a 3-digit animal number; None if it is not a KOKI ID."""
    m = KOKI_ID.match(str(animal_id).strip())
    return f"{m['strain']}-{m['dob']}-{m['sex']}-{int(m['number']):03d}" if m else None


def zygosity(genotype):
    """'c/c' -> 'Hom', 'Tg/+' -> 'Het', '+/+' -> 'Negative', anything else -> 'Unknown'."""
    alleles = genotype.strip().split('/')
    if len(alleles) != 2 or not all(re.fullmatch(r'\+|-|[A-Za-z]+', a) for a in alleles):
        return 'Unknown'
    return ('Negative', 'Het', 'Hom')[sum(a not in '+-' for a in alleles)]


def parse_answer(raw):
    """The animal itself (<sajatadat>; <apa> and <anya1>, <anya2> are the parents) as a dict:
    id, date_of_birth (date), sex ('M'/'F'), strain, genotype, lines ({mouse line: zygosity}),
    unknown_lines (OGR names that are not in MOUSE_LINES), parents ({'apa': id, ...}).
    ValueError if the answer is not what we expect."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise ValueError(f'answer is not valid xml: {e}') from None
    own = root.find('sajatadat')
    if own is None:
        raise ValueError('no <sajatadat> in the answer')

    def text(tag, element=own):
        return (element.findtext(tag) or '').strip()

    sex = SEXES.get(text('ivar').lower())
    if sex is None:
        raise ValueError(f'unknown sex {text("ivar")!r}')
    # ValueError if it is not a date
    date_of_birth = datetime.strptime(text('szuletesidatum'), '%Y-%m-%d').date()
    # transgenes are separated by //, their genotypes by ; in the same order. Animals without
    # transgenes are described by their strain.
    transgenes = [t.strip() for t in text('transzgen').split('//') if t.strip()]
    genotypes = [g.strip() for g in text('genotipus').split(';') if g.strip()]
    if not transgenes:
        found = {text('torzs'): 'Unknown'} if text('torzs') else {}
    elif len(genotypes) == len(transgenes):
        found = {t: zygosity(g) for t, g in zip(transgenes, genotypes)}
    else:
        found = {t: 'Unknown' for t in transgenes}
    return {
        'id': text('regisztaciosszam'),
        'date_of_birth': date_of_birth,
        'sex': sex,
        'strain': text('torzs'),
        'genotype': text('genotipus'),
        'lines': {MOUSE_LINES[t]: z for t, z in found.items() if t in MOUSE_LINES},
        'unknown_lines': [t for t in found if t not in MOUSE_LINES],
        'parents': {p.tag: text('regisztaciosszam', p) for p in root if p is not own},
    }


def _ask(url, token, animal_id, timeout=15):
    """{'data': ..., 'raw': ...}, or {'error': ...}; 'unreachable' is set if OGR itself did not answer."""
    url += '?' + urllib.parse.urlencode({'token': token, 'q': 'bd', 'rn': animal_id})
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            raw = response.read().decode('utf-8', errors='replace').strip()
    except OSError as e:   # URLError, HTTPError and timeouts are all OSErrors
        return {'error': f'{type(e).__name__}: {e}'.replace(token, '<token>'), 'unreachable': True}
    if not raw:
        return {'error': 'OGR has no data for this ID', 'raw': raw}
    try:
        data = parse_answer(raw)
    except ValueError as e:
        return {'error': str(e), 'raw': raw}
    if data['id'] != animal_id:
        return {'error': f'OGR answered with another animal ({data["id"]})', 'raw': raw}
    return {'data': data, 'raw': raw}


def fetch_animals(config, animal_ids):
    """Ask OGR for these animals (IDs as in the sheet). config: dj.config, or the same as a dict.

    Returns ({animal_id: answer of _ask}, None), or ({}, why) if OGR can not be used at all."""
    url, token = config.get('ogr.url'), config.get('ogr.token')
    missing = ' and '.join(f'"{key}"' for key, value in (('ogr.url', url), ('ogr.token', token)) if not value)
    if missing:
        return {}, f'no {missing} in the DataJoint config file'
    wanted = {a: normalize_id(a) for a in animal_ids}
    ids = sorted({i for i in wanted.values() if i})
    if not ids:
        return {}, None
    first = _ask(url, token, ids[0])   # alone, so that an outage costs one timeout and not one per animal
    if first.get('unreachable'):
        return {}, first['error']
    with ThreadPoolExecutor(4) as pool:
        by_id = dict(zip(ids, [first, *pool.map(lambda i: _ask(url, token, i), ids[1:])]))
    if not any(answer.get('raw') for answer in by_id.values()):
        return {}, 'empty answer for every animal (OGR answers a wrong token like this)'
    no_id = {'error': 'not a KOKI animal ID'}
    return {a: by_id[i] if i else no_id for a, i in wanted.items()}, None
