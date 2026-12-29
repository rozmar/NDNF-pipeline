"""Water restriction: who needs water when, models of the weight change, and how much water to give.

Ported from Notebooks/water_restriction.ipynb (sections 0, 1, 3, 5, 8 and 9), where the choices are
explained and validated (sections 13-14: model accuracy and environment). Used by the GUIs (Water Status /
Water Plan tabs).

Fitted models are stored in behavior_analysis.WaterModelFit (one row per fit: model, formula, settings,
training intervals, parameters, forward-in-time accuracy, code version). WaterPlanner uses the latest stored
fit of each model; WaterPlanner.fit_and_store refits a model on the current data and saves it.

Quantities (one row per weighing, t = this weighing, t+1 = the next one):
    weight         weight at t, before watering
    rel_weight     weight / wr_start_weight * 100 (% of the WR epoch's baseline)
    intake         water drunk at t incl. water earned in the task (= weight_after_watering - weight,
                   or water_given + water_earned when the after-watering weight is missing)
    loss_g         weight_after_watering(t) - weight(t+1): what the mouse loses until the next weighing
    loss_24h       loss_g scaled to 24 h

Water plan: next weight = weight + water - predicted loss(water, weight, hours, ...); the amount of
water is solved from that. 'water' is everything the mouse drinks, incl. water earned in the task.
"""
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import brentq

KEY = ['subject_id', 'water_restriction_epoch_id']
MAX_HOURS_WITHOUT_WATER = 48      # hard limit: no mouse may go longer than this without water
WARN_HOURS = 12                   # 'DUE SOON' when the deadline is closer than this
MIN_INTERVAL_H, MAX_INTERVAL_H = 12, 72   # weighing intervals outside this range are not used for fitting
ACUTE_DAYS = 3                    # the first days of WR (initial drop) are not used for fitting
MODEL_TERMS = ['rel_weight', 'wr_start_weight', 'intake', 'elapsed_h', 'days_on_wr', 'prev_change_24h']
OUTLIER_Z, GAIN_G, SPIKE_G = 4, 0.5, 1.0  # outlier rules, see flag_outliers
MIN_LONG_INTERVALS = 2            # epochs need this many intervals > 36 h for their own hourly rate
MAX_WATER_ML = 8.0                # amounts are searched in 0..MAX_WATER_ML
FORECAST_HORIZONS_H = (24, 48)    # Water Restriction tab: forecasts this long after the latest watering (+ now)

# environment (holding-room sensors, notebook section 14)
ENV_LOCAL_TZ = 'Europe/Budapest'  # sensor readings are stored as UTC, weighings in local time
LIGHTS_ON_LUX = 100               # an hour counts as 'lights on' above this average
MIN_ENV_COVERAGE = 0.8            # an interval needs sensor data for this share of its hours
ENV_FORECAST_H = 24               # forecast for the coming interval = mean of the last 24 h of readings
ENV_STALE_H = 48                  # readings older than this are not used as forecast (average conditions instead)
MIN_ENV_INTERVALS = 50            # environment corrections need this many intervals with sensor data
ENV_FEATURES = ['holding_temp', 'holding_rh', 'light_frac', 'offschedule_h']
ENV_MODEL_TERMS = {'interval_rh': ['holding_rh'], 'interval_env': ENV_FEATURES}

STATUS_COLORS = {'OVERDUE': '#ff9999', 'DUE SOON': '#ffcc80', 'water today': '#fff3b0', 'ok': '#c8e6c9'}

# model key -> (label, description)
MODELS = {
    'interval': ('Mixed model: loss per interval + mouse hourly rate (recommended)',
                 'loss_g ~ hours + intake + % baseline + baseline weight + days on WR + previous change + sex + genotype, '
                 "random intercept per mouse, plus the mouse's own (shrunk) loss per hour. "
                 'Best next-weight prediction in the notebook (section 8.2).'),
    'loss24': ('Mixed model: loss per 24 h',
               'loss_24h ~ same predictors, random intercept per mouse; the loss is assumed proportional to time '
               '(notebook section 5).'),
    'pooled': ('Pooled linear: loss = a + c·water + r·hours',
               'One fit for all mice, no mouse-specific terms.'),
    'past_mean': ("Mouse's past mean loss",
                  "The mouse's mean loss per 24 h so far, scaled to the hours; ignores the amount of water."),
    'interval_rh': ('Mixed model + holding-room humidity',
                    'The recommended model plus a correction for the holding-room humidity (higher humidity = '
                    'less loss), fitted on the intervals with sensor data (notebook section 14). The coming '
                    'interval uses the mean humidity of the last 24 h, or average conditions if the sensor '
                    'data are older than 2 days.'),
    'interval_env': ('Mixed model + holding-room humidity, temperature, light',
                     'As above, with the holding-room temperature, the share of the interval with lights on and '
                     'off-schedule light hours as well.'),
}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_measurements(lab):
    """All weighings of all WR epochs with the epoch, subject and genotype, plus derived quantities."""
    raw = (lab.WaterRestriction.WaterRestrictionLog * lab.WaterRestriction
           * lab.Subject.proj('sex', 'date_of_birth', 'institute_id')).fetch(format='frame').reset_index()
    wr_end = pd.DataFrame(lab.WaterRestrictionEnd.fetch(as_dict=True), columns=KEY + ['wr_end_date'])
    raw = raw.merge(wr_end, on=KEY, how='left')
    lineage = pd.DataFrame((lab.Subject.Lineage & lab.WaterRestriction).fetch(as_dict=True),
                           columns=['subject_id', 'mouse_line', 'zygosity'])
    genotype = lineage.groupby('subject_id')['mouse_line'].agg(lambda x: ' × '.join(sorted(x))).rename('genotype')
    raw = raw.merge(genotype, on='subject_id', how='left')
    raw['genotype'] = raw['genotype'].fillna('unknown')
    return prepare_measurements(raw)


def prepare_measurements(raw):
    m = raw.copy()
    for col in ['weight', 'weight_after_watering', 'water_given', 'water_earned', 'wr_start_weight']:
        m[col] = pd.to_numeric(m[col], errors='coerce').astype(float)
    for col in ['log_datetime', 'wr_start_date', 'wr_end_date', 'date_of_birth']:
        m[col] = pd.to_datetime(m[col])
    m['notes'] = m['notes'].fillna('') if 'notes' in m else ''
    m['epoch'] = m['subject_id'] + ' ' + m['water_restriction_epoch_id']
    m['days_on_wr'] = (m['log_datetime'] - m['wr_start_date']).dt.total_seconds() / 86400
    m['age_days'] = (m['log_datetime'] - m['date_of_birth']).dt.days
    m['rel_weight'] = 100 * m['weight'] / m['wr_start_weight']
    m['intake_measured'] = m['weight_after_watering'] - m['weight']
    m['intake'] = m['intake_measured'].fillna(m['water_given'].fillna(0) + m['water_earned'].fillna(0))
    return m.sort_values(['epoch', 'log_datetime']).reset_index(drop=True)


def load_behavior_days(experiment):
    """Behavior per subject and day: rewarded (hit) trials, all trials and the time spent on the task.

    Time on task of a session = end of its last trial - start of its first trial; sessions of the same
    day are summed (water is logged per day). 'start' is the start of the day's first session.
    """
    columns = ['subject_id', 'date', 'start', 'n_sessions', 'n_trials', 'n_rewarded', 'behavior_min']
    sessions = (experiment.Session.aggr(experiment.SessionTrial, n_trials='count(*)', t_first='min(trial_start_time)',
                                        t_last='max(trial_end_time)')
                .fetch(format='frame').reset_index())
    if not len(sessions):
        return pd.DataFrame(columns=columns)
    hits = (experiment.Session.aggr(experiment.BehaviorTrial & {'outcome': 'hit'}, n_rewarded='count(*)')
            .fetch(format='frame').reset_index())
    info = experiment.Session.proj('session_date', 'session_time').fetch(format='frame').reset_index()
    s = (sessions.merge(info, on=['subject_id', 'session'])
         .merge(hits, on=['subject_id', 'session'], how='left'))
    s['n_rewarded'] = s['n_rewarded'].fillna(0).astype(int)
    s['n_trials'] = s['n_trials'].astype(int)
    s['behavior_min'] = (s['t_last'].astype(float) - s['t_first'].astype(float)) / 60
    s['date'] = pd.to_datetime(s['session_date'])
    s['start'] = s['date'] + pd.to_timedelta(s['session_time'])
    days = (s.groupby(['subject_id', 'date'])
            .agg(start=('start', 'min'), n_sessions=('session', 'size'), n_trials=('n_trials', 'sum'),
                 n_rewarded=('n_rewarded', 'sum'), behavior_min=('behavior_min', 'sum'))
            .reset_index())
    return days[columns].sort_values(['subject_id', 'start']).reset_index(drop=True)


def behavior_by_epoch(meas, behavior, epochs):
    """The rows of load_behavior_days that fall within each WR epoch (start date to end date, or today),
    with the epoch and the days on WR at the session start."""
    if behavior is None or not len(behavior):
        return pd.DataFrame(columns=['epoch', 'days_on_wr'] + list(getattr(behavior, 'columns', [])))
    ep = meas.drop_duplicates('epoch').set_index('epoch')
    parts = []
    for epoch in epochs:
        if epoch not in ep.index:
            continue
        e = ep.loc[epoch]
        b = behavior[(behavior['subject_id'] == e['subject_id']) & (behavior['date'] >= e['wr_start_date'])]
        if pd.notna(e['wr_end_date']):
            b = b[b['date'] <= e['wr_end_date']]
        parts.append(b.assign(epoch=epoch,
                              days_on_wr=(b['start'] - e['wr_start_date']).dt.total_seconds() / 86400))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['epoch', 'days_on_wr'] + list(behavior.columns))


def add_interval_features(meas):
    """Pair every weighing with the next (and the previous) one of the same epoch."""
    m = meas.copy()
    grp = m.groupby('epoch')
    m['t_next'] = grp['log_datetime'].shift(-1)
    m['weight_next'] = grp['weight'].shift(-1)
    m['weight_prev'] = grp['weight'].shift(1)
    prev_h = (m['log_datetime'] - grp['log_datetime'].shift(1)).dt.total_seconds() / 3600
    m['elapsed_h'] = (m['t_next'] - m['log_datetime']).dt.total_seconds() / 3600
    m['loss_g'] = m['weight_after_watering'] - m['weight_next']
    m['loss_24h'] = m['loss_g'] * 24 / m['elapsed_h']
    m['net_change_24h'] = (m['weight_next'] - m['weight']) * 24 / m['elapsed_h']
    m['prev_change_24h'] = (m['weight'] - m['weight_prev']) * 24 / prev_h
    return m


def active_epochs(meas, now=None, institute=None):
    """Epochs that have not ended before today (the end date itself is still a WR day)."""
    now = pd.Timestamp.now() if now is None else now
    ep = meas.drop_duplicates('epoch')
    active = ep['wr_end_date'].isna() | (ep['wr_end_date'] >= now.normalize())
    if institute is not None:
        active &= ep['institute_id'] == institute
    return ep[active]


def water_status(meas, now=None, institute=None, max_hours=MAX_HOURS_WITHOUT_WATER, warn_hours=WARN_HOURS):
    """One row per active WR epoch: last weighing, last water, the 24 h routine time and the hard deadline.

    A weighing counts as watering if the mouse got water (after-watering weight > weight, or
    water given + earned > 0). Without any watering yet, the clock runs from the WR start date (00:00).
    """
    now = pd.Timestamp.now() if now is None else now
    rows = []
    for _, ep in active_epochs(meas, now, institute).iterrows():
        g = meas[meas['epoch'] == ep['epoch']]
        watered = g[g['intake'] > 0]
        last_log = g.iloc[-1]
        if len(watered):
            last_water, last_amount = watered['log_datetime'].iloc[-1], watered['intake'].iloc[-1]
        else:
            last_water, last_amount = pd.Timestamp(ep['wr_start_date']), np.nan
        deadline = last_water + pd.Timedelta(hours=max_hours)
        hours_left = (deadline - now).total_seconds() / 3600
        routine = last_water + pd.Timedelta(hours=24)
        status = ('OVERDUE' if hours_left < 0 else 'DUE SOON' if hours_left < warn_hours
                  else 'water today' if now >= routine else 'ok')
        rows.append({
            'epoch': ep['epoch'], 'subject_id': ep['subject_id'], 'status': status,
            'last weighing': last_log['log_datetime'],
            'last weight (% baseline)': round(last_log['rel_weight'], 1),
            'last water': last_water,
            'last amount (g)': last_amount,
            'hours since water': round((now - last_water).total_seconds() / 3600, 1),
            'routine (24 h)': routine,
            'deadline': deadline,
            'hours to deadline': round(hours_left, 1),
        })
    columns = ['epoch', 'subject_id', 'status', 'last weighing', 'last weight (% baseline)', 'last water',
               'last amount (g)', 'hours since water', 'routine (24 h)', 'deadline', 'hours to deadline']
    status = pd.DataFrame(rows, columns=columns)
    dates = ['last weighing', 'last water', 'routine (24 h)', 'deadline']
    status = status.astype({c: 'datetime64[ns]' for c in dates})   # still dates when no mouse is on water restriction
    return status.sort_values('hours to deadline').reset_index(drop=True)


def flag_outliers(feat, intervals):
    """Mark intervals whose loss is implausible (see notebook section 8.1): robust residual |z| > OUTLIER_Z,
    weight gained after watering (> GAIN_G g: water not logged?), or a spike weighing (>= SPIKE_G g from
    both neighbours, same direction)."""
    f = feat.sort_values(['epoch', 'log_datetime'])
    jump_in, jump_out = f['weight'] - f['weight_prev'], f['weight_next'] - f['weight']
    spike = (np.sign(jump_in) != np.sign(jump_out)) & (jump_in.abs() >= SPIKE_G) & (jump_out.abs() >= SPIKE_G)
    spike_next = spike.groupby(f['epoch']).shift(-1, fill_value=False)
    d = intervals.copy()
    robust = smf.rlm('loss_g ~ intake + elapsed_h + rel_weight + wr_start_weight', d).fit()
    resid = d['loss_g'] - robust.predict(d)
    d['resid_z'] = (resid - resid.median()) / (1.4826 * (resid - resid.median()).abs().median())
    d['outlier'] = (spike.reindex(d.index).fillna(False) | spike_next.reindex(d.index).fillna(False)
                    | (d['loss_g'] < -GAIN_G) | (d['resid_z'].abs() > OUTLIER_Z))
    return d


def fit_mixed(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return smf.mixedlm(formula, data=data, groups=data['subject_id']).fit()


def predict_mixed(result, data):
    """Fixed effects + the mouse's own random intercept (0 for mice not in the training data)."""
    random_intercept = data['subject_id'].map({s: re.iloc[0] for s, re in result.random_effects.items()}).fillna(0.0)
    return np.asarray(result.predict(data)) + random_intercept.to_numpy()


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

def sensor_location(placement):
    """'holding room', 'behavior room', 'box <rig>' or 'other', from a row of EnvSensor.EnvSensorPlacement."""
    description = str(placement['location_description']).lower()
    if isinstance(placement['rig'], str) and placement['rig']:
        return f"box {placement['rig']}"
    if 'holding' in description:
        return 'holding room'
    if 'behavior room' in description or 'behaviour room' in description:
        return 'behavior room'
    return 'other'


def standard_hour(index):
    """Hour of day in standard time (UTC+1, no summer time) for a local-time index: the holding-room light
    timer keeps standard time, so in local time its schedule moves by an hour at the summer-time switches."""
    aware = pd.DatetimeIndex(index).tz_localize(ENV_LOCAL_TZ, ambiguous=True, nonexistent='shift_forward')
    return aware.tz_convert('Etc/GMT-1').hour


PLACEMENT_COLUMNS = ['placement_date', 'location', 'building', 'room', 'rig', 'location_description']


def load_placements(environment):
    """EnvSensor.EnvSensorPlacement with the location category (sensor_location) and a label
    '<building> <room>: <location description>'."""
    p = environment.EnvSensor.EnvSensorPlacement.fetch(format='frame').reset_index()
    if not len(p):
        return pd.DataFrame(columns=['sensor_id', 'institute_id', 'label', 'placement_comment'] + PLACEMENT_COLUMNS)
    p['location'] = p.apply(sensor_location, axis=1)
    p['placement_date'] = pd.to_datetime(p['placement_date']).astype('datetime64[ns]')
    p['label'] = (p['building'].astype(str) + ' ' + p['room'].astype(str) + ': '
                  + p['location_description'].astype(str).str.strip())
    return p.sort_values(['sensor_id', 'placement_date']).reset_index(drop=True)


def load_sensor_readings(environment, channels=('Temperature', 'Humidity', 'Light'), placements=None):
    """Hourly sensor readings in local time (column local_time), each with the sensor's placement at that time.

    Readings before a sensor's first placement go to that first placement (some placement dates are typos in
    the future); readings of sensors without any placement are dropped.
    """
    raw = (environment.EnvSensorRecording.Channel
           & [{'channel_name': c} for c in channels]).fetch(format='frame').reset_index()
    placements = load_placements(environment) if placements is None else placements
    if not len(raw) or not len(placements):
        return raw.assign(local_time=pd.Series(dtype='datetime64[ns]'),
                          **{c: pd.Series(dtype=object) for c in PLACEMENT_COLUMNS + ['label']})
    raw['local_time'] = (pd.to_datetime(raw['recording_datetime']).dt.tz_localize('UTC')
                         .dt.tz_convert(ENV_LOCAL_TZ).dt.tz_localize(None).astype('datetime64[ns]'))
    for col in ['value_avg', 'value_min', 'value_max']:
        raw[col] = raw[col].astype(float)
    keep = PLACEMENT_COLUMNS + ['label']
    located = []
    for sensor, g in raw.groupby('sensor_id'):
        p = placements[placements['sensor_id'] == sensor]
        if not len(p):
            continue
        g = g.sort_values('local_time')
        at = pd.merge_asof(g[['local_time']], p[keep], left_on='local_time', right_on='placement_date',
                           direction='backward')
        first = at['placement_date'].isna()
        at.loc[first, keep] = p[keep].iloc[[0] * int(first.sum())].to_numpy()
        located.append(pd.concat([g.reset_index(drop=True), at[keep].reset_index(drop=True)], axis=1))
    return pd.concat(located, ignore_index=True) if located else raw.iloc[:0].assign(**{c: [] for c in keep})


def load_environment(environment, location='holding room'):
    """Hourly conditions at `location` in local time: temperature, humidity, the share of the hour with the
    lights on, and whether the light differed from the usual schedule (1 = off-schedule; the schedule is taken
    per hour of standard time, see standard_hour).

    Each reading is assigned to the sensor's placement at that time; readings before a sensor's first
    placement go to that first placement (some placement dates are typos in the future).
    """
    columns = ['holding_temp', 'holding_rh', 'light_on', 'off_schedule']
    raw = load_sensor_readings(environment, channels=('Temperature', 'Humidity', 'Light'))
    here = raw[raw['location'] == location]
    if not len(here):
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([]))
    hourly = (here.pivot_table(index='local_time', columns='channel_name', values='value_avg', aggfunc='mean')
              .reindex(columns=['Temperature', 'Humidity', 'Light']).asfreq('h'))
    light = hourly['Light']
    on_level = light[light > LIGHTS_ON_LUX].median()
    light_on = (light / on_level).clip(0, 1) if np.isfinite(on_level) else light * np.nan
    hour = standard_hour(light_on.index)
    usual = light_on.groupby(hour).median().round()
    off = ((light_on - hour.map(usual).to_numpy()).abs() > 0.5).astype(float).where(light_on.notna())
    return pd.DataFrame({'holding_temp': hourly['Temperature'], 'holding_rh': hourly['Humidity'],
                         'light_on': light_on, 'off_schedule': off})


def add_environment_features(intervals, env):
    """Mean holding-room conditions over each interval [log_datetime, t_next): holding_temp, holding_rh,
    light_frac (share of the hours with lights on) and offschedule_h (hours of off-schedule light).
    NaN where the sensors cover less than MIN_ENV_COVERAGE of the interval."""
    d = intervals.copy()
    for col in ENV_FEATURES:
        d[col] = np.nan
    if env is None or not len(env) or 't_next' not in d:
        return d
    ok = d['t_next'].notna().to_numpy()
    start = d.loc[ok, 'log_datetime'].dt.floor('h')
    end = d.loc[ok, 't_next'].dt.floor('h')
    i0, i1 = env.index.searchsorted(start), env.index.searchsorted(end)
    n_hours = np.maximum(((end - start).dt.total_seconds() / 3600).to_numpy(), 1)
    for source, target in [('holding_temp', 'holding_temp'), ('holding_rh', 'holding_rh'),
                           ('light_on', 'light_frac'), ('off_schedule', 'offschedule_frac')]:
        v = env[source].to_numpy(dtype=float)
        have = ~np.isnan(v)
        csum = np.concatenate([[0.0], np.cumsum(np.where(have, v, 0.0))])
        cnt = np.concatenate([[0], np.cumsum(have)])
        n = cnt[i1] - cnt[i0]
        mean = np.where(n > 0, (csum[i1] - csum[i0]) / np.maximum(n, 1), np.nan)
        d.loc[ok, target] = np.where(n / n_hours >= MIN_ENV_COVERAGE, mean, np.nan)
    d['offschedule_h'] = d.pop('offschedule_frac') * d['elapsed_h']
    return d


# ---------------------------------------------------------------------------
# planner
# ---------------------------------------------------------------------------

def model_settings():
    """The constants a fit depends on, stored with every fit."""
    return {'MIN_INTERVAL_H': MIN_INTERVAL_H, 'MAX_INTERVAL_H': MAX_INTERVAL_H, 'ACUTE_DAYS': ACUTE_DAYS,
            'OUTLIER_Z': OUTLIER_Z, 'GAIN_G': GAIN_G, 'SPIKE_G': SPIKE_G, 'MIN_LONG_INTERVALS': MIN_LONG_INTERVALS,
            'MODEL_TERMS': list(MODEL_TERMS), 'MIN_ENV_COVERAGE': MIN_ENV_COVERAGE, 'LIGHTS_ON_LUX': LIGHTS_ON_LUX,
            'MIN_ENV_INTERVALS': MIN_ENV_INTERVALS, 'ENV_MODEL_TERMS': {k: list(v) for k, v in ENV_MODEL_TERMS.items()}}


# --- model states: plain dicts (numbers, strings) from which predictions are computed; storable in DataJoint ---

def _mixed_state(formula, data):
    """Fit a mixed model (random intercept per mouse) and keep what prediction needs."""
    res = fit_mixed(formula, data)
    terms = re.findall(r'standardize\((\w+)\)', formula)
    return {'formula': formula,
            'fixed': {k: float(v) for k, v in res.fe_params.items()},
            'random': {str(s): float(r.iloc[0]) for s, r in res.random_effects.items()},
            # patsy's standardize() uses the mean and the SD (ddof=0) of the fitting data
            'scales': {t: [float(data[t].mean()), float(data[t].std(ddof=0))] for t in terms},
            'mouse_var': float(res.cov_re.iloc[0, 0]), 'residual_var': float(res.scale)}


def _design_column(name, rows, scales):
    if name == 'Intercept':
        return np.ones(len(rows))
    if name.startswith('standardize('):
        term = name[len('standardize('):-1]
        mean, sd = scales[term]
        return (rows[term].to_numpy(dtype=float) - mean) / sd
    if name.startswith('C('):   # treatment-coded level, e.g. "C(sex)[T.M]"
        column = re.match(r'C\((\w+)', name).group(1)
        level = name[name.rindex('[T.') + 3:-1]
        return (rows[column].astype(str) == level).to_numpy(dtype=float)
    return rows[name].to_numpy(dtype=float)


def _mixed_predict(mixed, rows):
    """Fixed effects + the mouse's random intercept (0 for mice not in the fit)."""
    pred = np.zeros(len(rows))
    for name, coef in mixed['fixed'].items():
        pred += coef * _design_column(name, rows, mixed['scales'])
    return pred + rows['subject_id'].map(mixed['random']).fillna(0.0).to_numpy(dtype=float)


def _hourly_rates(clean):
    """Per-epoch loss per hour, shrunk toward the population (empirical Bayes; notebook section 8.3)."""
    pop_rate = float(smf.ols('loss_g ~ intake + elapsed_h', clean).fit().params['elapsed_h'])
    rates = {}
    for epoch, g in clean.groupby('epoch'):
        if (g['elapsed_h'] > 36).sum() >= MIN_LONG_INTERVALS and len(g) >= 8:
            fit = smf.ols('loss_g ~ intake + elapsed_h', g).fit()
            rates[epoch] = (fit.params['elapsed_h'], fit.bse['elapsed_h'])
    rates = pd.DataFrame(rates, index=['rate', 'se']).T
    if len(rates) < 2:
        return {}, pop_rate
    between_var = max(rates['rate'].var() - (rates['se'] ** 2).mean(), 1e-6)
    w = between_var / (between_var + rates['se'] ** 2)
    return {e: float(r) for e, r in (w * rates['rate'] + (1 - w) * pop_rate).items()}, pop_rate


def fit_model_state(model, clean):
    """Fit `model` on the clean intervals. Returns (state, training intervals actually used)."""
    if model not in MODELS:
        raise ValueError(f'unknown model {model!r}; choose from {list(MODELS)}')
    sex_levels = sorted(clean['sex'].unique())
    genotype_levels = sorted(clean['genotype'].unique())
    genotype_ref = clean['genotype'].value_counts().index[0]
    state = {'model': model, 'sex_levels': sex_levels, 'genotype_levels': genotype_levels, 'genotype_ref': genotype_ref,
             'term_medians': {k: float(v) for k, v in clean[MODEL_TERMS].median().items()},
             'max_observed_water': float(clean['intake'].quantile(0.99))}
    categorical = ((['C(sex)'] if len(sex_levels) > 1 else [])
                   + ([f"C(genotype, Treatment(reference='{genotype_ref}'))"] if len(genotype_levels) > 1 else []))
    rest = ' + '.join([f'standardize({t})' for t in MODEL_TERMS if t != 'elapsed_h'] + categorical)
    used = clean
    if model == 'interval' or model in ENV_MODEL_TERMS:
        state['rates'], state['pop_rate'] = _hourly_rates(clean)
        formula, state['env_terms'] = f'loss_g ~ elapsed_h + {rest}', []
        if model in ENV_MODEL_TERMS:
            x = clean.dropna(subset=ENV_MODEL_TERMS[model])
            terms = [t for t in ENV_MODEL_TERMS[model] if x[t].std() > 0]
            if len(x) >= MIN_ENV_INTERVALS and x['subject_id'].nunique() >= 3 and terms:
                used, state['env_terms'] = x, terms
                state['env_means'] = {t: float(x[t].mean()) for t in terms}
                formula += ''.join(f' + standardize({t})' for t in terms)
            else:
                state['note'] = 'too few intervals with sensor data: equals the recommended model'
        state['mixed'] = _mixed_state(formula, used)
    elif model == 'loss24':
        state['mixed'] = _mixed_state('loss_24h ~ ' + ' + '.join([f'standardize({t})' for t in MODEL_TERMS] + categorical), clean)
    elif model == 'pooled':
        state['pooled'] = {k: float(v) for k, v in smf.ols('loss_g ~ intake + elapsed_h', clean).fit().params.items()}
    elif model == 'past_mean':
        state['past_mean_loss'] = {e: float(v) for e, v in clean.groupby('epoch')['loss_24h'].mean().items()}
        state['pop_mean_loss'] = float(clean['loss_24h'].mean())
    return state, used


def predict_state(state, rows):
    """Weight lost (g) from watering to the next weighing, for interval rows with all predictor columns."""
    rows = rows.copy()
    rows.loc[~rows['sex'].isin(state['sex_levels']), 'sex'] = state['sex_levels'][0]
    rows.loc[~rows['genotype'].isin(state['genotype_levels']), 'genotype'] = state['genotype_ref']
    hours = rows['elapsed_h'].to_numpy(dtype=float)
    if 'rates' in state:                     # interval models: fitted at 24 h + the mouse's hourly rate
        at24 = rows.assign(elapsed_h=24.0)
        for t in state['env_terms']:         # missing environment = the fit's average conditions
            at24[t] = at24[t].fillna(state['env_means'][t])
        rate = rows['epoch'].map(state['rates']).fillna(state['pop_rate']).to_numpy(dtype=float)
        return _mixed_predict(state['mixed'], at24) + rate * (hours - 24)
    if 'mixed' in state:                     # loss per 24 h
        return _mixed_predict(state['mixed'], rows) * hours / 24
    if 'pooled' in state:
        p = state['pooled']
        return p['Intercept'] + p['intake'] * rows['intake'].to_numpy(dtype=float) + p['elapsed_h'] * hours
    return rows['epoch'].map(state['past_mean_loss']).fillna(state['pop_mean_loss']).to_numpy(dtype=float) * hours / 24


def _training_keys(used):
    return {'subject_id': used['subject_id'].astype(str).tolist(),
            'water_restriction_epoch_id': used['water_restriction_epoch_id'].astype(str).tolist(),
            'log_datetime': used['log_datetime'].dt.strftime('%Y-%m-%d %H:%M:%S').tolist()}


def _accuracy_summary(pred, model):
    err = pred[model] - pred['weight_next']
    with_env = pred[ENV_FEATURES].notna().all(axis=1)
    return {'intervals': int(err.notna().sum()), 'MAE (g)': float(err.abs().mean()),
            'MAE (% baseline)': float((100 * err.abs() / pred['wr_start_weight']).mean()),
            'RMSE (g)': float(np.sqrt((err ** 2).mean())), 'bias (g)': float(err.mean()),
            'MAE, intervals with sensor data (g)': float(err[with_env].abs().mean()),
            'intervals with sensor data': int(with_env.sum())}


class WaterPlanner:
    """Water restriction models and 'how much water?' questions.

    planner = WaterPlanner(lab)
    planner.predict_next('interval', 'M033 WR01', weight=21.3, water=1.0, hours=24)
    planner.water_for_target('interval', 'M033 WR01', weight=21.3, target_weight=20.0, hours=24)
    planner.fit_and_store('interval')   # refit on the current data, validate, save to DataJoint
    planner.evaluate()                  # forward-in-time accuracy of every model (about a minute)

    The weighings are always loaded fresh. The model parameters are the latest fit stored in
    behavior_analysis.WaterModelFit, if there is one (use_stored=True); otherwise the model is fitted on the
    current data, in memory only, until fit_and_store saves it.
    """

    def __init__(self, lab, now=None, environment=None, use_stored=True):
        self.now = pd.Timestamp.now() if now is None else now
        self.meas = load_measurements(lab)
        self.env, self.env_error = None, None
        try:
            if environment is None:
                from ndnf_pipeline import environment
            self.env = load_environment(environment)
        except Exception as exc:          # no environment schema / no access: the models without it still work
            self.env_error = str(exc)
        self.feat = add_environment_features(add_interval_features(self.meas), self.env)
        iv = self.feat[self.feat['elapsed_h'].between(MIN_INTERVAL_H, MAX_INTERVAL_H)
                       & (self.feat['days_on_wr'] >= ACUTE_DAYS)]
        iv = iv[iv['loss_24h'].notna()].dropna(subset=MODEL_TERMS)
        self.intervals = flag_outliers(self.feat, iv)
        self.clean = self.intervals[~self.intervals['outlier']].copy()
        self.max_observed_water = float(self.clean['intake'].quantile(0.99))
        self.term_medians = self.clean[MODEL_TERMS].median()
        self.accuracy, self.accuracy_predictions = None, None
        self.env_forecast, self.env_note = self._env_forecast()

        self.fit_table, self.store_error = None, None
        try:
            from ndnf_pipeline import behavior_analysis
            self.fit_table = behavior_analysis.WaterModelFit
        except Exception as exc:
            self.store_error = str(exc)
        self.states, self.fit_info = {}, {}
        if use_stored and self.fit_table is not None:
            self._load_stored()
        for model in MODELS:                  # anything not stored yet: fit now, in memory
            if model not in self.states:
                self._fit_now(model)

    # --- fitting and storage ---
    def _fit_now(self, model):
        state, used = fit_model_state(model, self.clean)
        self.states[model] = state
        self.fit_info[model] = {'source': 'fitted now, not saved', 'fit_datetime': self.now,
                                'data_until': used['t_next'].max(), 'n_intervals': len(used),
                                'n_mice': used['subject_id'].nunique(), 'accuracy': None}
        return state, used

    def _load_stored(self):
        keys = pd.DataFrame(self.fit_table.fetch('water_model', 'fit_datetime', as_dict=True),
                            columns=['water_model', 'fit_datetime'])
        for model, g in keys.groupby('water_model'):
            if model not in MODELS:
                continue
            key = {'water_model': model, 'fit_datetime': g['fit_datetime'].max()}
            row = (self.fit_table & key).proj('data_until', 'n_intervals', 'n_mice', 'parameters', 'accuracy').fetch1()
            row.pop('water_model')
            self.states[model] = row.pop('parameters')
            self.fit_info[model] = {'source': 'DataJoint', **row,
                                    'fit_datetime': pd.Timestamp(row['fit_datetime']),
                                    'data_until': pd.Timestamp(row['data_until'])}

    def fit_and_store(self, model, evaluate=True, freq='D'):
        """Refit `model` on the current data, validate it forward in time (if evaluate) and save the fit as a
        new row of behavior_analysis.WaterModelFit (with the code version in analysis_log.ExecutionLog)."""
        state, used = self._fit_now(model)
        accuracy = None
        if evaluate:
            forward = self._forward_predictions([model], freq)
            accuracy = _accuracy_summary(forward, model)
            accuracy['refit'] = {'D': 'daily', 'W': 'weekly'}.get(freq, freq)
            # every forward prediction (next weight, g), so the GUI can show the model against the data
            accuracy['forward_predictions'] = {
                'epoch': forward['epoch'].astype(str).tolist(),
                'log_datetime': forward['log_datetime'].dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
                'weight_next': forward[model].astype(float).tolist()}
            self.fit_info[model]['accuracy'] = accuracy
        if self.fit_table is None:
            raise RuntimeError(f'cannot save the fit: behavior_analysis is not available ({self.store_error})')
        execution_log_id = None
        try:
            from ndnf_pipeline import analysis_log
            execution_log_id = analysis_log.log_execution(f'water_restriction_model.fit_and_store({model!r})')
        except Exception as exc:
            warnings.warn(f'execution not logged: {exc}')
        fitted = pd.Timestamp.now().floor('s')
        self.fit_table.insert1({
            'water_model': model, 'fit_datetime': fitted.to_pydatetime(),
            'model_label': MODELS[model][0], 'model_description': MODELS[model][1][:2000],
            'formula': state.get('mixed', {}).get('formula', ''), 'settings': model_settings(),
            'data_until': used['t_next'].max().to_pydatetime(), 'n_intervals': len(used),
            'n_mice': int(used['subject_id'].nunique()), 'training_intervals': _training_keys(used),
            'parameters': state, 'accuracy': accuracy, 'execution_log_id': execution_log_id})
        self.fit_info[model].update(source='DataJoint', fit_datetime=fitted)
        return self.fit_info[model]

    def staleness(self, model):
        """(age in days, one-line description) of the model's fit, relative to the current data."""
        info = self.fit_info[model]
        age_days = (self.now - info['fit_datetime']).total_seconds() / 86400
        newer = self.clean[self.clean['t_next'] > info['data_until']]
        fitted_mice = set(self.states[model].get('mixed', {}).get('random', {}))
        active = {e.split()[0] for e in self.epochs()}
        missing = sorted(active - fitted_mice) if fitted_mice else []
        if info['source'] != 'DataJoint':
            text = f"fitted now on {info['n_intervals']} intervals (not saved)"
        else:
            age = f'{age_days:.0f} days old' if age_days >= 1 else f'{age_days * 24:.0f} h old'
            text = (f"{age} (fitted {info['fit_datetime']:%Y-%m-%d %H:%M} on {info['n_intervals']} intervals of "
                    f"{info['n_mice']} mice, data until {info['data_until']:%m-%d})")
        text += f'; {len(newer)} newer intervals'
        if missing:
            text += f"; active mice without own terms: {', '.join(missing)}"
        return age_days if info['source'] == 'DataJoint' else np.nan, text

    def accuracy_table(self):
        """Forward-validated accuracy of every model, as stored with its fit (NaN where not evaluated)."""
        rows = []
        for model, (label, _) in MODELS.items():
            info = self.fit_info.get(model, {})
            acc = info.get('accuracy') or {}
            rows.append({'model': label, 'key': model,
                         'fitted': info['fit_datetime'].strftime('%Y-%m-%d') if info.get('source') == 'DataJoint' else 'not saved',
                         **{k: acc.get(k, np.nan) for k in ['MAE (g)', 'MAE (% baseline)', 'bias (g)', 'intervals']}})
        return pd.DataFrame(rows)

    def _env_forecast(self):
        """Environment values for the coming interval, and a note on what they are based on."""
        env = None if self.env is None else self.env.dropna(how='all')
        if env is None or not len(env):
            return {}, f"No holding-room sensor data{f' ({self.env_error})' if self.env_error else ''}: the environment models assume average conditions."
        last = env.index.max()
        age_h = (self.now - last).total_seconds() / 3600
        if age_h > ENV_STALE_H:
            return {}, (f'Latest holding-room reading {last:%Y-%m-%d %H:%M} ({age_h / 24:.0f} days ago): the environment '
                        f'models assume average conditions.')
        recent = env.loc[last - pd.Timedelta(hours=ENV_FORECAST_H - 1):last]
        forecast = {'holding_temp': recent['holding_temp'].mean(), 'holding_rh': recent['holding_rh'].mean(),
                    'light_frac': self.env['light_on'].iloc[-24 * 7:].mean(), 'offschedule_h': 0.0}
        return forecast, (f"Holding room, last {ENV_FORECAST_H} h (until {last:%m-%d %H:%M}): "
                          f"{forecast['holding_temp']:.1f} °C, {forecast['holding_rh']:.0f} % humidity.")

    # --- inputs ---
    def epochs(self, active_only=True, institute=None):
        ep = active_epochs(self.meas, self.now, institute) if active_only else self.meas.drop_duplicates('epoch')
        return sorted(ep['epoch'])

    def latest(self, epoch):
        """The epoch's latest weighing (a row of feat)."""
        return self.feat[self.feat['epoch'] == epoch].iloc[-1]

    def baseline(self, epoch):
        return float(self.latest(epoch)['wr_start_weight'])

    def _row(self, epoch, weight, water, hours, days_ahead=0.0, prev_change_24h=None):
        """Predictor row for an interval of this epoch starting at `weight`, `days_ahead` after its latest weighing."""
        g = self.feat[self.feat['epoch'] == epoch]
        row = g.iloc[[-1]].copy()
        for col in MODEL_TERMS:
            row[col] = row[col].fillna(g[col].median()).fillna(self.term_medians[col])
        row['weight'] = weight
        row['rel_weight'] = 100 * weight / row['wr_start_weight']
        row['intake'] = water
        row['elapsed_h'] = hours
        row['days_on_wr'] = row['days_on_wr'] + days_ahead
        if prev_change_24h is not None:
            row['prev_change_24h'] = prev_change_24h
        for col in ENV_FEATURES:            # NaN = average conditions (no correction)
            row[col] = self.env_forecast.get(col, np.nan)
        return row

    # --- predictions ---
    def predict_loss_rows(self, model, rows):
        """Weight lost (g) from watering to the next weighing, for interval rows with all predictor columns."""
        if model not in self.states:
            raise ValueError(f'unknown model {model!r}; choose from {list(MODELS)}')
        return predict_state(self.states[model], rows)

    def predict_loss(self, model, epoch, weight, water, hours, **row_kwargs):
        """Weight lost (g) between watering and the next weighing `hours` later."""
        return float(self.predict_loss_rows(model, self._row(epoch, weight, water, hours, **row_kwargs))[0])

    # --- how good is each model? ---
    def _forward_predictions(self, models, freq='D', min_train=30, min_mice=3):
        """Every `freq` period, fit the models on the clean intervals that had ended before the period started,
        then predict the period's clean intervals (next weight, g)."""
        clean = self.clean
        period_start = clean['log_datetime'].dt.to_period(freq).dt.start_time
        out = []
        for start, test in clean.groupby(period_start):
            train = clean[clean['t_next'] <= start]
            if len(train) < min_train or train['subject_id'].nunique() < min_mice:
                continue
            pred = test[['epoch', 'log_datetime', 'weight_after_watering', 'weight_next', 'wr_start_weight']
                        + ENV_FEATURES].copy()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                for m in models:
                    state, _ = fit_model_state(m, train)
                    pred[m] = test['weight_after_watering'].to_numpy() - predict_state(state, test)
            out.append(pred)
        if not out:
            raise ValueError('not enough data for a forward validation')
        return pd.concat(out)

    def evaluate(self, models=None, freq='D'):
        """Forward-in-time validation of `models` (default all). One row per model, best first; also stored as
        self.accuracy, the predictions as self.accuracy_predictions. Nothing is saved to DataJoint."""
        models = list(MODELS) if models is None else models
        pred = self._forward_predictions(models, freq)
        self.accuracy = (pd.DataFrame([{'model': MODELS[m][0], 'key': m, **_accuracy_summary(pred, m)} for m in models])
                         .sort_values('MAE (g)').reset_index(drop=True))
        self.accuracy_predictions = pred
        return self.accuracy

    def history_predictions(self, model, epochs, now=None, horizons_h=FORECAST_HORIZONS_H):
        """The model's next-weight prediction for every past interval of `epochs` it applies to (day >= ACUTE_DAYS,
        MIN_INTERVAL_H..MAX_INTERVAL_H, weight after watering logged), plus forecasts from each epoch's latest
        weighing (with the water logged there): `horizons_h` hours later, and at `now` (default: the current time,
        not the planner's) if that is within MAX_INTERVAL_H of the latest weighing.

        Columns: epoch, t (when the predicted weighing is / was), days_on_wr (at t), wr_start_weight, predicted,
        actual (NaN for the forecasts), horizon ('24 h', '48 h', 'now'; '' for past intervals) and source:
          'forward'   - predicted by the daily refits on the earlier data only (stored with the fit),
          'new data'  - predicted by the stored fit; the interval ended after the fit's data,
          'outlier'   - flagged as a putative measurement error (never used for fitting), predicted by the stored fit,
          'in-sample' - predicted by the stored fit, which was fitted on this interval (looks better than it is),
          'forecast'  - the coming weighings (see horizon).
        """
        now = pd.Timestamp.now() if now is None else now
        state, info = self.states[model], self.fit_info[model]
        iv = self.intervals[self.intervals['epoch'].isin(epochs)]
        out = pd.DataFrame({'epoch': iv['epoch'], 'log_datetime': iv['log_datetime'], 't': iv['t_next'],
                            'days_on_wr': iv['days_on_wr'] + iv['elapsed_h'] / 24,
                            'wr_start_weight': iv['wr_start_weight'], 'actual': iv['weight_next'],
                            'predicted': iv['weight_after_watering'].to_numpy() - predict_state(state, iv)})
        used = ~iv['outlier'] & (iv['t_next'] <= info['data_until'])
        out['source'] = np.where(iv['outlier'], 'outlier', np.where(used, 'in-sample', 'new data'))
        forward = (info.get('accuracy') or {}).get('forward_predictions')
        if forward:
            fwd = pd.DataFrame(forward).assign(log_datetime=lambda d: pd.to_datetime(d['log_datetime']))
            out = out.merge(fwd.rename(columns={'weight_next': 'forward'}), on=['epoch', 'log_datetime'], how='left')
            has = out['forward'].notna()
            out.loc[has, 'predicted'] = out.loc[has, 'forward']
            out.loc[has, 'source'] = 'forward'
            out = out.drop(columns='forward')
        rows = [out.drop(columns='log_datetime').assign(horizon='')]
        for epoch in epochs:
            g = self.feat[self.feat['epoch'] == epoch]
            if not len(g):
                continue
            last = g.iloc[-1]
            if pd.isna(last['water_given']) and pd.isna(last['weight_after_watering']):
                continue                      # no water logged yet at the latest weighing
            since_h = (now - last['log_datetime']).total_seconds() / 3600
            targets = [(f'{h:g} h', float(h)) for h in horizons_h]
            if 0 < since_h <= MAX_INTERVAL_H:
                targets.append(('now', since_h))
            for horizon, hours in targets:
                try:
                    predicted = self.predict_next(model, epoch, float(last['weight']), float(last['intake']), hours)
                except Exception:
                    continue
                rows.append(pd.DataFrame([{'epoch': epoch, 't': last['log_datetime'] + pd.Timedelta(hours=hours),
                                           'days_on_wr': last['days_on_wr'] + hours / 24,
                                           'wr_start_weight': last['wr_start_weight'], 'actual': np.nan,
                                           'predicted': predicted, 'source': 'forecast', 'horizon': horizon}]))
        return pd.concat(rows, ignore_index=True)

    def predict_next(self, model, epoch, weight, water, hours=24.0, **row_kwargs):
        """Expected weight (g) at the next weighing, `hours` after giving `water` ml to a mouse of `weight` g."""
        return weight + water - self.predict_loss(model, epoch, weight, water, hours, **row_kwargs)

    def water_for_target(self, model, epoch, weight, target_weight, hours=24.0, max_water=MAX_WATER_ML):
        """Water (ml) for an expected next weight of target_weight; 0 if not needed, NaN if > max_water."""
        gap = lambda x: self.predict_next(model, epoch, weight, x, hours) - target_weight
        if gap(0.0) >= 0:
            return 0.0
        if gap(max_water) < 0:
            return np.nan
        return brentq(gap, 0.0, max_water, xtol=0.01)

    def project(self, model, epoch, weight, water_per_day, days, hours_first=24.0):
        """Expected weights over consecutive days with the same water every day: the first interval is
        `hours_first` long, the following ones 24 h. Returns (hours from now, weights) incl. the start."""
        hours, weights = [0.0], [weight]
        prev_change = None
        for day in range(days):
            h = hours_first if day == 0 else 24.0
            w = self.predict_next(model, epoch, weights[-1], water_per_day, h,
                                  days_ahead=hours[-1] / 24, prev_change_24h=prev_change)
            prev_change = (w - weights[-1]) * 24 / h
            hours.append(hours[-1] + h)
            weights.append(w)
        return np.array(hours), np.array(weights)

    def daily_water_to_reach(self, model, epoch, weight, target_weight, days, hours_first=24.0, max_water=MAX_WATER_ML):
        """Same daily amount (ml) that brings the mouse to target_weight after `days` waterings."""
        gap = lambda x: self.project(model, epoch, weight, x, days, hours_first)[1][-1] - target_weight
        if gap(0.0) >= 0:
            return 0.0
        if gap(max_water) < 0:
            return np.nan
        return brentq(gap, 0.0, max_water, xtol=0.01)

    # --- the plan ---
    def plan(self, model, epochs, target_pct, hours, days=7, weights=None, earned=None, water_per_day=None):
        """One row per epoch: how much water for target_pct % of baseline `hours` after watering, and more.

        weights: optional {epoch: current weight (g)} instead of the latest logged weighing.
        earned:  optional {epoch: water already earned in the task today (ml)}, subtracted from the amount to give.
        water_per_day: optional amount (ml/day) for which the expected weight after `days` days is added.
        """
        weights, earned = weights or {}, earned or {}
        rows = []
        for epoch in epochs:
            last = self.latest(epoch)
            baseline = float(last['wr_start_weight'])
            weight = float(weights.get(epoch, last['weight']))
            target = baseline * target_pct / 100
            already = float(earned.get(epoch, 0.0) or 0.0)
            water = self.water_for_target(model, epoch, weight, target, hours)
            hold = self.water_for_target(model, epoch, target, target, 24.0)
            catch_up = self.daily_water_to_reach(model, epoch, weight, target, days, hours)
            warnings_ = []
            if hours > MAX_HOURS_WITHOUT_WATER:
                warnings_.append(f'> {MAX_HOURS_WITHOUT_WATER} h without water')
            if np.isnan(water) or water > self.max_observed_water:
                warnings_.append('more water than mice have received (extrapolation)')
            rows.append({
                'epoch': epoch,
                'weight from': 'entered' if epoch in weights else f"{last['log_datetime']:%m-%d %H:%M}",
                'weight (g)': weight,
                '% baseline': 100 * weight / baseline,
                f'total water for {target_pct:g}% in {hours:g} h (ml)': water,
                'already earned (ml)': already,
                'to give (ml)': max(water - already, 0.0) if not np.isnan(water) else np.nan,
                'maintain weight for 24 h (ml)': self.water_for_target(model, epoch, weight, weight, 24.0),
                'maintain weight for 48 h (ml)': self.water_for_target(model, epoch, weight, weight, 48.0),
                **({} if hours in (24, 48) else
                   {f'maintain weight for {hours:g} h (ml)': self.water_for_target(model, epoch, weight, weight, hours)}),
                f'hold at {target_pct:g}% (ml/day)': hold,
                f'reach {target_pct:g}% in {days} days (ml/day)': catch_up,
            })
            if water_per_day is not None:
                projected = self.project(model, epoch, weight, water_per_day, days, hours)[1][-1]
                rows[-1][f'% after {days} days with {water_per_day:g} ml/day'] = 100 * projected / baseline
            rows[-1]['warnings'] = '; '.join(warnings_)
        return pd.DataFrame(rows)


def parse_per_mouse(text, epochs):
    """'M033 21.4, M034=22.0' -> {'M033 WR01': 21.4, 'M034 WR01': 22.0}, for GUI inputs.

    A mouse is named by its subject id (its latest epoch in `epochs`) or by the epoch ('M033 WR01').
    Raises ValueError for anything it cannot read, naming the offending part.
    """
    out = {}
    for part in [p.strip() for p in (text or '').replace(';', ',').split(',') if p.strip()]:
        tokens = part.replace('=', ' ').replace(':', ' ').split()
        if len(tokens) < 2:
            raise ValueError(f'cannot read {part!r}: use e.g. "M033 21.4"')
        name, value = ' '.join(tokens[:-1]), tokens[-1]
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f'cannot read the number in {part!r}')
        matches = [e for e in epochs if e == name or e.split()[0] == name]
        if not matches:
            raise ValueError(f'{name!r} is not among the selected mice')
        out[sorted(matches)[-1]] = value
    return out
