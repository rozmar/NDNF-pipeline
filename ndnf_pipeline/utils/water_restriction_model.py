"""Water restriction: who needs water when, models of the weight change, and how much water to give.

Ported from Notebooks/water_restriction.ipynb (sections 0, 1, 3, 5, 8 and 9), where the choices are
explained and validated. Used by the GUIs (Water Status / Water Plan tabs).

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
    return pd.DataFrame(rows, columns=columns).sort_values('hours to deadline').reset_index(drop=True)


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
# planner
# ---------------------------------------------------------------------------

class WaterPlanner:
    """Fits the weight-change models on every WR epoch and answers 'how much water?' questions.

    planner = WaterPlanner(lab)
    planner.predict_next('interval', 'M033 WR01', weight=21.3, water=1.0, hours=24)
    planner.water_for_target('interval', 'M033 WR01', weight=21.3, target_weight=20.0, hours=24)
    """

    def __init__(self, lab, now=None):
        self.now = pd.Timestamp.now() if now is None else now
        self.meas = load_measurements(lab)
        self.feat = add_interval_features(self.meas)
        self._fit()

    # --- fitting ---
    def _fit(self):
        feat = self.feat
        iv = feat[feat['elapsed_h'].between(MIN_INTERVAL_H, MAX_INTERVAL_H) & (feat['days_on_wr'] >= ACUTE_DAYS)]
        iv = iv[iv['loss_24h'].notna()].dropna(subset=MODEL_TERMS)
        self.intervals = flag_outliers(feat, iv)
        clean = self.intervals[~self.intervals['outlier']].copy()
        self.clean = clean
        self.term_medians = clean[MODEL_TERMS].median()
        self.max_observed_water = float(clean['intake'].quantile(0.99))

        self.sex_levels = sorted(clean['sex'].unique())
        self.genotype_levels = sorted(clean['genotype'].unique())
        self.genotype_ref = clean['genotype'].value_counts().index[0]
        categorical = ((['C(sex)'] if len(self.sex_levels) > 1 else [])
                       + ([f"C(genotype, Treatment(reference='{self.genotype_ref}'))"] if len(self.genotype_levels) > 1 else []))
        rest = ' + '.join([f'standardize({t})' for t in MODEL_TERMS if t != 'elapsed_h'] + categorical)
        self.formulas = {
            'interval': f'loss_g ~ elapsed_h + {rest}',
            'loss24': 'loss_24h ~ ' + ' + '.join([f'standardize({t})' for t in MODEL_TERMS] + categorical),
        }
        self.mixed = {k: fit_mixed(f, clean) for k, f in self.formulas.items()}

        # pooled linear model and the per-epoch hourly rate, shrunk toward the population (empirical Bayes)
        self.pooled = smf.ols('loss_g ~ intake + elapsed_h', clean).fit()
        self.pop_rate = float(self.pooled.params['elapsed_h'])
        rates = {}
        for epoch, g in clean.groupby('epoch'):
            if (g['elapsed_h'] > 36).sum() >= MIN_LONG_INTERVALS and len(g) >= 8:
                fit = smf.ols('loss_g ~ intake + elapsed_h', g).fit()
                rates[epoch] = (fit.params['elapsed_h'], fit.bse['elapsed_h'])
        rates = pd.DataFrame(rates, index=['rate', 'se']).T
        if len(rates) > 1:
            between_var = max(rates['rate'].var() - (rates['se'] ** 2).mean(), 1e-6)
            w = between_var / (between_var + rates['se'] ** 2)
            self.rates = (w * rates['rate'] + (1 - w) * self.pop_rate).to_dict()
        else:
            self.rates = {}
        self.past_mean_loss = clean.groupby('epoch')['loss_24h'].mean().to_dict()
        self.pop_mean_loss = float(clean['loss_24h'].mean())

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
        if row['sex'].iloc[0] not in self.sex_levels:
            row['sex'] = self.sex_levels[0]
        if row['genotype'].iloc[0] not in self.genotype_levels:
            row['genotype'] = self.genotype_ref
        return row

    # --- predictions ---
    def predict_loss(self, model, epoch, weight, water, hours, **row_kwargs):
        """Weight lost (g) between watering and the next weighing `hours` later."""
        if model == 'interval':
            row = self._row(epoch, weight, water, 24.0, **row_kwargs)
            return float(predict_mixed(self.mixed['interval'], row)[0]) + self.rates.get(epoch, self.pop_rate) * (hours - 24)
        if model == 'loss24':
            row = self._row(epoch, weight, water, hours, **row_kwargs)
            return float(predict_mixed(self.mixed['loss24'], row)[0]) * hours / 24
        if model == 'pooled':
            p = self.pooled.params
            return float(p['Intercept'] + p['intake'] * water + p['elapsed_h'] * hours)
        if model == 'past_mean':
            return self.past_mean_loss.get(epoch, self.pop_mean_loss) * hours / 24
        raise ValueError(f'unknown model {model!r}; choose from {list(MODELS)}')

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
                f'maintain weight for {hours:g} h (ml)': self.water_for_target(model, epoch, weight, weight, hours),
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
