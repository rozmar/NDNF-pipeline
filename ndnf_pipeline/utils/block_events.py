"""Within-block performance events: exponential transitions and single-attempt spikes.

Used by behavior_analysis.BlockEvents. One block is a series y (one value per attempt, e.g. log10
attempt time; higher = worse), modelled as

    y_t = c + sum_k A_k g_k(t) + noise

with components from a fixed dictionary:

    exponential (t0, tau)   g(t) = 0 for t < t0,  1 - exp(-(t - t0 + 1) / tau) for t >= t0
                            small tau: a step (attempt t0 is already at the new level);
                            large tau: a slow change or drift. t0 = 0 is the classic learning curve.
    spike (j)               g(t) = 1 at t = j, else 0: a single deviant attempt. Only for
                            0 < j < n - 1: a deviant first or last attempt is, by convention, a
                            change at the block edge (an exponential with t0 = 1 or t0 = n - 1),
                            i.e. fast learning / worsening, not an outlier.

Components are added by forward stepwise fitting. The moves tried at each step are: one
exponential, one spike, or a box (attempts a..b-1 shifted: a transient worsening or improvement,
added as two steps that are then free to become exponentials; without it a bump is nearly
invisible to a one-component-at-a-time search, because neither edge alone explains much).
  1. the candidate is the move that best explains the current residual (exact least-squares gain,
     given the components already in the model), scored as an F ratio: its gain over the residual
     variance left after adding it (scale-free, and a spike's own deviation is not in the denominator);
  2. it is accepted only if that F beats the best F over all moves for pure Gaussian noise (same n,
     same components already in the model), so the search over onsets, time constants, spikes and
     boxes is accounted for, and its change is at least `min_effect_sd` noise SDs (noise SD from
     successive differences: robust to level changes and outliers).
     Shuffling the residuals is not used: a shuffle keeps every outlier, so single-attempt events
     could never be significant;
  3. after each acceptance all components are refitted together (each one re-chosen with the others
     held fixed), so a first component that straddles two changes is corrected instead of patched;
  4. then every component must still pass the same bar on its own (its F given all the others); the
     weakest is dropped until they all do. This removes the weak edge of a box that was really a step,
     and leftovers of the greedy search.
Stop at the first candidate that fails.

Caveats: the null assumes independent Gaussian noise. Heavier tails give more spikes (they are
still unusual attempts); slow correlated fluctuations give long-tau exponentials (drifts).

Uncertainty: residual bootstrap in chunks of `boot_chunk` attempts (keeps short-range correlation),
re-running the stepwise fit with the acceptance thresholds of the original run. Per component: the
fraction of resamples that find a matching component again (same type and direction, nearby onset)
and percentile intervals of its onset, tau and change.
"""
import numpy as np

MIN_NORM2 = 1e-2    # columns that (nearly) lie in the span of the current model are skipped
NULL_BATCH = 100    # Gaussian null samples per matrix product (memory)
_DICT_CACHE = {}
_NULL_CACHE = {}


def robust_sigma(y):
    """Noise SD from successive differences (insensitive to level changes and to outliers)."""
    d = np.diff(np.asarray(y, float))
    if len(d) < 2:
        return np.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def component_dictionary(n, n_tau=16):
    """All candidate components and boxes for a series of length n (cached).

    Returns a dict:
      D, kind, onset, tau   components: D is n x K; kind 0 = exponential, 1 = spike; onset is t0 or j;
                            tau is NaN for spikes; exponential (t0, tau_i) is column t0 * n_tau + i
      B, box                boxes: B is n x M indicators of attempts a..b-1, box[m] = (a, b)
      taus                  the time-constant grid (attempts)"""
    key = (n, n_tau)
    if key not in _DICT_CACHE:
        t = np.arange(n, dtype=float)
        taus = np.geomspace(0.2, 2.0 * n, n_tau)
        t0 = np.repeat(np.arange(n), n_tau)
        tau = np.tile(taus, n)
        dt = t[:, None] - t0[None, :] + 1.0
        D_exp = np.where(dt > 0, 1.0 - np.exp(-np.maximum(dt, 0.0) / tau[None, :]), 0.0)
        j = np.arange(1, n - 1)
        D_sp = np.zeros((n, len(j)))
        D_sp[j, np.arange(len(j))] = 1.0
        # boxes with both edges inside the block, 2 <= length <= n / 2 (longer ones are two steps)
        box = [(a, b) for a in range(1, n - 2) for b in range(a + 2, min(n - 1, a + max(2, n // 2)) + 1)]
        B = np.zeros((n, len(box)))
        for m, (a, b) in enumerate(box):
            B[a:b, m] = 1.0
        _DICT_CACHE[key] = dict(D=np.hstack([D_exp, D_sp]),
                                kind=np.r_[np.zeros(len(t0), int), np.ones(len(j), int)],
                                onset=np.r_[t0, j], tau=np.r_[tau, np.full(len(j), np.nan)],
                                B=B, box=np.array(box, int).reshape(-1, 2), taus=taus, n_tau=n_tau)
    return _DICT_CACHE[key]


def _design(D, comps):
    return np.column_stack([np.ones(D.shape[0])] + [D[:, c] for c in comps])


def _basis(X):
    """Orthonormal basis of the column space of X."""
    Q, R = np.linalg.qr(X)
    d = np.abs(np.diag(R))
    return Q[:, d > 1e-10 * max(1.0, d.max())]


def _project(M, Q):
    """Columns of M projected off span(Q), their squared norms, and which are usable."""
    Mp = M - Q @ (Q.T @ M)
    norm2 = (Mp ** 2).sum(0)
    return Mp, norm2, norm2 >= MIN_NORM2


def _fit(y, D, comps):
    X = _design(D, comps)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return coef, X @ coef


def _change(dic, c, a):
    """Change that component c with coefficient a makes within the block: for an exponential the
    level reached at the last attempt minus the level just before the onset (attempt 0 for t0 = 0);
    for a spike the deviation itself."""
    if dic['kind'][c] == 1:
        return float(a)
    g = dic['D'][:, c]
    t0 = dic['onset'][c]
    return float(a * (g[-1] - (g[t0 - 1] if t0 > 0 else g[0])))


def _refine(y, dic, comps, n_sweeps=3):
    """Re-choose each component (same kind) with the others held fixed, until nothing changes."""
    D, kind = dic['D'], dic['kind']
    comps = list(comps)
    if len(comps) < 2:
        return comps
    all_cols = np.arange(D.shape[1])
    for _ in range(n_sweeps):
        changed = False
        for i in range(len(comps)):
            others = comps[:i] + comps[i + 1:]
            Q = _basis(_design(D, others))
            r = y - Q @ (Q.T @ y)
            cols = all_cols[(kind == kind[comps[i]]) & ~np.isin(all_cols, others)]
            Dp, norm2, ok = _project(D[:, cols], Q)
            if not ok.any():
                continue
            g = np.where(ok, (Dp.T @ r) ** 2 / np.maximum(norm2, MIN_NORM2), -np.inf)
            best = int(cols[np.argmax(g)])
            if best != comps[i]:
                comps[i], changed = best, True
        if not changed:
            break
    return comps


def _moves(dic, comps, Q):
    """Projected candidate columns for the next step: components not yet in the model, then boxes.
    Returns (M, norm2, what): what[k] = ('c', column) or ('b', box index)."""
    D = dic['D']
    free = np.flatnonzero(~np.isin(np.arange(D.shape[1]), comps))
    Dp, nD, okD = _project(D[:, free], Q)
    Bp, nB, okB = _project(dic['B'], Q)
    M = np.hstack([Dp[:, okD], Bp[:, okB]])
    what = [('c', int(c)) for c in free[okD]] + [('b', int(m)) for m in np.flatnonzero(okB)]
    return M, np.r_[nD[okD], nB[okB]], what


def _f_stat(gain, rss, df):
    """Gain of one added column over the residual variance left after adding it."""
    return gain / np.maximum(rss - gain, 1e-12) * df


def _null_max(M, norm2, Q, n_null, rng):
    """F statistic of the best move for n_null series of Gaussian noise (scale-free)."""
    df = M.shape[0] - Q.shape[1] - 1
    out = []
    for s in range(0, n_null, NULL_BATCH):
        Z = rng.standard_normal((M.shape[0], min(NULL_BATCH, n_null - s)))
        Z -= Q @ (Q.T @ Z)
        g = ((M.T @ Z) ** 2 / norm2[:, None]).max(0)
        out.append(_f_stat(g, (Z ** 2).sum(0), df))
    return np.sort(np.concatenate(out))


def _add(dic, comps, move):
    """Components after a move: a column, or the two steps (smallest tau) at the edges of a box."""
    kind, c = move
    if kind == 'c':
        return comps + [c]
    a, b = dic['box'][c]
    steps = [int(a * dic['n_tau']), int(b * dic['n_tau'])]
    return comps + [s for s in steps if s not in comps]


def _prune(y, dic, comps, tags, crit):
    """Drop the weakest component while its F (given all the others) does not exceed crit: every
    component must pass the bar a new one has to pass. Returns the kept (comps, tags)."""
    comps, tags = list(comps), list(tags)
    D, n = dic['D'], len(y)
    while comps:
        _, fitted = _fit(y, D, comps)
        rss = float(((y - fitted) ** 2).sum())
        df = n - len(comps) - 1
        F = []
        for i in range(len(comps)):
            Q = _basis(_design(D, comps[:i] + comps[i + 1:]))
            r = y - Q @ (Q.T @ y)
            F.append((float(r @ r) - rss) / max(rss, 1e-12) * df)
        i = int(np.argmin(F))
        if F[i] > crit:
            break
        del comps[i], tags[i]
        comps = _refine(y, dic, comps)
    return comps, tags


def _stepwise(y, dic, max_components, min_change, alpha=0.05, n_null=0, rng=None, crits=None):
    """Forward stepwise fit. With crits=None each step's F is tested against n_null Gaussian series;
    otherwise it must exceed crits[k] (the last one repeated), without simulating.

    Returns (comps, comp_p, pvals, crits_used): comp_p is the p of the step that added each component;
    pvals / crits_used have one entry per tested step, including the step that failed."""
    D = dic['D']
    comps, comp_p, pvals, used = [], [], [], []
    seen = {()}                                            # models already visited: no cycling
    while len(comps) < max_components and len(pvals) < 3 * max_components:
        Q = _basis(_design(D, comps))
        r = y - Q @ (Q.T @ y)
        M, norm2, what = _moves(dic, comps, Q)
        if not len(what):
            break
        gain = (M.T @ r) ** 2 / norm2
        b = int(np.argmax(gain))
        stat = float(_f_stat(gain[b], r @ r, len(y) - Q.shape[1] - 1))
        if crits is None:
            key = (len(y), dic['n_tau'], n_null) if not comps else None
            if key is not None and key in _NULL_CACHE:
                null = _NULL_CACHE[key]
            else:
                null = _null_max(M, norm2, Q, n_null, rng)
                if key is not None:
                    _NULL_CACHE[key] = null
            p = float((1 + len(null) - np.searchsorted(null, stat, side='left')) / (1 + len(null)))
            crit = float(np.quantile(null, 1 - alpha))
            passed = p < alpha
        else:
            crit = float(crits[min(len(pvals), len(crits) - 1)])
            p, passed = np.nan, stat > crit
        pvals.append(p)
        used.append(crit)
        if not passed:
            break
        new = _add(dic, comps, what[b])
        if len(new) == len(comps) or len(new) > max_components:
            break
        tags = comp_p + [p] * (len(new) - len(comps))
        step = len(pvals)                                  # marks the components this step added
        marks = [0] * len(comps) + [step] * (len(new) - len(comps))
        new = _refine(y, dic, new)
        new, kept = _prune(y, dic, new, list(zip(tags, marks)), crit)
        added = [i for i, (_, m) in enumerate(kept) if m == step]
        if not added:
            break
        coef, _ = _fit(y, D, new)
        if max(abs(_change(dic, new[i], coef[i + 1])) for i in added) < min_change:
            break
        if tuple(sorted(new)) in seen:
            break
        seen.add(tuple(sorted(new)))
        comps, comp_p = new, [t for t, _ in kept]
    return comps, comp_p, pvals, used


def _chunk_resample(r, L, rng):
    n = len(r)
    L = int(max(1, min(L, n)))
    starts = rng.integers(0, n - L + 1, int(np.ceil(n / L)))
    out = np.concatenate([r[s:s + L] for s in starts])[:n]
    return out - out.mean()


def _describe(y, dic, comps):
    """Per-component summaries of a fitted model, and the model prediction."""
    D, kind, onset, tau = dic['D'], dic['kind'], dic['onset'], dic['tau']
    coef, fitted = _fit(y, D, comps)
    out = []
    for c, a in zip(comps, coef[1:]):
        g = D[:, c]
        t0 = int(onset[c])
        base = 0.0 if kind[c] == 1 else (g[t0 - 1] if t0 > 0 else g[0])
        rest = fitted - a * g
        out.append(dict(col=int(c), kind='spike' if kind[c] == 1 else 'exponential', onset=t0,
                        tau=None if kind[c] == 1 else float(tau[c]), amplitude=float(a),
                        change=_change(dic, c, a), level_before=float(rest[t0] + a * base)))
    return out, fitted


def _dbic_step(y, dic, comps, i, rss):
    """BIC(best step at any onset in place of exponential i, others refitted) - BIC(model)."""
    D, n = dic['D'], len(y)
    others = comps[:i] + comps[i + 1:]
    Q = _basis(_design(D, others))
    r = y - Q @ (Q.T @ y)
    steps = np.arange(0, D.shape[1] - (n - 2), dic['n_tau'])      # smallest tau at every onset
    steps = steps[~np.isin(steps, others)]
    Sp, norm2, ok = _project(D[:, steps], Q)
    if not ok.any():
        return None
    rss_step = float(r @ r - ((Sp[:, ok].T @ r) ** 2 / norm2[ok]).max())
    return float(n * np.log(max(rss_step, 1e-12) / max(rss, 1e-12)) - np.log(n))


def detect_events(y, max_components=6, alpha=0.05, n_null=500, n_boot=100, n_tau=16, min_effect_sd=1.0,
                  boot_chunk=3, seed=0):
    """Fit exponentials and spikes to y (see the module docstring).

    Returns a dict: noise_sd, lag1_autocorr, r_squared, p_any (p of the first step: is there any
    event at all), fitted (model prediction per attempt) and events (list of dicts, by onset)."""
    y = np.asarray(y, float)
    n = len(y)
    dic = component_dictionary(n, n_tau)
    sigma = robust_sigma(y)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(y)) or 1.0
    min_change = min_effect_sd * sigma
    rng = np.random.default_rng(seed)

    comps, comp_p, pvals, crits = _stepwise(y, dic, max_components, min_change, alpha, n_null, rng)
    events, fitted = _describe(y, dic, comps)
    resid = y - fitted
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    for ev, p in zip(events, comp_p):
        ev['p_value'] = p

    for i, ev in enumerate(events):
        if ev['kind'] == 'spike':
            ev.update(shape='single', context='interior', dbic_step=None)
            continue
        ev['dbic_step'] = _dbic_step(y, dic, comps, i, rss)
        d = ev['dbic_step']
        if d is None or d > 2:      # no step alternative (onset 0), or the exponential is clearly better
            ev['shape'] = 'drift' if ev['tau'] * np.log(10) > n - ev['onset'] else 'gradual'
        else:
            ev['shape'] = 'step' if d < -2 else 'ambiguous'
        ev['context'] = 'start' if ev['onset'] <= 1 else ('end' if ev['onset'] == n - 1 else 'interior')

    # bootstrap: how often is each component found again, and how variable are its parameters
    matches = [[] for _ in events]
    if n_boot and events:
        for _ in range(n_boot):
            yb = fitted + _chunk_resample(resid, boot_chunk, rng)
            cb, _, _, _ = _stepwise(yb, dic, max_components, min_change, crits=crits)
            if not cb:
                continue
            evb, _ = _describe(yb, dic, cb)
            free = list(range(len(evb)))
            for i in np.argsort([-abs(e['change']) for e in events]):
                e = events[i]
                tol = 1 if e['kind'] == 'spike' else max(2, int(np.ceil(e['tau'])))
                cand = [k for k in free if evb[k]['kind'] == e['kind']
                        and np.sign(evb[k]['change']) == np.sign(e['change'])
                        and abs(evb[k]['onset'] - e['onset']) <= tol]
                if cand:
                    k = min(cand, key=lambda k: abs(evb[k]['onset'] - e['onset']))
                    free.remove(k)
                    matches[i].append(evb[k])
    for e, m in zip(events, matches):
        e['redetect_rate'] = len(m) / n_boot if n_boot else np.nan
        for name in ('onset', 'tau', 'change'):
            vals = [x[name] for x in m if x[name] is not None]
            lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) >= 10 else (np.nan, np.nan)
            e[f'{name}_ci'] = (float(lo), float(hi))

    events.sort(key=lambda e: (e['onset'], e['kind']))
    # a worsening followed by a recovery (or the reverse): consecutive opposite exponentials
    for e in events:
        e['paired_with'] = None
    exps = [i for i, e in enumerate(events) if e['kind'] == 'exponential']
    for a, b in zip(exps, exps[1:]):
        ea, eb = events[a], events[b]
        if (ea['paired_with'] is None and np.sign(ea['change']) != np.sign(eb['change'])
                and abs(eb['change']) >= 0.5 * abs(ea['change'])):
            ea['paired_with'], eb['paired_with'] = b, a

    r = resid - resid.mean()
    lag1 = float((r[1:] @ r[:-1]) / (r @ r)) if n > 2 and r @ r > 0 else np.nan
    return dict(noise_sd=float(sigma), lag1_autocorr=lag1, r_squared=1 - rss / tss if tss > 0 else 0.0,
                p_any=pvals[0] if pvals else np.nan, fitted=fitted, events=events)


# ---------------------------------------------------------------------------------------------
# attempts: one value per successful movement (behavior_analysis.BlockResponse)
# ---------------------------------------------------------------------------------------------

def trial_attempts(trials, events):
    """Outcome, response time and attempt time of every trial of one block.

    trials: dicts with 'trial' and 'trial_start_time' (s, from session start), in trial order.
    events: dicts with 'trial', 'trial_event_type' and 'trial_event_time' (s, from trial start), for
    'go', 'threshold crossing', 'timeout' and 'reward'; the first of each type per trial is used.

    A crossed trial ends an attempt; timeouts before it in the block are folded into it (their
    response-window times, go -> timeout, are added; inter-trial intervals and quiescence are not).
    An attempt that does not end with a crossing (the block ends on timeouts, or a trial without
    outcome cuts it) is stored as censored on its last trial: attempt_time is then a lower bound.
    Returns one dict per trial (the columns of BlockResponse.Trial without the block key)."""
    first = {}
    for e in events:
        k = (int(e['trial']), e['trial_event_type'])
        first[k] = min(first.get(k, np.inf), float(e['trial_event_time']))

    rows = []
    acc, n_to, chain_first, chain_start = 0.0, 0, None, None
    for i, tr in enumerate(trials):
        trial, start = int(tr['trial']), float(tr['trial_start_time'])
        go = first.get((trial, 'go'))
        tc = first.get((trial, 'threshold crossing'))
        to = first.get((trial, 'timeout'))
        row = dict(trial=trial, rewarded=(trial, 'reward') in first, go_time=None if go is None else start + go,
                   attempt_time=None, attempt_first_trial=None, attempt_start_time=None,
                   n_timeouts_before=None, attempt_censored=None)
        if go is not None and tc is not None and tc > go:
            row.update(outcome='crossed', response_time=tc - go)
        elif go is not None and to is not None and to > go:
            row.update(outcome='timeout', response_time=to - go)
        else:
            row.update(outcome='no outcome', response_time=None)

        if row['outcome'] != 'no outcome':
            if chain_first is None:
                chain_first, chain_start = trial, row['go_time']
            acc += row['response_time']
        ends = row['outcome'] == 'crossed'
        censored = (row['outcome'] == 'timeout' and i == len(trials) - 1) or \
                   (row['outcome'] == 'no outcome' and chain_first is not None)
        if ends or censored:
            row.update(attempt_time=acc, attempt_first_trial=chain_first, attempt_start_time=chain_start,
                       n_timeouts_before=n_to, attempt_censored=not ends)
            acc, n_to, chain_first, chain_start = 0.0, 0, None, None
        elif row['outcome'] == 'timeout':
            n_to += 1
        rows.append(row)
    return rows
