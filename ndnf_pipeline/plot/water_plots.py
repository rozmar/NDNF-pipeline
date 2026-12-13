"""Plots for the Water Restriction / Water Status / Water Plan / Environment GUI tabs (see ndnf_pipeline.utils.water_restriction_model)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ndnf_pipeline.utils.water_restriction_model import (MAX_HOURS_WITHOUT_WATER, MAX_WATER_ML, STATUS_COLORS, MODELS,
                                                         behavior_by_epoch)


def plot_hours_since_water(status, max_hours=MAX_HOURS_WITHOUT_WATER, highlight=None, now=None):
    """Bar per WR epoch: hours since the last water, colored by status; highlight: epochs drawn with a thick edge."""
    now = pd.Timestamp.now() if now is None else now
    highlight = set(highlight or [])
    fig, ax = plt.subplots(figsize=(10, 0.4 * max(len(status), 1) + 1.8))
    if not len(status):
        ax.text(0.5, 0.5, 'No mouse on water restriction', ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        return fig
    s = status.iloc[::-1]
    ax.barh(s['epoch'], s['hours since water'], color=s['status'].map(STATUS_COLORS), edgecolor='k',
            linewidth=[2.5 if e in highlight else 0.8 for e in s['epoch']])
    for y, (_, r) in enumerate(s.iterrows()):
        ax.text(r['hours since water'] + 0.5, y, f"{r['status']}  (deadline {r['deadline']:%a %H:%M})",
                va='center', fontsize=8)
    ax.axvline(24, color='gray', ls='--', lw=1, label='routine (24 h)')
    ax.axvline(max_hours, color='red', lw=2, label=f'limit ({max_hours} h)')
    ax.set_xlim(0, max(max_hours * 1.35, s['hours since water'].max() * 1.35))
    ax.set_xlabel(f'Hours since last water (now: {now:%Y-%m-%d %H:%M})')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    return fig


def plot_water_plan(planner, model, epochs, target_pct, hours, days=7, weights=None, water_per_day=None,
                    history_days=14):
    """Left: expected weight at the next weighing (`hours` after watering) vs. the amount of water.
    Right: weight history and projection over `days` days with the same water every day."""
    weights = weights or {}
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={'width_ratios': [1, 1.3]})
    if not epochs:
        for ax in axes:
            ax.text(0.5, 0.5, 'Select one or more mice', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
        return fig
    colors = {e: plt.cm.tab10(i % 10) for i, e in enumerate(epochs)}
    max_obs = planner.max_observed_water
    solutions = {}
    for epoch in epochs:
        last = planner.latest(epoch)
        w0 = float(weights.get(epoch, last['weight']))
        solutions[epoch] = planner.water_for_target(model, epoch, w0, float(last['wr_start_weight']) * target_pct / 100, hours)
    finite = [x for x in solutions.values() if not np.isnan(x)]
    water = np.linspace(0, min(MAX_WATER_ML, max([4.0, 1.3 * max_obs] + [1.15 * x for x in finite])), 80)

    # --- left: dose-response for the next weighing ---
    ax = axes[0]
    ax.axvspan(max_obs, water[-1], color='0.92', label='more than mice have received')
    for epoch in epochs:
        last = planner.latest(epoch)
        baseline = float(last['wr_start_weight'])
        w0 = float(weights.get(epoch, last['weight']))
        rel = [100 * planner.predict_next(model, epoch, w0, x, hours) / baseline for x in water]
        ax.plot(water, rel, color=colors[epoch], lw=2, label=f'{epoch} (now {100 * w0 / baseline:.1f} %)')
        x_target = solutions[epoch]
        if not np.isnan(x_target):
            ax.plot(x_target, 100 * planner.predict_next(model, epoch, w0, x_target, hours) / baseline, 'o',
                    color=colors[epoch], ms=8, mec='k')
            ax.annotate(f'{x_target:.1f} ml', (x_target, target_pct), xytext=(4, -12), textcoords='offset points',
                        fontsize=8, color=colors[epoch])
    ax.axhline(target_pct, color='k', ls='--', lw=1)
    ax.set_xlabel('Water drunk (ml, incl. water earned in the task)')
    ax.set_ylabel(f'Expected weight {hours:g} h later (% of baseline)')
    ax.set_title(f'Next weighing in {hours:g} h: target {target_pct:g} % (dots)', fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # --- right: history + projection ---
    ax = axes[1]
    for epoch in epochs:
        c = colors[epoch]
        last = planner.latest(epoch)
        baseline = float(last['wr_start_weight'])
        t0 = last['log_datetime']
        hist = planner.meas[(planner.meas['epoch'] == epoch)
                            & (planner.meas['log_datetime'] >= t0 - pd.Timedelta(days=history_days))]
        ax.plot((hist['log_datetime'] - t0).dt.total_seconds() / 86400, hist['rel_weight'], 'o-', color=c, ms=3,
                lw=1, alpha=0.6)
        w0 = float(weights.get(epoch, last['weight']))
        target = baseline * target_pct / 100
        strategies = [('catch-up', planner.daily_water_to_reach(model, epoch, w0, target, days, hours), '-', 2),
                      ('hold', planner.water_for_target(model, epoch, target, target, 24.0), '--', 1)]
        if water_per_day is not None:
            strategies.append(('entered', water_per_day, ':', 2))
        for name, x, style, lw in strategies:
            if x is None or np.isnan(x):
                continue
            h, w = planner.project(model, epoch, w0, x, days, hours)
            ax.plot(h / 24, 100 * w / baseline, style, color=c, lw=lw,
                    label=f'{epoch}: {x:.2f} ml/day ({name})')
    ax.axhline(target_pct, color='k', ls='--', lw=1)
    ax.axvline(0, color='gray', lw=1)
    ax.set_xlabel('Days from the latest weighing')
    ax.set_ylabel('Weight (% of baseline)')
    ax.set_title(f'History and projection with the same water every day\n(solid: reach {target_pct:g} % in {days} days, '
                 f'dashed: hold at {target_pct:g} %' + (', dotted: entered amount)' if water_per_day is not None else ')'),
                 fontsize=9)
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    ax.grid(alpha=0.3)
    fig.suptitle(f'Model: {MODELS[model][0]}', fontsize=11)
    fig.tight_layout()
    return fig


def _source_note(p):
    counts = p['source'].value_counts()
    parts = [f"{counts[k]} {txt}" for k, txt in [('forward', 'forward (refit daily on earlier data)'),
                                                  ('new data', 'after the fit'),
                                                  ('outlier', 'flagged outliers'),
                                                  ('in-sample', 'in-sample (fit used them)')] if counts.get(k)]
    return f" ({', '.join(parts)})" if parts else ''


def _draw_predictions(ax_rel, ax_g, pred, g, x_axis, color, baseline, x_min=None):
    if not len(pred):
        return
    if x_min is not None:
        pred = pred[pred['t'] >= x_min]
    xcol = 't' if x_axis == 'date' else 'days_on_wr'
    past, nxt = pred[pred['source'] != 'forecast'], pred[pred['source'] == 'forecast']
    for ax, scale in [(ax_rel, 100 / baseline), (ax_g, 1.0)]:
        ax.vlines(past[xcol], past['predicted'] * scale, past['actual'] * scale, color=color, lw=0.9, ls=':',
                  alpha=0.8, zorder=2)
        ax.scatter(past[xcol], past['predicted'] * scale, marker='D', s=22, facecolor='white', edgecolor=color,
                   lw=1.1, zorder=4)
        if len(nxt) and len(g):
            # dashed path from the latest weighing (after watering, if logged) through the forecasts in time order;
            # 'now' is a filled diamond, the fixed horizons (24 h, 48 h) open ones
            last = g.iloc[-1]
            nxt = nxt.sort_values('t')
            x0 = last['log_datetime'] if x_axis == 'date' else last['days_on_wr']
            y0 = (last['weight_after_watering'] if pd.notna(last['weight_after_watering']) else last['weight']) * scale
            ax.plot([x0] + list(nxt[xcol]), [y0] + list(nxt['predicted'] * scale), ls='--', lw=1.1, color=color,
                    alpha=0.8, zorder=2)
            is_now = (nxt['horizon'] == 'now') if 'horizon' in nxt else pd.Series(False, index=nxt.index)
            ax.scatter(nxt.loc[~is_now, xcol], nxt.loc[~is_now, 'predicted'] * scale, marker='D', s=34,
                       facecolor='white', edgecolor=color, lw=1.6, zorder=4)
            ax.scatter(nxt.loc[is_now, xcol], nxt.loc[is_now, 'predicted'] * scale, marker='D', s=46,
                       facecolor=color, edgecolor='k', lw=0.8, zorder=5)


def _draw_behavior(ax, meas, behavior, epochs, colors, highlight, x_axis, last_days):
    """Rewarded trials per day (filled, left axis) and time on the task (open squares, right axis)."""
    b = behavior_by_epoch(meas, behavior, epochs)
    if last_days is not None:
        b = b[b['start'] >= pd.Timestamp.now() - pd.Timedelta(days=last_days)]
    ax_time = ax.twinx()
    for epoch in epochs:
        g = b[b['epoch'] == epoch]
        if not len(g):
            continue
        x = g['start'] if x_axis == 'date' else g['days_on_wr']
        c = colors[epoch]
        lw, ms = (2.6, 5) if epoch in highlight else (1.4, 3.5)
        ax.plot(x, g['n_rewarded'], '-o', color=c, lw=lw * 0.7, ms=ms, zorder=3)
        ax_time.plot(x, g['behavior_min'], ':s', color=c, lw=1, ms=ms + 1, mfc='white', mec=c, mew=1.2, zorder=3)
    ax.set_ylabel('Rewarded trials / day (filled)')
    ax_time.set_ylabel('Time on task (min / day, open)')
    ax.set_ylim(bottom=0)
    ax_time.set_ylim(bottom=0)
    ax_time.spines[['top']].set_visible(False)
    if not len(b):
        ax.text(0.5, 0.5, 'No behavior sessions of the selected mice during WR in this time range', ha='center',
                va='center', transform=ax.transAxes, color='gray')
        ax_time.set_yticks([])


def plot_wr_overview(meas, epochs, x_axis='date', last_days=None, reference_pct=(85, 80), highlight=None,
                     show_after_watering=True, predictions=None, model_label=None, behavior=None):
    """Weight (% baseline), water drunk, weight (g) and, with `behavior`, the task over time for the selected WR epochs.

    meas: water_restriction_model.load_measurements(lab); epochs: e.g. ['M033 WR01', 'M034 WR01'].
    x_axis: 'date' or 'days' (days on water restriction). last_days: only the last N days (None = all).
    Before-watering weights are the line; with show_after_watering, a thin vertical tick goes up to the
    weight after watering. Water: filled = total drunk, open = earned in the task.
    predictions: WaterPlanner.history_predictions(model, epochs) - drawn as open diamonds, joined to the
    actual weight by a dotted line; the forecast for the next weighing is joined to the latest weight (dashed).
    behavior: water_restriction_model.load_behavior_days(experiment) - adds a bottom panel with the rewarded
    trials (filled, left axis) and the time on the task (open, right axis) per day, within each WR epoch.
    """
    import matplotlib.dates as mdates

    highlight = set(highlight or [])
    n_rows = 3 if behavior is None else 4
    fig, axes = plt.subplots(n_rows, 1, figsize=(13, 10 if behavior is None else 12.5), sharex=True,
                             gridspec_kw={'height_ratios': [1.4, 1, 1, 1][:n_rows]})
    if not epochs:
        axes[0].text(0.5, 0.5, 'Select one or more mice', ha='center', va='center', transform=axes[0].transAxes,
                     fontsize=12)
        for ax in axes:
            ax.set_axis_off()
        return fig
    data = meas[meas['epoch'].isin(epochs)]
    if last_days is not None:
        data = data[data['log_datetime'] >= pd.Timestamp.now() - pd.Timedelta(days=last_days)]
    cmap = plt.cm.tab10 if len(epochs) <= 10 else plt.cm.tab20
    colors = {e: cmap(i % cmap.N) for i, e in enumerate(epochs)}
    ax_rel, ax_water, ax_g = axes[:3]
    ax_last = axes[-1]

    for epoch in epochs:
        g = data[data['epoch'] == epoch]
        if not len(g):
            continue
        x = g['log_datetime'] if x_axis == 'date' else g['days_on_wr']
        c = colors[epoch]
        lw, ms = (2.6, 5) if epoch in highlight else (1.4, 3.5)
        baseline = g['wr_start_weight'].iloc[0]
        ax_rel.plot(x, g['rel_weight'], '-o', color=c, lw=lw, ms=ms, label=epoch, zorder=3)
        ax_g.plot(x, g['weight'], '-o', color=c, lw=lw, ms=ms, zorder=3)
        if show_after_watering:
            after = g['weight_after_watering']
            ok = after.notna()
            ax_rel.vlines(x[ok], g.loc[ok, 'rel_weight'], 100 * after[ok] / baseline, color=c, lw=1, alpha=0.45)
            ax_g.vlines(x[ok], g.loc[ok, 'weight'], after[ok], color=c, lw=1, alpha=0.45)
        if predictions is not None:
            _draw_predictions(ax_rel, ax_g, predictions[predictions['epoch'] == epoch], g, x_axis, c, baseline,
                              data['log_datetime'].min() if last_days is not None else None)
        ax_water.plot(x, g['intake'], '-o', color=c, lw=lw * 0.7, ms=ms, alpha=0.9)
        earned = g['water_earned'] > 0
        ax_water.scatter(x[earned], g.loc[earned, 'water_earned'], s=28, facecolor='white', edgecolor=c, lw=1.2,
                         zorder=4)

    if predictions is not None and x_axis == 'date':
        for ax in axes:
            ax.axvline(pd.Timestamp.now(), color='0.5', ls=':', lw=1, zorder=1)
        ax_rel.annotate('now', xy=(pd.Timestamp.now(), 1.0), xycoords=('data', 'axes fraction'), xytext=(2, -2),
                        textcoords='offset points', va='top', fontsize=8, color='0.4')

    if behavior is not None:
        _draw_behavior(axes[3], meas, behavior, epochs, colors, highlight, x_axis, last_days)

    lowest = min(reference_pct) if reference_pct else None
    for pct in reference_pct or []:
        ax_rel.axhline(pct, color='0.35', ls='--', lw=1, zorder=1)
        ax_rel.annotate(f'{pct:g} %', xy=(1.0, pct), xycoords=('axes fraction', 'data'), xytext=(3, 0),
                        textcoords='offset points', va='center', fontsize=8, color='0.35')
    if lowest is not None:
        ax_rel.axhspan(0, lowest, color='#ffdddd', zorder=0)
    rel = data['rel_weight'].dropna()
    if predictions is not None and len(rel):
        p = predictions[predictions['epoch'].isin(epochs) & (predictions['t'] >= data['log_datetime'].min())]
        rel = pd.concat([rel, (100 * p['predicted'] / p['wr_start_weight']).dropna()])
    if len(rel):
        ax_rel.set_ylim(min(rel.min(), lowest or rel.min()) - 3, max(rel.max(), 100) + 3)

    ax_rel.set_ylabel('Weight (% of baseline)')
    ax_water.set_ylabel('Water drunk (ml)')
    ax_g.set_ylabel('Weight (g)')
    title = ('Before watering (line)' + (', up to after watering (tick)' if show_after_watering else '')
             + '  ·  water: filled = total drunk, open = earned in the task')
    if predictions is not None:
        p = predictions[predictions['epoch'].isin(epochs) & predictions['actual'].notna()]
        if last_days is not None:
            p = p[p['t'] >= pd.Timestamp.now() - pd.Timedelta(days=last_days)]
        err = (p['predicted'] - p['actual']).abs()
        title += (f"\n◇ predicted by {model_label or 'the model'}  ·  dashed: forecast with the water logged at the latest "
                  "weighing, ◆ now, ◇ 24 h and 48 h after it"
                  + (f"\nmean prediction error {err.mean():.2f} g over the {len(err)} weighings shown" + _source_note(p)
                     if len(err) else ''))
    ax_rel.set_title(title, fontsize=10, loc='left')
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)
    ax_water.set_ylim(bottom=0)
    if x_axis == 'date':
        locator = mdates.AutoDateLocator()
        ax_last.xaxis.set_major_locator(locator)
        ax_last.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax_last.set_xlabel('Date')
    else:
        ax_last.set_xlabel('Days on water restriction')
    if ax_rel.get_legend_handles_labels()[0]:
        ax_rel.legend(loc='upper left', bbox_to_anchor=(1.03, 1.0), fontsize=8, frameon=False,
                      ncol=1 if len(epochs) <= 20 else 2)
    else:
        ax_rel.text(0.5, 0.5, 'No weighings of the selected mice in this time range', ha='center', va='center',
                    transform=ax_rel.transAxes)
    fig.tight_layout()
    return fig


ENV_CHANNELS = [('Temperature', 'Temperature (°C)'), ('Humidity', 'Humidity (%)'), ('Light', 'Light (lux)')]


def _short(text, n=48):
    text = str(text)
    return text if len(text) <= n else text[:n - 1] + '…'


def plot_environment(readings, sensors, last_days=None, resample=None, show_range=True, light_log=False):
    """Temperature, humidity and light over time for the selected sensors (one color per sensor).

    readings: water_restriction_model.load_sensor_readings(environment) (hourly, local time, with placements).
    last_days: only the last N days (None = all). resample: a pandas offset ('6h', 'D') to average over, or None
    for hourly. show_range: shade the hourly min-max (hourly only). The legend gives each sensor's location in the
    shown range (every location, with the date from which it applies, if the sensor was moved within it;
    a dashed vertical line in the sensor's color marks each move).
    """
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    if not sensors:
        axes[0].text(0.5, 0.5, 'Select one or more sensors', ha='center', va='center', transform=axes[0].transAxes,
                     fontsize=12)
        for ax in axes:
            ax.set_axis_off()
        return fig
    data = readings[readings['sensor_id'].isin(sensors)]
    t_min = pd.Timestamp.now() - pd.Timedelta(days=last_days) if last_days is not None else None
    if t_min is not None:
        data = data[data['local_time'] >= t_min]
    cmap = plt.cm.tab10
    colors = {s: cmap(i % cmap.N) for i, s in enumerate(sensors)}
    any_data = False

    for sensor in sensors:
        d = data[data['sensor_id'] == sensor]
        if not len(d):
            continue
        any_data = True
        c = colors[sensor]
        for ax, (channel, _) in zip(axes, ENV_CHANNELS):
            ch = d[d['channel_name'] == channel].set_index('local_time').sort_index()
            if not len(ch):
                continue
            ch = ch[['value_avg', 'value_min', 'value_max']].groupby(level=0).mean()
            ch = ch.resample(resample).mean() if resample else ch.asfreq('h')   # gaps stay gaps
            ax.plot(ch.index, ch['value_avg'], '-', color=c, lw=1.2, zorder=3)
            if show_range and not resample:
                ax.fill_between(ch.index, ch['value_min'], ch['value_max'], color=c, alpha=0.18, lw=0, zorder=2)
        # placements within the shown range: listed in the legend, moves marked by a dashed line
        segments = d.sort_values('local_time').drop_duplicates('placement_date')
        if len(segments) == 1:
            axes[0].plot([], [], '-', color=c, lw=2, label=f"{sensor}: {_short(segments['label'].iloc[0])}")
        else:
            axes[0].plot([], [], '-', color=c, lw=2, label=f'{sensor} (moved, dashed lines):')
            for _, seg in segments.iterrows():
                axes[0].plot([], [], ' ', label=f"    from {seg['local_time']:%Y-%m-%d}: {_short(seg['label'], 40)}")
        for _, seg in segments.iloc[1:].iterrows():
            for ax in axes:
                ax.axvline(seg['local_time'], color=c, ls='--', lw=1, alpha=0.8, zorder=1)

    for ax, (_, ylabel) in zip(axes, ENV_CHANNELS):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)
    if light_log:
        axes[2].set_yscale('symlog', linthresh=1)
    else:
        axes[2].set_ylim(bottom=0)
    avg = {None: 'hourly mean', '6h': '6-hour mean', 'D': 'daily mean'}.get(resample, f'{resample} mean')
    axes[0].set_title(f'{avg}' + (' (band: hourly min-max)' if show_range and not resample else '')
                      + '  ·  dashed line: sensor moved (locations in the legend)', fontsize=10, loc='left')
    if any_data:
        axes[0].legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
        if t_min is not None:
            axes[-1].set_xlim(left=max(t_min, data['local_time'].min()))
    else:
        axes[0].text(0.5, 0.5, 'No readings of the selected sensors in this time range', ha='center', va='center',
                     transform=axes[0].transAxes)
    locator = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel('Local time')
    fig.tight_layout()
    return fig


def sensor_table(readings, placements):
    """One row per sensor: its current location (latest placement that has readings) and latest values."""
    rows = []
    for sensor, p in placements.groupby('sensor_id'):
        r = readings[readings['sensor_id'] == sensor]
        cur = (p[p['placement_date'] == r.sort_values('local_time')['placement_date'].iloc[-1]].iloc[0]
               if len(r) else p.iloc[-1])
        row = {'sensor': sensor, 'location': cur['location'], 'building': cur['building'], 'room': cur['room'],
               'rig': cur['rig'] if isinstance(cur['rig'], str) else '', 'description': cur['location_description'],
               'placed': f"{cur['placement_date']:%Y-%m-%d}"}
        if len(r):
            last_t = r['local_time'].max()
            last = r[r['local_time'] == last_t].set_index('channel_name')['value_avg']
            row['latest reading'] = f'{last_t:%Y-%m-%d %H:%M}'
            for channel, unit in [('Temperature', '°C'), ('Humidity', '%'), ('Light', 'lux')]:
                row[f'{channel} ({unit})'] = round(float(last[channel]), 1) if channel in last else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
