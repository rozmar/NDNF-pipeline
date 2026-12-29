"""Panel (browser) GUI for browsing NDNF behavior pipeline data.

Structural port of behavior_gui.py (Tkinter) for use over a remote VS Code
Server / code-server session, where there is no local X display for Tkinter
to draw a native window into. This runs a small local web server instead,
and is viewed in a browser tab through VS Code's automatic port forwarding.

Same DataJoint config handling as behavior_gui.py (local_config.json at the repository root,
this file remembers the path to your dj_local_conf*.json), and the same
underlying plotting code (ndnf_pipeline.plot.behavior_plots /
videography_plots) - only the widget layer changed.

Run with, from the repo root:
    panel serve GUIs/behavior_gui_web.py --show
which opens a local browser tab automatically (use this on a machine with a
display, e.g. testing locally).

On a *remote* VS Code Server / code-server box, skip --show and forward the
port instead:
    panel serve GUIs/behavior_gui_web.py --address 0.0.0.0 --port 5006 --allow-websocket-origin=*
Then open VS Code's "Ports" panel, forward 5006 (or let auto-forwarding pick
it up), and open the forwarded URL in your local browser.

--allow-websocket-origin=* matters here: the whole UI is painted over a
websocket back to this process, and Bokeh (which Panel is built on) rejects
websocket connections



 whose Origin header doesn't match a known host. The
forwarded URL VS Code hands you is almost never literally "localhost:5006"
(it's a proxied domain/port), so without this flag the page loads as a blank
shell - HTML/CSS arrive, but no widgets ever get painted into it.

`python GUIs/behavior_gui_web.py` also works and starts the same server.

This is a single-user tool, same as the Tkinter version: it drives one
shared DataJoint connection, so don't point multiple browser tabs at
different DataJoint configs at the same time.
"""
import asyncio
import queue
import sys
import threading
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # figures are built headless, then embedded as images below
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panel as pn
import holoviews as hv
from holoviews import streams

pn.extension("modal", notifications=True, sizing_mode="stretch_width")
hv.extension("bokeh")

GUIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GUIS_DIR.parent
sys.path.insert(0, str(GUIS_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

import dj_connection
import offline_data
import problems

NO_SUBJECT_LABEL = "Select a mouse..."


class _Guard:
    """Suppress one specific callback while a widget's .value/.options are being set from
    code, without touching the widget's other watchers.

    Mirrors how Tkinter only fires <<...Selected>>/<<ListboxSelect>> on real user
    interaction, never on a plain var.set()/listbox.insert() from code - callers pair
    `with guard:` around the programmatic update with an explicit call to the relevant
    handler afterwards.

    Deliberately NOT implemented with param.parameterized.discard_events(widget): that
    discards *all* events on the widget, including Panel's own internal watcher that syncs
    the value to the browser - so the widget would keep the new value server-side (plots
    would look right) while the dropdown shown in the browser never visibly updates.
    """

    def __init__(self):
        self.suspended = False

    def __enter__(self):
        self.suspended = True
        return self

    def __exit__(self, *exc):
        self.suspended = False

    def wrap(self, handler):
        def wrapped(event=None):
            if not self.suspended:
                handler(event)
        return wrapped


# ---------------------------------------------------------------------------
# small shared controls (structural port of the Tkinter helper Frames)
# ---------------------------------------------------------------------------

class UniformRangeControl(pn.Row):
    """Checkbox + numeric input controlling a symmetric +/- force range, e.g. [-20,20,-20,20]."""

    def __init__(self, on_change, default_value=20.0, default_enabled=True, **params):
        self.on_change = on_change
        self.enabled_cb = pn.widgets.Checkbox(name="Uniform force range ±", value=default_enabled)
        self.value_input = pn.widgets.FloatInput(value=default_value, width=70, step=1)
        super().__init__(self.enabled_cb, self.value_input, pn.widgets.StaticText(value="g", margin=(8, 0)),
                          **params)
        self.enabled_cb.param.watch(lambda e: self.on_change(), "value")
        self.value_input.param.watch(lambda e: self.on_change(), "value")

    @property
    def enabled(self):
        return self.enabled_cb.value

    def get_range(self):
        value = self.value_input.value if self.value_input.value is not None else 20.0
        return np.asarray([-1, 1, -1, 1]) * value


class PerfAxisControls(pn.Row):
    """Log/linear Y-axis toggle + rolling-mean window size, for a quiescence/response panel."""

    def __init__(self, on_change, default_window=10, **params):
        self.on_change = on_change
        self._default_window = default_window
        self.log_cb = pn.widgets.Checkbox(name="Log Y axis", value=False)
        self.window_input = pn.widgets.IntInput(name="Rolling mean window", value=default_window,
                                                 start=1, width=90)
        super().__init__(self.log_cb, self.window_input, **params)
        self.log_cb.param.watch(lambda e: self.on_change(), "value")
        self.window_input.param.watch(lambda e: self.on_change(), "value")

    @property
    def log_scale(self):
        return self.log_cb.value

    def get_smoothing_window(self):
        window = self.window_input.value
        return window if window and window >= 1 else self._default_window


class EpochSelector(pn.Row):
    """Checkboxes restricting the force histogram/trajectory (and force-vs-time) panels to
    samples within selected trial epoch(s): quiescence, response, reward consumption.

    All three checked (the default) is equivalent to no restriction at all.
    """
    EPOCHS = ('quiescence', 'response', 'reward')
    LABELS = {'quiescence': 'Quiescence', 'response': 'Response', 'reward': 'Reward'}

    def __init__(self, on_change, default_selected=EPOCHS, **params):
        self.on_change = on_change
        self.checkboxes = {epoch: pn.widgets.Checkbox(name=self.LABELS[epoch], value=epoch in default_selected)
                            for epoch in self.EPOCHS}
        for cb in self.checkboxes.values():
            cb.param.watch(lambda e: self.on_change(), "value")
        super().__init__(pn.widgets.StaticText(value="Epochs:", margin=(8, 5)),
                          *self.checkboxes.values(), **params)

    def get_selected_epochs(self):
        return tuple(epoch for epoch in self.EPOCHS if self.checkboxes[epoch].value)


class PlotStyleControl(pn.Row):
    """Line-vs-bar toggle for per-session trend plots."""

    def __init__(self, on_change, default_style='line', **params):
        self.style_select = pn.widgets.RadioButtonGroup(options={"Line": "line", "Bar": "bar"},
                                                        value=default_style, width=130)
        self.style_select.param.watch(lambda e: on_change(), "value")
        super().__init__(pn.widgets.StaticText(value="Style:", margin=(8, 5)), self.style_select, **params)

    @property
    def style(self):
        return self.style_select.value


class TraceFilterControls(pn.Row):
    """Dropdown + millisecond-based parameter inputs to smooth each trial's force trace
    before it feeds the histogram/trajectory/force-vs-time panels: none, boxcar (moving
    average), median, gaussian, or Savitzky-Golay (a local polynomial fit -- keeps peak shape
    better than the other three, at the cost of needing a window wide enough to fit the
    chosen order).

    Window/sigma are entered in milliseconds rather than samples, since the raw sample count
    for a given duration depends on the (block-specific) force trace sampling rate; a gray
    "(~N samples)" hint next to each input shows what that currently works out to, updated via
    set_sample_interval() whenever the selected block's sampling rate becomes known. Only the
    parameter input(s) relevant to the selected method are enabled.
    """
    METHODS = ('none', 'boxcar', 'median', 'gaussian', 'savgol')
    METHOD_LABELS = {
        'none': 'None', 'boxcar': 'Boxcar (moving avg)', 'median': 'Median',
        'gaussian': 'Gaussian', 'savgol': 'Savitzky-Golay',
    }
    RELEVANT_PARAMS = {
        'none': (), 'boxcar': ('window',), 'median': ('window',),
        'gaussian': ('sigma',), 'savgol': ('window', 'polyorder'),
    }

    def __init__(self, on_change, **params):
        self.on_change = on_change
        self._sample_interval_s = None  # seconds/sample for the currently selected block
        self.method_select = pn.widgets.Select(name="Trace filter",
                                                 options=[self.METHOD_LABELS[m] for m in self.METHODS],
                                                 value=self.METHOD_LABELS['none'], width=170)
        self.window_ms_input = pn.widgets.FloatInput(name="window (ms)", value=50.0, start=0, width=90)
        self.window_hint = pn.widgets.StaticText(value="", margin=(22, 0, 0, 5))
        self.sigma_ms_input = pn.widgets.FloatInput(name="sigma (ms)", value=20.0, start=0, width=90)
        self.sigma_hint = pn.widgets.StaticText(value="", margin=(22, 0, 0, 5))
        self.polyorder_input = pn.widgets.IntInput(name="poly order", value=3, start=0, width=90)
        self.method_select.param.watch(lambda e: self._on_method_changed(), "value")
        self.window_ms_input.param.watch(lambda e: self._on_param_changed(), "value")
        self.sigma_ms_input.param.watch(lambda e: self._on_param_changed(), "value")
        self.polyorder_input.param.watch(lambda e: self.on_change(), "value")
        super().__init__(self.method_select, self.window_ms_input, self.window_hint,
                          self.sigma_ms_input, self.sigma_hint, self.polyorder_input, **params)
        self._update_enabled_state()
        self._update_hints()

    def _method_key(self):
        label = self.method_select.value
        for key, lbl in self.METHOD_LABELS.items():
            if lbl == label:
                return key
        return 'none'

    def _on_method_changed(self):
        self._update_enabled_state()
        self.on_change()

    def _on_param_changed(self):
        self._update_hints()
        self.on_change()

    def _update_enabled_state(self):
        relevant = self.RELEVANT_PARAMS[self._method_key()]
        self.window_ms_input.disabled = 'window' not in relevant
        self.sigma_ms_input.disabled = 'sigma' not in relevant
        self.polyorder_input.disabled = 'polyorder' not in relevant

    def set_sample_interval(self, sample_interval_s):
        """Called by the tab when the selected block's force-trace sampling rate becomes
        known (or unknown, with None), so the "(~N samples)" hints stay accurate."""
        self._sample_interval_s = sample_interval_s
        self._update_hints()

    def _update_hints(self):
        window_ms = self.window_ms_input.value or 0.0
        sigma_ms = self.sigma_ms_input.value or 0.0
        if self._sample_interval_s:
            # imported here (not at module load) so constructing this widget before a
            # DataJoint connection exists never touches the ndnf_pipeline package -- see
            # set_sample_interval(), which is the only caller that can make this branch true
            from ndnf_pipeline.plot.behavior_plots import ms_to_samples, ms_to_samples_float
            window_samples = ms_to_samples(window_ms, self._sample_interval_s)
            sigma_samples = ms_to_samples_float(sigma_ms, self._sample_interval_s)
            self.window_hint.value = f"(~{window_samples} samples)"
            self.sigma_hint.value = f"(~{sigma_samples:.1f} samples)"
        else:
            self.window_hint.value = "(rate unknown)"
            self.sigma_hint.value = "(rate unknown)"

    def get_filter_kwargs(self):
        return dict(filter_method=self._method_key(),
                    filter_window_ms=self.window_ms_input.value if self.window_ms_input.value is not None else 50.0,
                    filter_sigma_ms=self.sigma_ms_input.value if self.sigma_ms_input.value is not None else 20.0,
                    filter_polyorder=self.polyorder_input.value if self.polyorder_input.value is not None else 3)


def make_plot_pane():
    """A Matplotlib pane analogous to Tkinter's PlotPanel; swap figures via show_figure().

    No fixed height: the pane fills the available width and lets height follow the figure's
    own aspect ratio (Matplotlib pane's default fixed_aspect=True) instead of squashing a
    portrait figure - e.g. Block Detail's 12x19in figure - down into a small fixed box. A
    tall figure then means scrolling to see all of it, which beats shrinking it to be tiny.
    """
    return pn.pane.Matplotlib(None, tight=True, format="png", dpi=110, sizing_mode="stretch_width")


def show_figure(pane, fig):
    old = pane.object
    pane.object = fig
    if old is not None and old is not fig:
        plt.close(old)


# ---------------------------------------------------------------------------
# plot tabs
# ---------------------------------------------------------------------------

class SessionOverviewTab:
    """The 'all session' plot: every block of the selected session, side by side."""

    title = "Session Overview"

    def __init__(self, app):
        self.app = app
        self.range_control = UniformRangeControl(on_change=self.refresh)
        self.perf_controls = PerfAxisControls(on_change=self.refresh)
        refresh_btn = pn.widgets.Button(name="Refresh", button_type="primary", width=90)
        refresh_btn.on_click(lambda e: self.refresh(force=True))
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)

        self.pane = make_plot_pane()
        controls = pn.Row(self.range_control, self.perf_controls, refresh_btn, self.auto_refresh_cb)
        self.panel = pn.Column(controls, self.pane)

    def on_session_changed(self):
        self.refresh()

    def refresh(self, *_, force=False):
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        subject_id = self.app.subject_select.value or None
        sessions = self.app.get_selected_sessions()
        if subject_id is None or not sessions:
            self.pane.object = None
            return
        from ndnf_pipeline.plot.behavior_plots import plot_session_blocks_overview

        def work():
            return plot_session_blocks_overview(
                subject_id, sessions,
                force_uniform_range=self.range_control.enabled,
                uniform_force_range=self.range_control.get_range(),
                perf_log_yscale=self.perf_controls.log_scale,
                perf_smoothing_window=self.perf_controls.get_smoothing_window(),
                epochs=self.app.epoch_selector.get_selected_epochs(),
                **self.app.filter_controls.get_filter_kwargs())

        self.app.run_plot(work, self.pane)


# sentinel stored in BlockDetailTab._blocks_by_label for its "All blocks" pseudo-entry -
# distinguishable from any real block number (an int) so callers can tell them apart
ALL_BLOCKS = "all"


class BlockDetailTab:
    """6-panel detail figure for a single block of the selected session, or (via the "All
    blocks" entry in the block dropdown) for every block of the session laid out on one
    continuous trial-number/session-time axis - so a trial selection can span a block
    boundary, e.g. the last trial of one block through the first of the next.

    A trial multi-select restricts which trials feed the force-distribution and
    trajectory panels; the performance (quiescence/response) panel always shows every trial
    in the block (or session, in "All blocks" mode) regardless of that selection.
    """

    title = "Block Detail"

    def __init__(self, app):
        self.app = app
        self._block_guard = _Guard()
        self._trial_guard = _Guard()
        self._blocks_by_label = {}  # block_select label -> (session, block) or (session, ALL_BLOCKS)
        self.block_select = pn.widgets.Select(name="Block", options=[], width=130)
        self.range_control = UniformRangeControl(on_change=self.refresh)
        self.perf_controls = PerfAxisControls(on_change=self.refresh)
        refresh_btn = pn.widgets.Button(name="Refresh", button_type="primary", width=90)
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)

        self.block_select.param.watch(self._block_guard.wrap(lambda e: self.on_block_selected()), "value")
        refresh_btn.on_click(lambda e: self.refresh(force=True))

        self.trial_select = pn.widgets.MultiSelect(
            name="Trials for 2D hist & trajectories (none = all)", options=[], size=20, width=150)
        self.trial_select.param.watch(self._trial_guard.wrap(lambda e: self.refresh()), "value")
        all_btn = pn.widgets.Button(name="All", width=60)
        none_btn = pn.widgets.Button(name="None", width=60)
        all_btn.on_click(lambda e: self.select_all_trials())
        none_btn.on_click(lambda e: self.select_no_trials())

        self.pane = make_plot_pane()
        controls = pn.Row(self.block_select, self.range_control, self.perf_controls, refresh_btn, self.auto_refresh_cb)
        left = pn.Column(self.trial_select, pn.Row(all_btn, none_btn), width=170)
        body = pn.Row(left, self.pane)
        self.panel = pn.Column(controls, body)

    def on_session_changed(self):
        subject_id = self.app.subject_select.value or None
        sessions = self.app.get_selected_sessions()
        self._blocks_by_label = {}
        if subject_id is None or not sessions:
            with self._block_guard:
                self.block_select.options = []
            with self._trial_guard:
                self.trial_select.options = []
            self.pane.object = None
            self.app.update_shared_sample_interval()
            return
        multi_session = len(sessions) > 1
        try:
            pairs = []
            for session in sessions:
                blocks = offline_data.session_blocks(self.app.experiment, subject_id, session)
                pairs.extend((session, block) for block in blocks)
        except Exception as exc:
            self.app.report_error(exc)
            return
        labels = [f"s{session} b{block}" if multi_session else str(block) for session, block in pairs]
        self._blocks_by_label = dict(zip(labels, pairs))
        # "All blocks" lays every block of the session out on one continuous trial axis (see
        # plot_session_force_figure) - only offered for a single selected session, since
        # spanning several would make its target-LUT columns and trial list ambiguous about
        # which session's blocks they belong to
        if not multi_session and labels:
            self._blocks_by_label["All blocks"] = (sessions[0], ALL_BLOCKS)
            labels = labels + ["All blocks"]
        with self._block_guard:
            self.block_select.options = labels
            if labels:
                self.block_select.value = labels[0]
        if labels:
            self.on_block_selected()
        else:
            with self._trial_guard:
                self.trial_select.options = []
            self.pane.object = None
            self.app.update_shared_sample_interval()

    def on_block_selected(self, *_):
        self.reload_trials()
        self.app.update_shared_sample_interval()
        self.refresh()

    def get_selected_session_block(self):
        """(session, block) for whatever's currently picked in block_select, or (None, None).
        block is ALL_BLOCKS when the "All blocks" entry is picked."""
        return self._blocks_by_label.get(self.block_select.value, (None, None))

    def reload_trials(self):
        subject_id = self.app.subject_select.value or None
        session, block = self.get_selected_session_block()
        if subject_id is None or session is None:
            with self._trial_guard:
                self.trial_select.options = []
            return
        try:
            if block == ALL_BLOCKS:
                # every trial of the session, each row tagged with its own block so a boundary-
                # spanning selection stays legible
                rows = offline_data.session_trials_with_blocks(self.app.experiment, subject_id, session)
            else:
                rows = [(int(t), None) for t in offline_data.block_trials(self.app.experiment, subject_id,
                                                                          session, block)]
        except Exception as exc:
            self.app.report_error(exc)
            return
        with self._trial_guard:
            # label shown -> trial number
            self.trial_select.options = {(f"{t} (b{b})" if b is not None else str(t)): t for t, b in rows}
            self.trial_select.value = []

    def select_all_trials(self):
        with self._trial_guard:
            options = self.trial_select.options  # {label: trial number}, or [] when empty
            self.trial_select.value = list(options.values()) if isinstance(options, dict) else list(options)
        self.refresh()

    def select_no_trials(self):
        with self._trial_guard:
            self.trial_select.value = []
        self.refresh()

    def get_selected_trials(self):
        return [int(t) for t in self.trial_select.value]

    def refresh(self, *_, force=False):
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        subject_id = self.app.subject_select.value or None
        session, block = self.get_selected_session_block()
        if subject_id is None or session is None:
            return
        selected_trials = self.get_selected_trials()
        kwargs = dict(force_uniform_range=self.range_control.enabled,
                      uniform_force_range=self.range_control.get_range(),
                      perf_log_yscale=self.perf_controls.log_scale,
                      perf_smoothing_window=self.perf_controls.get_smoothing_window(),
                      trials=selected_trials or None,
                      epochs=self.app.epoch_selector.get_selected_epochs(),
                      **self.app.filter_controls.get_filter_kwargs())

        if block == ALL_BLOCKS:
            from ndnf_pipeline.plot.behavior_plots import plot_session_force_figure

            def work():
                return plot_session_force_figure(subject_id, session, **kwargs)
        else:
            from ndnf_pipeline.plot.behavior_plots import plot_block_force_figure

            def work():
                return plot_block_force_figure(subject_id, session, block, **kwargs)

        self.app.run_plot(work, self.pane)


class SubjectTrendTab:
    """Trial count / session duration / reward count / success rate for the selected
    subject's sessions -- a learning-curve view for judging day-to-day improvement. With
    "Show all sessions" unticked, only the sessions selected in the session list are shown."""

    title = "Subject Trend"

    def __init__(self, app):
        self.app = app
        refresh_btn = pn.widgets.Button(name="Refresh", button_type="primary", width=90)
        refresh_btn.on_click(lambda e: self.refresh(force=True))
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)
        self.all_sessions_cb = pn.widgets.Checkbox(name="Show all sessions", value=True)
        self.all_sessions_cb.param.watch(lambda e: self.refresh(), "value")
        self.style_control = PlotStyleControl(on_change=self.refresh)
        self.pane = make_plot_pane()
        self.panel = pn.Column(pn.Row(refresh_btn, self.auto_refresh_cb, self.all_sessions_cb, self.style_control),
                               self.pane)

    def on_subject_changed(self):
        self.refresh()

    def on_session_changed(self):
        if not self.all_sessions_cb.value:
            self.refresh()

    def refresh(self, *_, force=False):
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        subject_id, _ = self.app.get_selected_subject_session()
        if subject_id is None or self.app.experiment is None:
            self.pane.object = None
            return
        sessions = None if self.all_sessions_cb.value else (self.app.get_selected_sessions() or None)
        plot_style = self.style_control.style
        from ndnf_pipeline.plot.behavior_plots import plot_subject_behavior_trend

        def work():
            return plot_subject_behavior_trend(self.app.experiment, subject_id, sessions=sessions,
                                               plot_style=plot_style)

        self.app.run_plot(work, self.pane)


class TrialsPerMouseTab:
    """Trials-per-mouse bar chart plus overlaid per-session trends, for a selectable set of mice."""

    title = "Trials per Mouse"

    def __init__(self, app):
        self.app = app
        self._mice_loaded = False
        self._guard = _Guard()
        self.mouse_select = pn.widgets.MultiSelect(name="Mice to show", options=[], size=20, width=170)
        self.mouse_select.param.watch(self._guard.wrap(lambda e: self.refresh()), "value")
        all_btn = pn.widgets.Button(name="All", width=70)
        none_btn = pn.widgets.Button(name="None", width=70)
        all_btn.on_click(lambda e: self._select(list(self.mouse_select.options)))
        none_btn.on_click(lambda e: self._select([]))
        reload_btn = pn.widgets.Button(name="Reload mouse list", width=170)
        reload_btn.on_click(lambda e: self.reload_mice(force=True))
        refresh_btn = pn.widgets.Button(name="Refresh", button_type="primary", width=90)
        refresh_btn.on_click(lambda e: self.refresh(force=True))
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)
        self.style_control = PlotStyleControl(on_change=self.refresh)

        self.bar_pane = make_plot_pane()
        self.trend_pane = make_plot_pane()
        left = pn.Column(self.mouse_select, pn.Row(all_btn, none_btn), reload_btn,
                         pn.Row(refresh_btn, self.auto_refresh_cb), width=190)
        right = pn.Column(pn.pane.Markdown("**Total trials** (selected mice, or all mice if none selected)"),
                          self.bar_pane,
                          pn.pane.Markdown("**Session trends** (selected mice, color-coded)"),
                          self.style_control, self.trend_pane)
        self.panel = pn.Row(left, right)

    def on_subject_changed(self):
        # the mouse list only needs populating once a connection is established
        if not self._mice_loaded:
            self.reload_mice()

    def reload_mice(self, force=False):
        if self.app.lab is None or self.app.experiment is None:
            return
        if force:
            dj_connection.query_cache.clear()  # Reload button: always go back to the database
        try:
            mouse_ids = sorted(self.app.lab.Subject.fetch("subject_id").tolist())
            trial_nums = [len(self.app.experiment.SessionTrial() & {"subject_id": m}) for m in mouse_ids]
        except Exception as exc:
            self.app.report_error(exc)
            return
        mice = [m for m, n in zip(mouse_ids, trial_nums) if n > 0]
        previous = set(self.mouse_select.value)
        with self._guard:
            self.mouse_select.options = mice
            self.mouse_select.value = [m for m in mice if m in previous]
        self._mice_loaded = True
        self.refresh()

    def _select(self, mice):
        with self._guard:
            self.mouse_select.value = mice
        self.refresh()

    def refresh(self, *_, force=False):
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        if self.app.lab is None or self.app.experiment is None:
            return
        selected = list(self.mouse_select.value)
        plot_style = self.style_control.style
        from ndnf_pipeline.plot.behavior_plots import plot_trials_per_mouse, plot_subject_behavior_trends
        self.app.run_plot(lambda: plot_trials_per_mouse(self.app.lab, self.app.experiment,
                                                        subject_ids=selected or None), self.bar_pane)
        self.app.run_plot(lambda: plot_subject_behavior_trends(self.app.experiment, selected,
                                                               plot_style=plot_style), self.trend_pane)


WR_RANGES = {"All": None, "Last 14 days": 14, "Last 30 days": 30, "Last 60 days": 60}


class _SharedWRSelection:
    """Water Restriction and Water Plan share one mouse selection (institute, ended-epochs flag,
    selected WR epochs) and the model: every user change is published to app.wr_selection, and the other tab
    picks it up when it is shown (apply_shared, called on tab switch)."""

    _applying = False
    _pending = None   # epochs to select once the data is loaded

    def _selection(self):
        return {"institute": self.institute_select.value, "ended": self.ended_cb.value,
                "epochs": list(self.mouse_select.value), "model": self.model_select.value}

    def _publish(self, *_):
        self.app.wr_selection = self._selection()

    def _on_filter_changed(self, *_):
        if self._applying:
            return
        self.reload_mice()
        self._publish()

    def _watch_selection(self):
        self.institute_select.param.watch(self._on_filter_changed, "value")
        self.ended_cb.param.watch(self._on_filter_changed, "value")
        self.mouse_select.param.watch(self._guard.wrap(self._publish), "value")
        self.model_select.param.watch(self._guard.wrap(self._publish), "value")

    def _wanted_epochs(self, epochs, default):
        """Selection to apply after the epoch list was rebuilt: the shared one if pending, else the current one."""
        pending, self._pending = self._pending, None
        if pending is not None:
            return [e for e in pending if e in epochs]
        return [e for e in self.mouse_select.value if e in epochs] or default

    def apply_shared(self):
        shared = getattr(self.app, "wr_selection", None)
        if not shared or shared == self._selection():
            return
        self._applying = True
        try:
            self.institute_select.value = shared["institute"]
            self.ended_cb.value = shared["ended"]
            with self._guard:
                self.model_select.value = shared["model"]
        finally:
            self._applying = False
        self._pending = shared["epochs"]
        self.reload_mice()


class WaterRestrictionTab(_SharedWRSelection):
    """Weight, water and behavior (rewarded trials, time on task) over time for the selected WR epochs (mice);
    the top-bar subject is drawn thicker."""

    title = "Water Restriction"

    def __init__(self, app):
        self.app = app
        self.meas = None
        self.behavior = None   # load_behavior_days: rewarded trials and time on task per subject and day
        self._guard = _Guard()
        self.institute_select = pn.widgets.Select(name="Institute", options=["KOKI", "All"], value="KOKI", width=180)
        self.ended_cb = pn.widgets.Checkbox(name="Include ended WR epochs", value=False)
        self.mouse_select = pn.widgets.MultiSelect(name="Mice (WR epochs)", options=[], size=16, width=180)
        all_btn = pn.widgets.Button(name="All", width=70)
        none_btn = pn.widgets.Button(name="None", width=70)
        all_btn.on_click(lambda e: self._select(list(self.mouse_select.options)))
        none_btn.on_click(lambda e: self._select([]))
        reload_btn = pn.widgets.Button(name="Reload data", width=180)

        self.x_select = pn.widgets.RadioButtonGroup(options=["Date", "Days on WR"], value="Date", width=200)
        self.range_select = pn.widgets.Select(name="Time range", options=list(WR_RANGES), value="Last 30 days", width=140)
        self.after_cb = pn.widgets.Checkbox(name="Show weight after watering", value=False)
        from ndnf_pipeline.utils.water_restriction_model import MODELS
        self._models = MODELS
        self.show_model_cb = pn.widgets.Checkbox(name="Show model predictions", value=False)
        self.model_select = pn.widgets.Select(options={v[0]: k for k, v in MODELS.items()}, value="interval",
                                              width=420)
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)
        refresh_btn = pn.widgets.Button(name="Refresh", button_type="primary", width=90)
        self.app.sync_on_click((reload_btn, refresh_btn), "water_restriction", lambda: self.reload(force=True))
        for w in (self.mouse_select, self.x_select, self.range_select, self.after_cb, self.show_model_cb,
                  self.model_select):
            w.param.watch(self._guard.wrap(lambda e: self.refresh()), "value")
        self._watch_selection()

        self.pane = make_plot_pane()
        left = pn.Column(self.institute_select, self.ended_cb, self.mouse_select, pn.Row(all_btn, none_btn),
                         reload_btn, width=200)
        controls = pn.Row(self.x_select, self.range_select, self.after_cb, refresh_btn, self.auto_refresh_cb)
        model_row = pn.Row(self.show_model_cb, self.model_select,
                           pn.pane.Markdown("(same model as on Water Plan)", styles={"color": "gray"}))
        self.panel = pn.Row(left, pn.Column(controls, model_row, self.pane))

    def on_subject_changed(self):
        if self.meas is None:
            self.reload()
        else:
            self.refresh()

    def reload(self, force=False):
        if self.app.lab is None:
            return
        from ndnf_pipeline.utils.water_restriction_model import load_measurements, load_behavior_days
        try:
            # weighings and water must never come from the query cache (see QueryCache.bypass)
            with dj_connection.query_cache.bypass():
                self.meas = load_measurements(self.app.lab)
        except Exception as exc:
            self.app.report_error(exc)
            return
        try:
            self.behavior = load_behavior_days(self.app.experiment) if self.app.experiment is not None else None
        except Exception as exc:   # the weight/water plots still work without the behavior panel
            self.behavior = None
            self.app.report_error(exc)
        self.reload_mice(force=force)

    def reload_mice(self, force=False):
        if self.meas is None:
            return
        from ndnf_pipeline.utils.water_restriction_model import active_epochs
        institute = None if self.institute_select.value == "All" else self.institute_select.value
        if self.ended_cb.value:
            ep = self.meas.drop_duplicates("epoch")
            epochs = sorted(ep.loc[(ep["institute_id"] == institute) if institute else slice(None), "epoch"])
        else:
            epochs = sorted(active_epochs(self.meas, institute=institute)["epoch"])
        wanted = self._wanted_epochs(epochs, [] if self.ended_cb.value else list(epochs))
        with self._guard:
            self.mouse_select.options = epochs
            self.mouse_select.value = wanted
        self.refresh(force=force)

    def _select(self, epochs):
        with self._guard:
            self.mouse_select.value = epochs
        self._publish()
        self.refresh()

    def _predictions(self, model, epochs):
        """The model's past and next-weighing predictions, from the Water Plan tab's planner (loaded if needed)."""
        plan_tab = self.app.water_plan_tab
        if plan_tab.planner is None:
            plan_tab.refit()
        if plan_tab.planner is None:
            return None
        try:
            return plan_tab.planner.history_predictions(model, epochs)
        except Exception as exc:
            self.app.report_error(exc)
            return None

    def refresh(self, *_, force=False):
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        if self.meas is None:
            return
        from ndnf_pipeline.plot.water_plots import plot_wr_overview
        subject_id, _ = self.app.get_selected_subject_session()
        epochs = list(self.mouse_select.value)
        model = self.model_select.value
        predictions = self._predictions(model, epochs) if self.show_model_cb.value and epochs else None

        def work():
            return plot_wr_overview(self.meas, epochs, x_axis="date" if self.x_select.value == "Date" else "days",
                                    last_days=WR_RANGES[self.range_select.value],
                                    highlight=[e for e in epochs if e.split()[0] == subject_id],
                                    show_after_watering=self.after_cb.value,
                                    predictions=predictions, model_label=self._models[model][0],
                                    behavior=self.behavior)

        self.app.run_plot(work, self.pane)

INSTITUTE_DEFAULT = "KOKI"   # Water Status / Water Plan list the mice of this institute ("All" = every mouse)


def _status_table(status):
    """Water status as a display table (dates formatted, numbers rounded)."""
    t = status.drop(columns=["subject_id"]).copy()
    for col in ["last weighing", "last water", "routine (24 h)", "deadline"]:
        t[col] = t[col].dt.strftime("%a %m-%d %H:%M")
    return t.round(2)


class WaterStatusTab:
    """Mice currently on water restriction: hours since the last water and the 48 h deadline."""

    title = "Water Status"

    def __init__(self, app):
        self.app = app
        self.institute_select = pn.widgets.Select(name="Institute", options=[INSTITUTE_DEFAULT, "All"],
                                                   value=INSTITUTE_DEFAULT, width=120)
        self.institute_select.param.watch(lambda e: self.refresh(), "value")
        refresh_btn = pn.widgets.Button(name="Refresh", button_type="primary", width=90)
        self.app.sync_on_click((refresh_btn,), "water_restriction", lambda: self.refresh(force=True))
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)
        self.summary = pn.pane.Markdown("")
        self.pane = make_plot_pane()
        self.table = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width")
        self.panel = pn.Column(pn.Row(self.institute_select, refresh_btn, self.auto_refresh_cb),
                               self.summary, self.pane, self.table)

    def on_subject_changed(self):
        self.refresh()

    def refresh(self, *_, force=False):
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        if self.app.lab is None:
            return
        from ndnf_pipeline.utils.water_restriction_model import load_measurements, water_status
        from ndnf_pipeline.plot.water_plots import plot_hours_since_water
        subject_id, _ = self.app.get_selected_subject_session()
        institute = None if self.institute_select.value == "All" else self.institute_select.value

        def work():
            now = pd.Timestamp.now()
            # the deadline must come from the latest log, never from the query cache
            with dj_connection.query_cache.bypass():
                meas = load_measurements(self.app.lab)
            status = water_status(meas, now=now, institute=institute)
            overdue = status.loc[status["status"] == "OVERDUE", "epoch"].tolist()
            self.summary.object = (f"**{len(status)} mice on water restriction** (now {now:%Y-%m-%d %H:%M}). "
                                   + (f"<span style='color:red'>**OVERDUE - water immediately: {', '.join(overdue)}**</span>"
                                      if overdue else "No mouse is overdue."))
            self.table.object = _status_table(status)
            highlight = [e for e in status["epoch"] if e.split()[0] == subject_id]
            return plot_hours_since_water(status, highlight=highlight, now=now)

        self.app.run_plot(work, self.pane)


class WaterPlanTab(_SharedWRSelection):
    """How much water to give: model prediction for one or more mice on water restriction."""

    title = "Water Plan"

    def __init__(self, app):
        from ndnf_pipeline.utils.water_restriction_model import MODELS
        self.app = app
        self.planner = None
        self._models = MODELS
        self._guard = _Guard()

        self.institute_select = pn.widgets.Select(name="Institute", options=[INSTITUTE_DEFAULT, "All"],
                                                   value=INSTITUTE_DEFAULT, width=180)
        self.ended_cb = pn.widgets.Checkbox(name="Include ended WR epochs", value=False)
        self.mouse_select = pn.widgets.MultiSelect(name="Mice (WR epochs)", options=[], size=14, width=180)
        all_btn = pn.widgets.Button(name="All", width=70)
        none_btn = pn.widgets.Button(name="None", width=70)
        all_btn.on_click(lambda e: self._select(list(self.mouse_select.options)))
        none_btn.on_click(lambda e: self._select([]))
        refit_btn = pn.widgets.Button(name="Reload data", width=180)
        self.app.sync_on_click((refit_btn,), "water_restriction", self.refit)

        self.model_select = pn.widgets.Select(name="Model", options={v[0]: k for k, v in MODELS.items()},
                                              value="interval", width=420)
        self.model_info = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        self.fit_status = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        fit_btn = pn.widgets.Button(name="Fit selected model + save", width=200)
        fit_btn.on_click(lambda e: self.fit_selected())
        self.accuracy_table = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width")
        self.target_input = pn.widgets.FloatInput(name="Target X (% of baseline)", value=85.0, step=1, width=170)
        self.hours_input = pn.widgets.FloatInput(name="In Y hours (next weighing)", value=24.0, step=1, start=1, width=170)
        self.days_input = pn.widgets.IntInput(name="Projection (days)", value=7, start=1, end=30, width=130)
        self.water_input = pn.widgets.FloatInput(name="Daily water to project (ml, optional)", value=None, step=0.1,
                                                 start=0, width=220)
        self.weights_input = pn.widgets.TextInput(name="Weight now, if not yet logged (g)",
                                                  placeholder="e.g. M033 21.4, M034 22.0", width=320)
        self.earned_input = pn.widgets.TextInput(name="Water already earned today (ml)",
                                                 placeholder="e.g. M033 0.6", width=320)
        calc_btn = pn.widgets.Button(name="Calculate", button_type="primary", width=110)
        calc_btn.on_click(lambda e: self.refresh(force=True))
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)
        for w in (self.mouse_select, self.model_select, self.target_input, self.hours_input, self.days_input,
                  self.water_input):
            w.param.watch(self._guard.wrap(lambda e: self.refresh()), "value")
        self._watch_selection()

        self.notes = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        self.table = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width")
        self.pane = make_plot_pane()

        left = pn.Column(self.institute_select, self.ended_cb, self.mouse_select, pn.Row(all_btn, none_btn),
                         refit_btn, width=200)
        params = pn.Column(
            pn.Row(self.model_select, self.model_info),
            pn.Row(fit_btn, self.fit_status),
            pn.Row(self.target_input, self.hours_input, self.days_input, self.water_input),
            pn.Row(self.weights_input, self.earned_input, calc_btn, self.auto_refresh_cb),
        )
        accuracy = pn.Card(
            pn.pane.Markdown("Next-weight error when each model predicts forward in time (refit every day on "
                             "the earlier data only), computed when the model was fitted. Lower is better.",
                             styles={"font-size": "0.85em"}),
            self.accuracy_table, title="Model accuracy", collapsed=False, sizing_mode="stretch_width")
        self.panel = pn.Row(left, pn.Column(params, self.notes, self.table, self.pane, accuracy))

    def on_subject_changed(self):
        if self.planner is None and self.app.lab is not None:
            self.refit()

    def refit(self):
        if self.app.lab is None:
            return
        from ndnf_pipeline.utils.water_restriction_model import WaterPlanner
        self.app.status.object = "Loading water restriction data and the stored model fits..."
        try:
            with dj_connection.query_cache.bypass():   # weighings must be current
                self.planner = WaterPlanner(self.app.lab)
        except Exception as exc:
            self.app.report_error(exc)
            return
        self.app.status.object = "Ready."
        self._update_accuracy()
        self.reload_mice()

    def fit_selected(self):
        """Refit the selected model on the current data, validate it and save it to DataJoint."""
        if self.planner is None:
            return
        model = self.model_select.value
        self.app.status.object = f"Fitting and validating '{model}' (up to ~20 s)..."
        try:
            self.planner.fit_and_store(model)
        except Exception as exc:
            self.app.report_error(exc)
            self.app.status.object = "Fit failed - see error notification."
            return
        self.app.status.object = f"Saved a new fit of '{model}' to DataJoint."
        self._update_accuracy()
        self.refresh(force=True)

    def _update_accuracy(self):
        if self.planner is not None:
            self.accuracy_table.object = self.planner.accuracy_table().drop(columns="key").round(3)

    def _update_fit_status(self, model):
        if self.planner is None:
            self.fit_status.object = ""
            return
        age, text = self.planner.staleness(model)
        color = "gray" if age != age else "green" if age < 3 else "darkorange" if age < 14 else "red"
        self.fit_status.object = f"<span style='color:{color}'>**Model fit:** {text}</span>"

    def reload_mice(self):
        if self.planner is None:
            return
        institute = None if self.institute_select.value == "All" else self.institute_select.value
        epochs = self.planner.epochs(active_only=not self.ended_cb.value, institute=institute)
        subject_id, _ = self.app.get_selected_subject_session()
        wanted = self._wanted_epochs(epochs, [e for e in epochs if e.split()[0] == subject_id][-1:])
        with self._guard:
            self.mouse_select.options = epochs
            self.mouse_select.value = wanted
        self.refresh()

    def _select(self, epochs):
        with self._guard:
            self.mouse_select.value = epochs
        self._publish()
        self.refresh()

    def refresh(self, *_, force=False):
        model = self.model_select.value
        self.model_info.object = self._models[model][1]
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        if self.planner is None:
            return
        from ndnf_pipeline.utils.water_restriction_model import parse_per_mouse, MAX_HOURS_WITHOUT_WATER, ENV_MODEL_TERMS
        from ndnf_pipeline.plot.water_plots import plot_water_plan
        epochs = list(self.mouse_select.value)
        target, hours, days = self.target_input.value, self.hours_input.value, self.days_input.value
        water = self.water_input.value
        if None in (target, hours, days):
            return
        try:
            weights = parse_per_mouse(self.weights_input.value, epochs)
            earned = parse_per_mouse(self.earned_input.value, epochs)
        except ValueError as exc:
            pn.state.notifications.warning(str(exc))
            return
        p = self.planner
        self._update_fit_status(model)
        notes = [f"Water = everything the mouse drinks, incl. water earned in the task. "
                 f"Mice have received up to {p.max_observed_water:.1f} ml (99th percentile); more is extrapolation. "
                 f"Weighings loaded {p.now:%m-%d %H:%M}."]
        if model in ENV_MODEL_TERMS:
            notes.append(p.env_note)
        if hours > MAX_HOURS_WITHOUT_WATER:
            notes.insert(0, f"<span style='color:red'>**{hours:g} h is more than the {MAX_HOURS_WITHOUT_WATER} h limit "
                            f"without water.**</span>")
        self.notes.object = "  \n".join(notes)
        if epochs:
            try:
                self.table.object = p.plan(model, epochs, target, hours, days, weights, earned, water).round(2)
            except Exception as exc:
                self.app.report_error(exc)
        else:
            self.table.object = None

        def work():
            return plot_water_plan(p, model, epochs, target, hours, days, weights=weights, water_per_day=water)

        self.app.run_plot(work, self.pane)


# ---------------------------------------------------------------------------
# environment tab
# ---------------------------------------------------------------------------

ENV_RANGES = {"Last 2 days": 2, "Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30, "Last 90 days": 90,
              "All": None}
ENV_AVERAGING = {"Hourly": None, "6 hours": "6h", "Daily": "D"}


class EnvironmentTab:
    """Temperature, humidity and light of the environment sensors over time; the list and the legend give each
    sensor's location, the table below its current placement and latest reading. Loaded when first shown."""

    title = "Environment"

    def __init__(self, app):
        self.app = app
        self.readings = None
        self.placements = None
        self._guard = _Guard()
        self.sensor_select = pn.widgets.MultiSelect(name="Sensors (current location)", options={}, size=12, width=300)
        all_btn = pn.widgets.Button(name="All", width=70)
        none_btn = pn.widgets.Button(name="None", width=70)
        all_btn.on_click(lambda e: self._select(list(self.sensor_select.options.values())))
        none_btn.on_click(lambda e: self._select([]))
        reload_btn = pn.widgets.Button(name="Reload data", width=300)

        self.range_select = pn.widgets.Select(name="Time range", options=list(ENV_RANGES), value="Last 7 days", width=140)
        self.avg_select = pn.widgets.Select(name="Averaging", options=list(ENV_AVERAGING), value="Hourly", width=110)
        self.band_cb = pn.widgets.Checkbox(name="Hourly min-max band", value=True)
        self.log_light_cb = pn.widgets.Checkbox(name="Log light axis", value=False)
        self.auto_refresh_cb = pn.widgets.Checkbox(name="Auto refresh", value=True)
        refresh_btn = pn.widgets.Button(name="Refresh", button_type="primary", width=90)
        self.app.sync_on_click((reload_btn, refresh_btn), "environment", lambda: self.reload(force=True))
        for w in (self.sensor_select, self.range_select, self.avg_select, self.band_cb, self.log_light_cb):
            w.param.watch(self._guard.wrap(lambda e: self.refresh()), "value")

        self.pane = make_plot_pane()
        self.table = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width")
        left = pn.Column(self.sensor_select, pn.Row(all_btn, none_btn), reload_btn, width=320)
        controls = pn.Row(self.range_select, self.avg_select, self.band_cb, self.log_light_cb, refresh_btn,
                          self.auto_refresh_cb)
        self.panel = pn.Row(left, pn.Column(controls, self.pane, self.table))

    def on_shown(self):
        if self.readings is None:
            self.reload()

    def reload(self, force=False):
        if self.app.lab is None:
            return
        from ndnf_pipeline import environment
        from ndnf_pipeline.utils.water_restriction_model import load_placements, load_sensor_readings
        from ndnf_pipeline.plot.water_plots import sensor_table
        try:
            with dj_connection.query_cache.bypass():   # live sensor readings
                self.placements = load_placements(environment)
                self.readings = load_sensor_readings(environment, placements=self.placements)
        except Exception as exc:
            self.app.report_error(exc)
            return
        table = sensor_table(self.readings, self.placements)
        self.table.object = table
        options = ({f"{r.sensor}  {r.room}: {r.description}": r.sensor for r in table.itertuples(index=False)}
                   if len(table) else {})
        previous = set(self.sensor_select.value)
        with self._guard:
            self.sensor_select.options = options
            self.sensor_select.value = [v for v in options.values() if not previous or v in previous]
        self.refresh(force=force)

    def _select(self, sensors):
        with self._guard:
            self.sensor_select.value = sensors
        self.refresh()

    def refresh(self, *_, force=False):
        if force:
            dj_connection.query_cache.clear()  # Refresh button: always go back to the database
        if not force and not self.auto_refresh_cb.value:
            return
        if self.readings is None:
            return
        from ndnf_pipeline.plot.water_plots import plot_environment
        sensors = list(self.sensor_select.value)

        def work():
            return plot_environment(self.readings, sensors, last_days=ENV_RANGES[self.range_select.value],
                                    resample=ENV_AVERAGING[self.avg_select.value], show_range=self.band_cb.value,
                                    light_log=self.log_light_cb.value)

        self.app.run_plot(work, self.pane)


# ---------------------------------------------------------------------------
# problems tab
# ---------------------------------------------------------------------------

def _problem_table(rows, columns):
    """Rows as a styled table: certain errors red, suspicious values yellow."""
    if not rows:
        return None
    colors = {"error": "#f8d0d0", "check": "#fdeec4"}
    table = pd.DataFrame(rows, columns=columns)
    return table.style.hide(axis="index").apply(
        lambda r: [f"background-color: {colors[r.get('severity', 'error')]}; color: black; text-align: left"] * len(r),
        axis=1)


class ProblemsTab:
    """What went wrong while the GUI was open, and the logging errors in the metadata sheets. The tab's
    title shows how many there are."""

    title = "Problems"

    def __init__(self, app):
        self.app = app
        self.log = problems.ProblemLog()
        self.sheet_rows = []
        self.log_pane = pn.pane.DataFrame(None, sizing_mode="stretch_width")
        self.sheet_pane = pn.pane.DataFrame(None, sizing_mode="stretch_width")
        self.note = pn.pane.Markdown("Not checked yet.")
        clear_btn = pn.widgets.Button(name="Clear", width=90)
        clear_btn.on_click(lambda e: self.clear())
        self.check_btn = pn.widgets.Button(name="Download and check again", button_type="primary", width=200)

        async def on_check(event):
            await self.check(download=True)

        self.check_btn.on_click(on_check)
        self.panel = pn.Column(
            pn.Row(pn.pane.Markdown("### Since this page was opened"), clear_btn), self.log_pane,
            pn.pane.Markdown("### Errors in the metadata sheets - fix them in the Google Sheets"),
            pn.Row(self.check_btn, self.note), self.sheet_pane)

    def add(self, source, messages):
        self.log.add(source, messages)
        self._show()

    def clear(self):
        self.log.rows = []
        self._show()

    def _show(self):
        self.log_pane.object = _problem_table(self.log.rows, problems.LOG_COLUMNS)
        self.sheet_pane.object = _problem_table(self.sheet_rows, problems.SHEET_COLUMNS)
        self.app.set_tab_title(self, problems.tab_title(self.log, self.sheet_rows))

    async def check(self, download=False):
        """Check the sheets on another thread; with download, get the current procedures sheet first."""
        import datajoint as dj
        from ndnf_pipeline.ingest.refresh_metadata import download as download_sheets
        self.check_btn.disabled = True
        self.note.object = "Checking..."
        try:
            failed = await asyncio.to_thread(download_sheets, "procedures", dj.config) if download else []
            self.sheet_rows, self.note.object = await asyncio.to_thread(problems.check_sheets, dj.config, download)
            self.add("Google Drive", failed)
        except Exception as exc:
            self.app.report_error(exc)
        finally:
            self.check_btn.disabled = False


# ---------------------------------------------------------------------------
# video generation tab
# ---------------------------------------------------------------------------

class VideoGenerationTab:
    """Generate an annotated trial-range video for one block (or, via Block Detail's "All
    blocks" entry, a range spanning a block boundary), with an interactive crop tool.

    The block and trial range are inherited from the Block Detail tab (its block dropdown and
    its trial multi-select - "none selected" there means "every trial in the block/session")
    rather than picked here, so the video always matches whatever block/trials you're already
    looking at. In "All blocks" mode, the target-LUT overlay switches to match whichever block
    the currently-playing trial belongs to.

    Cropping uses a HoloViews BoxEdit rectangle drawn over the loaded frame (drag corners/edges
    to resize, drag the body to move) in place of Tkinter's matplotlib RectangleSelector.

    Wraps ndnf_pipeline.plot.videography_plots (load_trial_video_data / preview_last_frame /
    render_trial_video) - see that module for what each rendering parameter controls.
    """

    title = "Generate Video"

    def __init__(self, app):
        self.app = app
        # per-camera-slot crop state (1 = primary camera, 2 = optional second camera)
        self._cam = {
            1: dict(crop=(0, 0, 0, 0), frame_shape=None, box_stream=None),
            2: dict(crop=(0, 0, 0, 0), frame_shape=None, box_stream=None),
        }
        self._preview_clims = None
        self._preview_clims_2 = None
        self._output_dir = None
        self._render_queue = queue.Queue()
        self._render_progress_state = (0, 0)  # (n_done, n_total), written by the render thread
        self._inherited_session = None
        self._inherited_block = None
        self._inherited_trial_start = None
        self._inherited_trial_end = None
        # separate from _inherited_block being None, which (once synced) legitimately means
        # "All blocks" mode rather than "nothing picked yet"
        self._inherited_ready = False

        self.inherited_label = pn.pane.Markdown(
            "*(switch to the Block Detail tab and pick a block first)*")
        sync_btn = pn.widgets.Button(name="Refresh from Block Detail", width=180)
        sync_btn.on_click(lambda e: self.sync_from_block_detail())
        selectors = pn.Row(pn.widgets.StaticText(value="From Block Detail tab:", margin=(8, 5)),
                            self.inherited_label, sync_btn)

        self.camera_select = pn.widgets.Select(name="Camera 1", options=[], width=180)
        self.use_camera_2 = pn.widgets.Checkbox(name="Add a 2nd camera (stacked below camera 1)", value=False)
        self.camera_2_select = pn.widgets.Select(name="Camera 2", options=[], width=180, disabled=True)
        self.use_camera_2.param.watch(lambda e: self._on_camera2_toggle(), "value")
        self.camera_select.param.watch(self._update_default_filename, "value")
        self.camera_2_select.param.watch(self._update_default_filename, "value")
        self.use_camera_2.param.watch(self._update_default_filename, "value")
        cameras_row = pn.Row(self.camera_select, self.use_camera_2, self.camera_2_select)

        self.pad_start = pn.widgets.FloatInput(name="pad start (s)", value=1.0, width=90)
        self.pad_end = pn.widgets.FloatInput(name="pad end (s)", value=1.0, width=90)
        self.tail = pn.widgets.FloatInput(name="tail (s)", value=5, width=80)
        self.force_limit = pn.widgets.FloatInput(name="force limit (g)", value=10.0, width=90)
        self.clim_low = pn.widgets.FloatInput(name="clim low%", value=0, width=70)
        self.clim_high = pn.widgets.FloatInput(name="clim high%", value=95, width=70)
        self.speed = pn.widgets.FloatInput(name="speed", value=1.0, width=70)
        self.fps = pn.widgets.IntInput(name="fps", value=20, width=70)
        self.lang = pn.widgets.Select(name="lang", options=["en", "hu"], value="en", width=70)
        # imported here (not at module load) to match this tab's other lazy ndnf_pipeline
        # imports below - just a plain dict, so it doesn't actually need a DataJoint connection
        from ndnf_pipeline.plot.videography_plots import VIDEO_QUALITY_PRESETS, VIDEO_QUALITY_DEFAULT
        self._quality_presets = VIDEO_QUALITY_PRESETS
        self.quality_select = pn.widgets.Select(name="quality", options=list(VIDEO_QUALITY_PRESETS.keys()),
                                                  value=VIDEO_QUALITY_DEFAULT, width=90)
        self.quality_select.param.watch(self._update_default_filename, "value")
        params_row = pn.Row(self.pad_start, self.pad_end, self.tail, self.force_limit,
                             self.clim_low, self.clim_high, self.speed, self.fps, self.lang,
                             self.quality_select)

        # --- crop tool (camera 1) ---
        self.crop_label = {1: pn.widgets.StaticText(value="crop: left=0 right=0 top=0 bottom=0"),
                            2: pn.widgets.StaticText(value="crop: left=0 right=0 top=0 bottom=0")}
        self.crop_image_pane = {1: pn.pane.HoloViews(height=340, sizing_mode="stretch_width"),
                                 2: pn.pane.HoloViews(height=340, sizing_mode="stretch_width")}

        load_1 = pn.widgets.Button(name="Load frame", width=100)
        apply_1 = pn.widgets.Button(name="Apply crop", width=100)
        reset_1 = pn.widgets.Button(name="Reset crop", width=100)
        load_1.on_click(lambda e: self.load_frame_for_cropping(1))
        apply_1.on_click(lambda e: self.apply_crop(1))
        reset_1.on_click(lambda e: self.reset_crop(1))
        actions_cam1 = pn.Row(pn.widgets.StaticText(value="Camera 1 crop:", margin=(8, 5)),
                               load_1, apply_1, reset_1, self.crop_label[1])

        self.load_2_btn = pn.widgets.Button(name="Load frame", width=100, disabled=True)
        self.apply_2_btn = pn.widgets.Button(name="Apply crop", width=100, disabled=True)
        self.reset_2_btn = pn.widgets.Button(name="Reset crop", width=100, disabled=True)
        self.load_2_btn.on_click(lambda e: self.load_frame_for_cropping(2))
        self.apply_2_btn.on_click(lambda e: self.apply_crop(2))
        self.reset_2_btn.on_click(lambda e: self.reset_crop(2))
        actions_cam2 = pn.Row(pn.widgets.StaticText(value="Camera 2 crop:", margin=(8, 5)),
                               self.load_2_btn, self.apply_2_btn, self.reset_2_btn, self.crop_label[2])

        crop_body = pn.Row(
            pn.Column(pn.pane.Markdown("**Camera 1 crop** (drag the box edges)"), self.crop_image_pane[1]),
            pn.Column(pn.pane.Markdown("**Camera 2 crop** (drag the box edges)"), self.crop_image_pane[2]),
        )

        # --- preview / render ---
        self.preview_pane = make_plot_pane()
        self.preview_modal = pn.Modal(self.preview_pane, name="Video preview")

        preview_btn = pn.widgets.Button(name="Preview", width=90)
        preview_btn.on_click(lambda e: self.do_preview())

        self.output_dir_input = pn.widgets.TextInput(name="Output folder", width=340)
        cfg = dj_connection.load_gui_config()
        self.output_dir_input.value = cfg.get("video_output_dir") or "/home/coder/project/Videos"
        self.output_name_input = pn.widgets.TextInput(
            name="Output filename", value=f"video_{self.quality_select.value}.mp4", width=260)
        self._last_auto_name = self.output_name_input.value

        self.render_btn = pn.widgets.Button(name="Render video", button_type="primary", width=120)
        self.render_btn.on_click(lambda e: self.start_render())
        self.render_progress = pn.indicators.Progress(active=False, visible=False, width=150,
                                                        bar_color="info")

        actions2 = pn.Row(preview_btn, self.output_dir_input, self.output_name_input,
                           self.render_btn, self.render_progress)

        self.panel = pn.Column(
            selectors, cameras_row, params_row,
            actions_cam1, actions_cam2, crop_body,
            actions2, self.preview_modal,
        )

    # --- inherit block/trials from the Block Detail tab ---
    def on_session_changed(self):
        # sync first so _inherited_session reflects the actual session of whatever block is
        # selected in Block Detail (which may not be the app's "primary" selected session, once
        # more than one session is selected) - and sync reloads the cameras for that session.
        self.sync_from_block_detail()

    def reload_cameras(self):
        subject_id = self.app.subject_select.value or None
        session = self._inherited_session
        if session is None:
            _, session = self.app.get_selected_subject_session()
        prev_1, prev_2 = self.camera_select.value, self.camera_2_select.value
        if subject_id is None or session is None:
            self.camera_select.options = []
            self.camera_2_select.options = []
            return
        try:
            cameras = offline_data.session_cameras(subject_id, session)
        except Exception as exc:
            self.app.report_error(exc)
            return
        self.camera_select.options = cameras
        self.camera_2_select.options = cameras
        if cameras:
            # keep the user's picks if this session has them, else fall back to defaults
            self.camera_select.value = prev_1 if prev_1 in cameras else cameras[0]
            self.camera_2_select.value = (prev_2 if prev_2 in cameras
                                          else (cameras[1] if len(cameras) > 1 else cameras[0]))

    def _on_camera2_toggle(self):
        enabled = self.use_camera_2.value
        self.camera_2_select.disabled = not enabled
        for btn in (self.load_2_btn, self.apply_2_btn, self.reset_2_btn):
            btn.disabled = not enabled

    def sync_from_block_detail(self):
        """Re-sync block/trial range from Block Detail, then repopulate the camera dropdowns
        for whichever session that resolved to (it can change without the app's session
        selection changing, e.g. a block from another selected session is picked)."""
        try:
            self._sync_from_block_detail()
        finally:
            self.reload_cameras()

    def _sync_from_block_detail(self):
        """Re-read the Block Detail tab's block + trial selection (none selected there = every
        trial in the block/session) and convert it into the trial_start/trial_end
        load_trial_video_data expects: block-relative indices for a single picked block, or
        actual (session-absolute) trial numbers when Block Detail's "All blocks" entry is picked
        - see load_trial_video_data's own docstring for why those two mean different things.
        The session comes from whichever (session, block) Block Detail currently has picked -
        not necessarily the app's "primary" selected session, once more than one is selected
        there."""
        self._inherited_session = None
        self._inherited_block = None
        self._inherited_trial_start = None
        self._inherited_trial_end = None
        self._inherited_ready = False
        subject_id = self.app.subject_select.value or None
        session, block = self.app.block_detail_tab.get_selected_session_block()
        if subject_id is None or session is None:
            self.inherited_label.object = "*(switch to the Block Detail tab and pick a block first)*"
            self._update_default_filename()
            return
        block_label = self.app.block_detail_tab.block_select.value
        all_blocks_mode = (block == ALL_BLOCKS)
        try:
            all_trials = offline_data.block_trials(self.app.experiment, subject_id, session,
                                                   None if all_blocks_mode else block)
        except Exception as exc:
            self.app.report_error(exc)
            return
        if not all_trials:
            self.inherited_label.object = f"Block {block_label}: no trials in this block"
            self._update_default_filename()
            return
        selected = self.app.block_detail_tab.get_selected_trials()
        chosen = sorted(t for t in selected if t in all_trials) if selected else all_trials
        if not chosen:
            self.inherited_label.object = f"Block {block_label}: the selected trials aren't in this block"
            self._update_default_filename()
            return
        self._inherited_session = session
        self._inherited_block = None if all_blocks_mode else block
        if all_blocks_mode:
            self._inherited_trial_start = min(chosen)
            self._inherited_trial_end = max(chosen)
        else:
            self._inherited_trial_start = all_trials.index(min(chosen))
            self._inherited_trial_end = all_trials.index(max(chosen))
        self._inherited_ready = True
        if selected:
            self.inherited_label.object = (f"Block {block_label}: trials {min(chosen)}-{max(chosen)} "
                                            f"({len(chosen)} of {len(all_trials)} selected)")
        else:
            self.inherited_label.object = (f"Block {block_label}: all {len(all_trials)} trials "
                                            f"(trial numbers {all_trials[0]}-{all_trials[-1]})")
        self._update_default_filename()

    def _compute_default_filename(self):
        """Mirrors Tkinter's choose_output_path() default-name logic."""
        subject_id = self.app.subject_select.value or None
        session = self._inherited_session
        camera = self.camera_select.value
        camera_suffix = camera
        if self.use_camera_2.value and self.camera_2_select.value:
            camera_suffix = f"{camera}+{self.camera_2_select.value}"
        quality = self.quality_select.value
        if subject_id and session is not None and self._inherited_ready and camera:
            block_label = f"b{self._inherited_block}" if self._inherited_block is not None else "allblocks"
            return (f"{subject_id}_s{session}_{block_label}_"
                    f"t{self._inherited_trial_start}-{self._inherited_trial_end}_"
                    f"{camera_suffix}_{quality}.mp4")
        return f"video_{quality}.mp4"

    def _update_default_filename(self, *_):
        """Keep the filename field auto-populated as block/trial/camera selection changes,
        without clobbering a name the user has deliberately typed in themselves - only
        overwrite it if it still matches the last value *we* auto-generated."""
        new_name = self._compute_default_filename()
        if self.output_name_input.value == self._last_auto_name:
            self.output_name_input.value = new_name
        self._last_auto_name = new_name

    # --- widget value parsing ---
    def _current_params(self):
        """Read + validate the inherited block/trial-range plus the camera selection(s). Returns
        load_trial_video_data kwargs, or None (after reporting the problem) if something
        required is missing/invalid."""
        subject_id = self.app.subject_select.value or None
        session = self._inherited_session
        camera = self.camera_select.value
        camera_2 = self.camera_2_select.value if self.use_camera_2.value else None
        if subject_id is None or session is None:
            self.app.report_error(RuntimeError("Select a subject and session first."))
            return None
        if not self._inherited_ready:
            self.app.report_error(RuntimeError(
                "Pick a block (and, optionally, trials) on the Block Detail tab first, "
                "then click 'Refresh from Block Detail'."))
            return None
        if not camera:
            self.app.report_error(RuntimeError("No camera recordings available for this session."))
            return None
        if self.use_camera_2.value and not camera_2:
            self.app.report_error(RuntimeError("Pick a second camera, or uncheck 'Add a 2nd camera'."))
            return None
        return dict(subject_id=subject_id, session=session, block=self._inherited_block,
                    trial_start=self._inherited_trial_start, trial_end=self._inherited_trial_end,
                    camera_name=camera, camera_name_2=camera_2,
                    pad_start=self.pad_start.value or 1.0, pad_end=self.pad_end.value or 1.0,
                    # same shared trace-filter control used by Session Overview / Block Detail,
                    # so the video's trace is smoothed the same way as whatever you were just
                    # looking at there - see load_trial_video_data's filter_method docs
                    **self.app.filter_controls.get_filter_kwargs())

    def _quality_preset(self):
        return self._quality_presets.get(self.quality_select.value, self._quality_presets['ultra'])

    def _render_kwargs(self):
        return dict(
            clim_pct=(self.clim_low.value or 0, self.clim_high.value or 95),
            tail_s=self.tail.value or 5,
            force_axis_limit=self.force_limit.value or 10.0,
            lang=self.lang.value or "en",
            dpi=self._quality_preset()['dpi'],
        )

    # --- crop tool ---
    def _build_crop_view(self, slot, rgb, crop=(0, 0, 0, 0)):
        """rgb: HxWx3 float array in [0,1] (as returned by _prepare_frame). Displays it with an
        editable HoloViews rectangle seeded from `crop`, and wires up a fresh BoxEdit stream."""
        h, w = rgb.shape[:2]
        left, right, top, bottom = crop
        x0, x1 = left, max(w - right, left + 1)
        y0, y1 = bottom, max(h - top, bottom + 1)
        img = hv.RGB(rgb, bounds=(0, 0, w, h)).opts(
            responsive=True, aspect=w / h if h else 1, xaxis=None, yaxis=None,
            toolbar="above", active_tools=["box_edit"])
        rectangles = hv.Rectangles([(x0, y0, x1, y1)]).opts(
            fill_alpha=0.15, fill_color="red", line_color="red", line_width=2)
        box_stream = streams.BoxEdit(source=rectangles, num_objects=1)
        self._cam[slot]["box_stream"] = box_stream
        self._cam[slot]["frame_shape"] = (h, w)
        self.crop_image_pane[slot].object = img * rectangles

    def load_frame_for_cropping(self, slot):
        params = self._current_params()
        if params is None:
            return
        if slot == 2 and not params.get("camera_name_2"):
            self.app.report_error(RuntimeError("Pick a second camera first."))
            return
        self.app.status.object = f"Loading frame (camera {slot})..."
        try:
            from ndnf_pipeline.plot.videography_plots import load_trial_video_data, preview_last_frame, _prepare_frame
            data = load_trial_video_data(**params)
            render_kwargs = self._render_kwargs()
            dashboard_fig, last_frame, clims, last_frame_2, clims_2 = preview_last_frame(
                data, crop=(0, 0, 0, 0), crop_2=(0, 0, 0, 0) if params.get("camera_name_2") else None,
                clim_pct=render_kwargs["clim_pct"])
            plt.close(dashboard_fig)
            frame = last_frame if slot == 1 else last_frame_2
            frame_clims = clims if slot == 1 else clims_2
            rgb = _prepare_frame(frame, (0, 0, 0, 0), frame_clims)
            cam = self._cam[slot]
            self._build_crop_view(slot, rgb, crop=cam["crop"])
            self.app.status.object = f"Frame loaded (camera {slot}) - drag the crop box, then click 'Apply crop'."
        except Exception as exc:
            self.app.report_error(exc)
            self.app.status.object = "Failed to load frame - see error notification."

    def apply_crop(self, slot):
        cam = self._cam[slot]
        box_stream = cam["box_stream"]
        frame_shape = cam["frame_shape"]
        if box_stream is None or frame_shape is None:
            self.app.report_error(RuntimeError("Load a frame for cropping first."))
            return
        h, w = frame_shape
        data = box_stream.data
        if not data or not data.get("x0"):
            cam["crop"] = (0, 0, 0, 0)
        else:
            x_min, x_max = sorted((data["x0"][-1], data["x1"][-1]))
            y_min, y_max = sorted((data["y0"][-1], data["y1"][-1]))
            left = int(round(max(0, x_min)))
            right = int(round(max(0, w - x_max)))
            top = int(round(max(0, h - y_max)))
            bottom = int(round(max(0, y_min)))
            cam["crop"] = (left, right, top, bottom)
        left, right, top, bottom = cam["crop"]
        self.crop_label[slot].value = f"crop: left={left} right={right} top={top} bottom={bottom}"

    def reset_crop(self, slot):
        cam = self._cam[slot]
        cam["crop"] = (0, 0, 0, 0)
        self.crop_label[slot].value = "crop: left=0 right=0 top=0 bottom=0"
        if cam["frame_shape"] is not None:
            h, w = cam["frame_shape"]
            rectangles = hv.Rectangles([(0, 0, w, h)]).opts(
                fill_alpha=0.15, fill_color="red", line_color="red", line_width=2)
            box_stream = streams.BoxEdit(source=rectangles, num_objects=1)
            cam["box_stream"] = box_stream
            img = self.crop_image_pane[slot].object.get(0) if self.crop_image_pane[slot].object else None
            if img is not None:
                self.crop_image_pane[slot].object = img * rectangles

    # --- preview / render ---
    def do_preview(self):
        params = self._current_params()
        if params is None:
            return
        self.app.status.object = "Building preview..."
        try:
            from ndnf_pipeline.plot.videography_plots import load_trial_video_data, preview_last_frame
            data = load_trial_video_data(**params)
            render_kwargs = self._render_kwargs()
            crop_2 = self._cam[2]["crop"] if params.get("camera_name_2") else None
            fig, last_frame, clims, last_frame_2, clims_2 = preview_last_frame(
                data, crop=self._cam[1]["crop"], crop_2=crop_2, **render_kwargs)
            self._preview_clims = clims
            self._preview_clims_2 = clims_2
            show_figure(self.preview_pane, fig)
            self.preview_modal.show()
            self.app.status.object = "Preview ready."
        except Exception as exc:
            self.app.report_error(exc)
            self.app.status.object = "Preview failed - see error notification."

    def start_render(self):
        output_dir = (self.output_dir_input.value or "").strip()
        output_name = (self.output_name_input.value or "").strip()
        if not output_dir or not output_name:
            self.app.report_error(RuntimeError("Set an output folder and filename first."))
            return
        output_path = str(Path(output_dir) / output_name)
        params = self._current_params()
        if params is None:
            return
        render_kwargs = self._render_kwargs()
        bitrate = self._quality_preset()['bitrate']
        speed = self.speed.value or 1.0
        fps = self.fps.value or 20
        crop = self._cam[1]["crop"]
        crop_2 = self._cam[2]["crop"] if params.get("camera_name_2") else None
        clims = self._preview_clims
        clims_2 = self._preview_clims_2 if params.get("camera_name_2") else None

        cfg = dj_connection.load_gui_config()
        cfg["video_output_dir"] = output_dir
        dj_connection.save_gui_config(cfg)

        self.render_btn.disabled = True
        self.render_progress.visible = True
        self.render_progress.active = True
        self.render_progress.value = -1  # indeterminate until the first real (n_done, n_total) report arrives
        self._render_progress_state = (0, 0)
        # the database reads happen here, on the server thread (the DataJoint connection isn't
        # thread-safe); the render thread below only reads the video files and draws frames
        self.app.status.object = "Loading the video data..."
        try:
            from ndnf_pipeline.plot.videography_plots import load_trial_video_data
            data = load_trial_video_data(**params)
        except Exception as exc:
            self.render_btn.disabled = False
            self.render_progress.active = False
            self.render_progress.visible = False
            self.app.report_error(exc)
            self.app.status.object = "Render failed - see error notification."
            return
        self.app.status.object = "Rendering video... this can take a while."

        def work():
            try:
                from ndnf_pipeline.plot.videography_plots import render_trial_video, save_render_params
                # called from the render worker/polling thread, not Panel's event-loop thread -
                # so it only stashes the numbers; _poll_render_queue (running on the event loop
                # via add_periodic_callback) is what actually touches the render_progress widget
                _, used_clims, used_clims_2 = render_trial_video(
                    data, output_path, video_fps=fps, playback_speed=speed,
                    crop=crop, crop_2=crop_2, clims=clims, clims_2=clims_2, bitrate=bitrate,
                    progress_callback=lambda n_done, n_total: setattr(
                        self, '_render_progress_state', (n_done, n_total)),
                    **render_kwargs)
                params_path = save_render_params(
                    data, output_path, video_fps=fps, playback_speed=speed,
                    crop=crop, crop_2=crop_2, clims=used_clims, clims_2=used_clims_2,
                    bitrate=bitrate, **render_kwargs)
                self._render_queue.put(("done", (output_path, params_path)))
            except Exception as exc:
                self._render_queue.put(("error", exc))

        threading.Thread(target=work, daemon=True).start()
        self._poll_handle = pn.state.add_periodic_callback(self._poll_render_queue, period=300)

    def _poll_render_queue(self):
        n_done, n_total = self._render_progress_state
        if n_total > 0:
            self.render_progress.active = False
            self.render_progress.max = n_total
            self.render_progress.value = n_done
        try:
            status, payload = self._render_queue.get_nowait()
        except queue.Empty:
            return
        self._poll_handle.stop()
        self.render_progress.active = False
        self.render_progress.visible = False
        self.render_progress.value = -1  # back to indeterminate default, ready for the next render
        self.render_btn.disabled = False
        if status == "done":
            output_path, params_path = payload
            self.app.status.object = f"Video saved: {output_path}  (params: {params_path})"
            pn.state.notifications.success(f"Video saved:\n{output_path}\n\nParams saved:\n{params_path}",
                                            duration=0)
        else:
            self.app.status.object = "Render failed - see error notification."
            self.app.report_error(payload)


# ---------------------------------------------------------------------------
# main app
# ---------------------------------------------------------------------------

class DownloadDialog:
    """"Download sessions...": save the picked sessions of a subject to a folder on this machine
    (the one running the server), so browsing them afterwards needs no database round trips (see
    offline_data.py). Optionally includes what the Generate Video tab needs: the per-trial video
    data and the raw video files.

    Downloaded sessions are read as they were when downloaded - Refresh doesn't refetch them;
    downloading again does. The data download runs one session per periodic-callback tick (so the
    progress bar updates in between), the video copy on its own thread since it only touches files.
    """

    def __init__(self, app):
        self.app = app
        self._sessions = []          # (session, session_date) per option, in option order
        self._poll = None
        self._copy_progress = queue.Queue()
        self.subject_select = pn.widgets.Select(name="Subject", options={NO_SUBJECT_LABEL: ""}, value="", width=180)
        self.subject_select.param.watch(lambda e: self.load_sessions(), "value")
        self.session_select = pn.widgets.MultiSelect(name="Sessions (ctrl/shift-click for several)", options={},
                                                     size=12, width=460)
        self.include_videos = pn.widgets.Checkbox(
            name="Include videos (video files + data for the Generate Video tab)", value=False)
        dirs = offline_data.download_dirs()
        self.folder_input = pn.widgets.TextInput(name="Download folder (on the machine running this server)",
                                                 value=str(dirs[-1]) if dirs else str(Path.home() / "ndnf_downloads"),
                                                 width=460)
        self.download_btn = pn.widgets.Button(name="Download", button_type="primary", width=110)
        self.download_btn.on_click(lambda e: self.start_download())
        self.remove_btn = pn.widgets.Button(name="Remove local copy", width=150)
        self.remove_btn.on_click(lambda e: self.remove_selected())
        self.progress = pn.indicators.Progress(value=0, max=1, width=460, visible=False)
        self.message = pn.pane.Markdown("Downloaded sessions are marked (local). Refresh doesn't refetch them - "
                                        "download again to update one.", styles={"font-size": "0.85em"})
        self.modal = pn.Modal(pn.Column(self.subject_select, self.session_select, self.include_videos,
                                        self.folder_input, pn.Row(self.download_btn, self.remove_btn),
                                        self.progress, self.message),
                              name="Download sessions")

    def show(self):
        if self.app.experiment is None:
            pn.state.notifications.warning("Connect to the database first.")
            return
        self.subject_select.options = dict(self.app.subject_select.options)
        self.subject_select.value = self.app.subject_select.value
        self.load_sessions()
        self.modal.show()

    def load_sessions(self):
        subject_id = self.subject_select.value
        self._sessions = []
        if not subject_id or self.app.experiment is None:
            self.session_select.options = {}
            return
        try:
            sessions, dates = (self.app.experiment.Session() & {"subject_id": subject_id}).fetch(
                "session", "session_date", order_by="session DESC")
        except Exception as exc:
            self.app.report_error(exc)
            return
        downloaded = offline_data.downloaded_sessions(subject_id)
        options = {}
        for session, date in zip(sessions.tolist(), dates):
            entry = downloaded.get(session)
            label = f"{session} — {date}"
            if entry is not None:
                videos = ", with videos" if entry["videos"] else ""
                label += f"   (local{videos}, {entry['downloaded_at'][:10]})"
            options[label] = session
            self._sessions.append((session, date))
        self.session_select.options = options
        self.session_select.value = []

    def _set_busy(self, busy):
        self.download_btn.disabled = busy
        self.remove_btn.disabled = busy

    def start_download(self):
        subject_id = self.subject_select.value
        dates = dict(self._sessions)
        selected = [(s, dates[s]) for s in self.session_select.value]
        folder = (self.folder_input.value or "").strip()
        if not subject_id or not selected or not folder:
            pn.state.notifications.warning("Pick one or more sessions and a download folder.")
            return
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        include_videos = self.include_videos.value
        offline_data.register_download_dir(folder)
        self._set_busy(True)
        self.progress.visible = True
        self.progress.max, self.progress.value = len(selected), 0
        state = dict(i=0, videos=[], problems=[])

        def step():
            i = state["i"]
            if i == len(selected):
                self._poll.stop()
                self._after_data(folder, subject_id, len(selected), state["videos"], state["problems"])
                return
            session, date = selected[i]
            self.message.object = f"Downloading {subject_id} session {session} ({i + 1}/{len(selected)})..."
            try:
                keys, video_files, problems = offline_data.download_session_data(
                    self.app.experiment, folder, subject_id, session, include_videos)
            except Exception as exc:
                self._poll.stop()
                self.app.report_error(exc)
                self._set_busy(False)
                self.message.object = (f"Download failed at session {session} - see the error notification. "
                                       f"Sessions before it were saved.")
                self.app.populate_sessions()
                return
            videos = video_files if include_videos else []
            offline_data.record_download(folder, subject_id, session, date, keys, videos)
            state["videos"].extend(videos)
            state["problems"].extend(f"s{session} {p}" for p in problems)
            state["i"] = i + 1
            self.progress.value = i + 1

        self._poll = pn.state.add_periodic_callback(step, period=200)

    def _after_data(self, folder, subject_id, n_sessions, videos, problems):
        def finish(message=None):
            self._set_busy(False)
            self.progress.visible = False
            self.load_sessions()
            self.app.populate_sessions()
            if message is None:
                message = f"Downloaded {n_sessions} session(s) to {folder}."
                if problems:
                    message += (f" {len(problems)} view(s) couldn't be built (they fail the same way in the "
                                f"GUI), e.g. {problems[0]}")
            self.message.object = message

        if not videos:
            finish()
            return
        self.message.object = f"Copying {len(videos)} video file(s)..."

        def copy():
            try:
                offline_data.copy_videos(videos, folder,
                                         progress=lambda done, total: self._copy_progress.put((done, total)))
                self._copy_progress.put("done")
            except Exception as exc:
                self._copy_progress.put(exc)

        def poll():
            try:
                while True:
                    item = self._copy_progress.get_nowait()
                    if item == "done":
                        self._poll.stop()
                        finish()
                        return
                    if isinstance(item, Exception):
                        self._poll.stop()
                        self.app.report_error(item)
                        finish("Video copy failed - see the error notification. The data was saved; "
                               "download again with videos to retry.")
                        return
                    done, total = item
                    self.progress.max, self.progress.value = max(int(total), 1), int(done)
                    self.message.object = f"Copying videos: {done / 1024 ** 3:.2f} of {total / 1024 ** 3:.2f} GB"
            except queue.Empty:
                pass

        threading.Thread(target=copy, daemon=True).start()
        self._poll = pn.state.add_periodic_callback(poll, period=300)

    def remove_selected(self):
        subject_id = self.subject_select.value
        downloaded = offline_data.downloaded_sessions(subject_id)
        selected = [s for s in self.session_select.value if s in downloaded]
        if not selected:
            pn.state.notifications.info("None of the selected sessions are downloaded.")
            return
        for session in selected:
            offline_data.remove_download(downloaded[session]["folder"], subject_id, session)
        self.message.object = f"Removed the local copy of {len(selected)} session(s)."
        self.load_sessions()
        self.app.populate_sessions()


class BehaviorGUI:
    def __init__(self):
        self.lab = None
        self.experiment = None
        self._sessions_by_label = {}

        self.status = pn.pane.Markdown("Not connected.",
                                        styles={"font-size": "0.85em", "color": "var(--panel-secondary-color, #666)"})

        self._subject_guard = _Guard()
        self._session_guard = _Guard()
        self.subject_select = pn.widgets.Select(name="Subject", options={NO_SUBJECT_LABEL: ""}, value="", width=160)
        self.session_select = pn.widgets.MultiSelect(name="Session(s) (ctrl/shift-click to compare several)",
                                                       options=[], size=8, width=280)
        self.subject_select.param.watch(self._subject_guard.wrap(lambda e: self.on_subject_selected()), "value")
        self.session_select.param.watch(self._session_guard.wrap(lambda e: self.on_session_selected()), "value")

        reload_btn = pn.widgets.Button(name="Reload subjects", width=130)
        reload_btn.on_click(lambda e: self.reload_subjects(force=True))
        self.download_dialog = DownloadDialog(self)
        download_btn = pn.widgets.Button(name="Download sessions...", width=160)
        download_btn.on_click(lambda e: self.download_dialog.show())
        # whether the selected session(s) ran with the Instantaneous setting ON - stored per block
        # as Block.feedback_type ('*_position' = instantaneous, '*_speed' = accumulating)
        self.instantaneous = pn.pane.Markdown("", width=260)
        # the NDNF procedures sheet's training-log entries for each selected session's date
        self.training_log = pn.pane.Markdown("", styles={"font-size": "0.85em"})
        settings_btn = pn.widgets.Button(name="DataJoint config...", width=150)
        settings_btn.on_click(lambda e: self.settings_modal.show())

        self.config_file_selector = pn.widgets.FileSelector(str(Path.home()), file_pattern="*.json")
        use_config_btn = pn.widgets.Button(name="Use this config", button_type="primary", width=140)
        use_config_btn.on_click(lambda e: self._use_selected_config())
        self.settings_modal = pn.Modal(
            pn.Column(
                pn.pane.Markdown("Select your DataJoint config file (dj_local_conf*.json):"),
                self.config_file_selector, use_config_btn),
            name="DataJoint connection")

        top_bar = pn.Row(self.subject_select, self.session_select, self.instantaneous,
                         pn.Column(reload_btn, download_btn),
                         pn.Spacer(sizing_mode="stretch_width"), settings_btn)
        training_log_card = pn.Card(self.training_log, title="Training log (NDNF procedures sheet)",
                                    collapsed=False, sizing_mode="stretch_width")

        # Epoch selection and trace filtering apply to force data, not to a specific tab, so one
        # shared instance of each lives here (above the tabs) and is read by both Session
        # Overview and Block Detail -- changing either is immediately reflected in both, rather
        # than each tab tracking its own, independently-driftable copy.
        self.epoch_selector = EpochSelector(on_change=self._on_shared_force_controls_changed)
        self.filter_controls = TraceFilterControls(on_change=self._on_shared_force_controls_changed)
        shared_force_controls = pn.Column(self.epoch_selector, self.filter_controls)

        self.session_overview_tab = SessionOverviewTab(self)
        self.block_detail_tab = BlockDetailTab(self)
        self.subject_trend_tab = SubjectTrendTab(self)
        self.trials_per_mouse_tab = TrialsPerMouseTab(self)
        self.water_restriction_tab = WaterRestrictionTab(self)
        self.water_status_tab = WaterStatusTab(self)
        self.water_plan_tab = WaterPlanTab(self)
        self.environment_tab = EnvironmentTab(self)
        self.video_generation_tab = VideoGenerationTab(self)
        self.problems_tab = ProblemsTab(self)
        self._tabs = (self.session_overview_tab, self.block_detail_tab, self.subject_trend_tab,
                      self.trials_per_mouse_tab, self.water_restriction_tab, self.water_status_tab,
                      self.water_plan_tab, self.environment_tab, self.video_generation_tab, self.problems_tab)

        self.tabs_widget = pn.Tabs(*[(t.title, t.panel) for t in self._tabs], dynamic=False)
        # the video tab inherits its block/trial selection from Block Detail, which can change
        # without a session change (different block, different trial selection) - resync on
        # every tab switch so it's never showing a stale block/trial range
        self.tabs_widget.param.watch(self._on_tab_changed, "active")

        self.layout = pn.Column(
            pn.pane.Markdown("# NDNF Behavior Pipeline Viewer"),
            top_bar,
            training_log_card,
            shared_force_controls,
            self.settings_modal,
            self.download_dialog.modal,
            self.tabs_widget,
            self.status,
        )

        pn.state.onload(self.startup_connect)

    def _on_tab_changed(self, event):
        if self._tabs[event.new] in (self.water_restriction_tab, self.water_plan_tab):
            self._tabs[event.new].apply_shared()
        if not self.subject_select.value and self._tabs[event.new] in (
                self.trials_per_mouse_tab, self.water_restriction_tab, self.water_status_tab, self.water_plan_tab):
            # these don't need a mouse selected in the top bar: load them when first opened
            self._tabs[event.new].on_subject_changed()
        if self._tabs[event.new] is self.environment_tab:
            self.environment_tab.on_shown()
        if self._tabs[event.new] is self.video_generation_tab:
            self.video_generation_tab.sync_from_block_detail()

    def set_tab_title(self, tab, title):
        i = self._tabs.index(tab)
        if self.tabs_widget._names[i] != title:
            # a new wrapper each time: Panel keeps the old title if the contents are the same object
            self.tabs_widget[i] = (title, pn.Column(tab.panel))

    def _on_shared_force_controls_changed(self):
        self.session_overview_tab.refresh()
        self.block_detail_tab.refresh()

    def update_shared_sample_interval(self):
        """Refresh the shared filter controls' "(~N samples)" hints for whichever block is
        current: Block Detail's own selection if it has one, else the session's first block
        (so the hint is still useful from the Session Overview tab, which has no single
        block of its own)."""
        subject_id, session = self.get_selected_subject_session()
        if subject_id is None or session is None:
            self.filter_controls.set_sample_interval(None)
            return
        block_session, block = self.block_detail_tab.get_selected_session_block()
        if block is not None:
            session = block_session
        # "All blocks" mode has no single block of its own either - same fallback as no block
        # picked yet
        if block is None or block == ALL_BLOCKS:
            try:
                blocks = offline_data.session_blocks(self.experiment, subject_id, session)
            except Exception as exc:
                self.report_error(exc)
                self.filter_controls.set_sample_interval(None)
                return
            block = blocks[0] if blocks else None
        if block is None:
            self.filter_controls.set_sample_interval(None)
            return
        from ndnf_pipeline.plot.behavior_plots import estimate_force_sample_interval

        try:
            sample_interval_s = estimate_force_sample_interval(subject_id, session, block)
        except Exception as exc:
            self.report_error(exc)
            sample_interval_s = None
        self.filter_controls.set_sample_interval(sample_interval_s)

    # --- connection ---
    def startup_connect(self):
        dj_config_path = dj_connection.get_dj_config_path()
        if not dj_config_path or not Path(dj_config_path).exists():
            self.status.object = "No DataJoint config selected yet - use 'DataJoint config...' above."
            self.settings_modal.show()
            return
        self.connect(dj_config_path)

    def _use_selected_config(self):
        selected = self.config_file_selector.value
        if not selected:
            pn.state.notifications.warning("Pick a dj_local_conf*.json file first.")
            return
        path = selected[0]
        dj_connection.set_dj_config_path(path)
        self.settings_modal.hide()
        self.connect(path)

    def connect(self, dj_config_path):
        self.status.object = f"Connecting using {dj_config_path} ..."
        try:
            conn, lab, experiment = dj_connection.connect(dj_config_path)
        except Exception as exc:
            self.report_error(exc)
            self.status.object = "Connection failed. Use 'DataJoint config...' above."
            return
        self.lab = lab
        self.experiment = experiment
        offline_data.register_saved_download_dirs()
        self.status.object = f"Connected as {conn.get_user()}  |  config: {dj_config_path}"
        self.reload_subjects()
        pn.state.execute(self.problems_tab.check)   # in the background

    # --- subject / session population ---
    def reload_subjects(self, force=False):
        if self.lab is None:
            return
        if force:
            dj_connection.query_cache.clear()  # Reload button: always go back to the database
        try:
            subject_ids = sorted(self.lab.Subject.fetch("subject_id").tolist())
        except Exception as exc:
            self.report_error(exc)
            return
        with self._subject_guard:
            # nothing is loaded until the user picks a mouse (a session can be huge)
            selected = self.subject_select.value if self.subject_select.value in subject_ids else ""
            self.subject_select.options = {NO_SUBJECT_LABEL: "", **{s: s for s in subject_ids}}
            self.subject_select.value = selected
        if selected:
            self.on_subject_selected()
        else:
            self.populate_sessions()   # clears whatever was shown before

    def on_subject_selected(self):
        self.populate_sessions()
        self._notify_tabs("on_subject_changed")

    def populate_sessions(self):
        subject_id = self.subject_select.value
        self._sessions_by_label = {}
        if not subject_id or self.experiment is None:
            with self._session_guard:
                self.session_select.options = []
            self.on_session_selected()
            return
        try:
            sessions, dates = (self.experiment.Session() & {"subject_id": subject_id}).fetch(
                "session", "session_date", order_by="session DESC")
        except Exception as exc:
            self.report_error(exc)
            return
        downloaded = offline_data.downloaded_sessions(subject_id)
        labels = [f"{s} — {d}" + ("  (local)" if s in downloaded else "")
                  for s, d in zip(sessions.tolist(), dates)]
        self._sessions_by_label = dict(zip(labels, sessions.tolist()))
        with self._session_guard:
            self.session_select.options = labels
            # default to the most recent session only - multi-session comparison is opt-in
            # (ctrl/shift-click more sessions in the widget)
            self.session_select.value = [labels[0]] if labels else []
        self.on_session_selected()

    def on_session_selected(self):
        self.update_instantaneous_label()
        self.update_training_log()
        self._notify_tabs("on_session_changed")

    def update_instantaneous_label(self):
        """Show whether each selected session ran with the Instantaneous setting ON or OFF
        (per block, when a session mixes both), from Block.feedback_type."""
        subject_id = self.subject_select.value or None
        sessions = self.get_selected_sessions()
        if subject_id is None or not sessions:
            self.instantaneous.object = ""
            return
        try:
            described = [(s, offline_data.describe_instantaneous(
                offline_data.session_block_feedback_types(self.experiment, subject_id, s))) for s in sessions]
        except Exception:
            self.instantaneous.object = "**Instantaneous:** unknown"
            return
        if len(described) == 1:
            self.instantaneous.object = f"**Instantaneous:** {described[0][1]}"
        else:
            self.instantaneous.object = "**Instantaneous:**  \n" + "  \n".join(f"s{s}: {d}" for s, d in described)

    def update_training_log(self):
        subject_id = self.subject_select.value or None
        sessions = self.get_selected_sessions()
        if subject_id is None or not sessions:
            self.training_log.object = ""
            return
        try:
            results = [(s, *offline_data.session_procedures_log(self.experiment, self.lab, subject_id, s))
                       for s in sessions]
        except Exception as exc:
            self.training_log.object = f"*Training log unavailable: {exc}*"
            return
        parts = []
        for session, session_date, entries, source in results:
            head = f"**Session {session} ({session_date})**"
            if source == "datajoint":
                head += (" *- sheet CSV not reachable, DataJoint log only (no training type / rig / preset / "
                         "behavior notes)*")
            parts.append(head)
            if not entries:
                parts.append("*no training-log entry for this date*")
            for e in entries:
                # live lookup in the Telekinesis presets folder; a downloaded session keeps the
                # match saved at download time when that folder isn't on this computer
                try:
                    match = offline_data.preset_instantaneous(e["preset"])
                except Exception:
                    match = None
                if match is not None or "preset_match" not in e:
                    e["preset_match"] = match
                # a fenced block keeps the column layout and stops sheet text being read as markdown
                parts.append("```\n" + offline_data.format_training_entry(e) + "\n```")
        self.training_log.object = "\n\n".join(parts)

    def _notify_tabs(self, hook_name):
        for tab in self._tabs:
            hook = getattr(tab, hook_name, None)
            if hook is not None:
                hook()

    def get_selected_sessions(self):
        """Every currently selected session, sorted ascending (chronological by session id)."""
        return sorted(self._sessions_by_label[label] for label in self.session_select.value)

    def get_selected_subject_session(self):
        """Subject + the "primary" (first) selected session, for tabs that only need one -
        Subject Trend / Water Restriction / Water Status use just the subject, and the
        shared sample-interval hint falls back to this when Block Detail has no block picked."""
        subject_id = self.subject_select.value or None
        sessions = self.get_selected_sessions()
        return subject_id, (sessions[0] if sessions else None)

    # --- plotting / error helpers ---
    def sync_on_click(self, buttons, kind, then):
        """Make these buttons download the metadata of this kind ('water_restriction' or 'environment')
        from Google Drive and ingest it, then call then() to reload the tab. Problems go to the Problems tab, but
        then() runs regardless, so the tab always shows what is in the database."""
        async def on_click(event):
            if self.lab is None:
                return
            import datajoint as dj
            from ndnf_pipeline.ingest.refresh_metadata import download, ingest
            for button in buttons:
                button.disabled = True
            self.status.object = f"Updating the {kind.replace('_', ' ')} data from Google Drive..."
            try:
                # only the download runs on another thread (a slow one must not block the other
                # users of the server); the database connection stays on this one
                failed = await asyncio.to_thread(download, kind, dj.config)
                # the ingestion compares the sheet to the database, never to the query cache
                with dj_connection.query_cache.bypass():
                    failed += ingest(kind, dj)
                self.status.object = "Ready."
                then()
                if failed:
                    self.problems_tab.add("Metadata update", failed)
                    pn.state.notifications.warning(failed[0] if len(failed) == 1 else
                                                   f"{len(failed)} problems, see the Problems tab", duration=8000)
            except Exception as exc:
                self.report_error(exc)
            finally:
                for button in buttons:
                    button.disabled = False

        for button in buttons:
            button.on_click(on_click)

    def run_plot(self, work_fn, pane):
        self.status.object = "Plotting..."
        try:
            fig = work_fn()
        except Exception as exc:
            self.report_error(exc)
            self.status.object = "Plot failed - see error notification."
            return
        show_figure(pane, fig)
        self.status.object = "Ready."

    def report_error(self, exc):
        # print_exc() would print nothing useful for errors reported outside an except block
        # (e.g. from the render queue); the traceback travels on the exception object itself
        traceback.print_exception(exc)
        self.problems_tab.add("GUI", [f"{type(exc).__name__}: {exc}"])
        pn.state.notifications.error(str(exc), duration=0)


def create_app():
    gui = BehaviorGUI()
    return gui.layout


# `panel serve` (and `pn.serve` below) re-execute this module once per browser
# session, so module-level state here is already per-session - the standard
# Panel pattern is to build + .servable() at the top level when running under
# a server, and only fall back to pn.serve(...) for `python this_file.py`.
if pn.state.curdoc:
    create_app().servable(title="NDNF Behavior Pipeline Viewer")

if __name__ == "__main__":
    pn.serve(create_app, port=5006, address="0.0.0.0", show=False,
              allow_websocket_origin=["*"], title="NDNF Behavior Pipeline Viewer")
