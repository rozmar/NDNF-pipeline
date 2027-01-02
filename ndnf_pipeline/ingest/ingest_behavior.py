#%
import harp
from .. import lab, experiment, videography
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
import json
from PIL import Image
from zoneinfo import ZoneInfo
from ..analysis_log import log_execution
from .recover_software_events import RECOVERED_SOFTWARE_EVENTS
#%%
# per rig: camera name in the rig config -> device name in lab.Device (same physical camera)
_CAMERA_ALIASES = {'Behavior_0': {'MainCamera': 'FrontCamera', 'SecondCamera': 'SideCamera'}}

_SESSION_FORMATS = [
    '%Y%m%dT%H%M%S',
    '%Y-%m-%dT%H%M%SZ',
    '%Y-%m-%dT%H%M%S.%fZ',
]

# Bonsai's LUT sampling order (Aind.Behavior.Telekinesis commit 1064097, deployed 2026-09-10 16:08 +0200):
# before it, GetSubPixel2D read the TIFF as row <- Action0, col <- Action1; from then on as
# row <- Action1, col <- Action0. Checked against CurrentActionVector.csv for every block whose LUT
# can tell the two apart. 1D LUTs are always read row <- Action0.
_LUT_ROW_ACTION_SWITCH = datetime(2026, 9, 10, 14, 8, 20, tzinfo=ZoneInfo('UTC'))
# session folder -> row action, for folders whose logged sampling contradicts the date rule above
_LUT_ROW_ACTION_OVERRIDES = {}


def _recording_end_time(data_dict, loadcell_t, trial_start_time):
    """End of a recording (raw Harp time): its EndExperiment / EndSessionTime software event,
    else its last load cell sample. Used as the end of the recording's last trial.

    This used to be the last reward (v2/v3) or last TrialOutcome (v1), which for a last trial
    without a reward - the usual case when the session is stopped mid-trial - lies in an
    earlier trial: the trial then ended before it started, got no video frames, and the rest
    of the recording belonged to no trial.
    """
    for name in ('EndExperiment', 'EndSessionTime'):
        events = data_dict.get(name) or []
        if events and events[-1]['timestamp'] > trial_start_time:
            return events[-1]['timestamp']
    if len(loadcell_t) and loadcell_t[-1] > trial_start_time:
        return float(loadcell_t[-1])
    return trial_start_time


def _lut_row_action(session_folder, folder_datetime, forcemap_im):
    if forcemap_im.ndim < 2 or forcemap_im.shape[1] == 1:
        return 0
    if session_folder in _LUT_ROW_ACTION_OVERRIDES:
        return _LUT_ROW_ACTION_OVERRIDES[session_folder]
    return 0 if folder_datetime < _LUT_ROW_ACTION_SWITCH else 1


def _rig_slopes(data_dict, rig_output_dict):
    # per-channel load-cell slope Bonsai applied before sampling the LUT: Action = (raw - baseline) * slope.
    # This is the 'Slope' of the rig file / task GUI, not the grams calibration. The value logged in
    # the session wins; otherwise the rig file; otherwise 1.
    slopes = {}
    calibration = ((rig_output_dict or {}).get('harp_load_cells') or {}).get('calibration') or {}
    for channel in calibration.get('channels') or []:
        slopes[channel['channel']] = float(channel.get('slope', 1.0))
    for entry in data_dict.get('LoadCellCalibration', []):
        if 'Slope' in entry['data']:
            slopes[entry['data']['LoadCellIndex']] = float(entry['data']['Slope'])
    return slopes


def _lut_in_channel_space(forcemap_im, action_limits, action_channel, row_action, p_to_g, rig_slopes):
    # Re-express a block's LUT in the index space of TrialForceTrace.TrialForceAxis: array dim d is
    # load-cell channel d, and target_force_axes[d] is that channel's force in grams (raw Harp sign,
    # baseline-relative), ascending. Bonsai reads the TIFF with row <- Action[row_action] and
    # col <- the other Action, where Action[a] = (raw[channel] - baseline) * rig_slope[channel] and
    # pixel i along that dim sits at action_min + i * (action_max - action_min) / (n - 1).
    lut = np.asarray(forcemap_im)
    force_axes = {}
    for dim, action in ((0, row_action), (1, 1 - row_action)):
        channel = action_channel[action]
        grams_per_unit = p_to_g[channel][0] / rig_slopes.get(channel, 1.0)
        action_min, action_max = action_limits[action]
        force_axes[channel] = np.linspace(grams_per_unit * action_min, grams_per_unit * action_max, lut.shape[dim])
    if sorted(force_axes) != [0, 1]:
        raise ValueError('LUT actions must be fed by load-cell channels 0 and 1, got {}'.format(action_channel))
    if action_channel[row_action] != 0:
        lut = lut.T
    for dim in (0, 1):
        if force_axes[dim][-1] < force_axes[dim][0]:
            force_axes[dim] = force_axes[dim][::-1]
            lut = np.flip(lut, axis=dim)
    return np.ascontiguousarray(lut), force_axes

def _session_folder_datetime(subject_id, rig, session_folder):
    # (local datetime, data version) of a raw session folder named <subject_id>_<UTC timestamp>
    session_str = session_folder[len(subject_id)+1:]
    for fmt in _SESSION_FORMATS:
        try:
            session_datetime = datetime.strptime(session_str, fmt)
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"Unrecognized session folder format: {session_str!r}")
    session_datetime = session_datetime.replace(tzinfo=ZoneInfo("UTC"))
    if 'AIND' in rig:
        return session_datetime.astimezone(ZoneInfo("America/Los_Angeles")), 'v1'
    session_datetime = session_datetime.astimezone(ZoneInfo("Europe/Budapest"))
    if session_datetime < datetime(2026, 2, 22, tzinfo=ZoneInfo('Europe/Budapest')):
        return session_datetime, 'v2'
    return session_datetime, 'v3'


def _session_raw_folders(dj, subject_id, rig, session_date):
    # raw folders of one session, chronologically: every <subject_id>_* folder recorded on session_date
    behavior_folder = os.path.join(dj.config['path.raw_data'], 'behavior', rig, subject_id)
    if not os.path.isdir(behavior_folder):
        return []
    folders = []
    for session_folder in sorted(os.listdir(behavior_folder)):
        if not session_folder.startswith(subject_id + '_'):
            continue
        session_datetime, data_version = _session_folder_datetime(subject_id, rig, session_folder)
        if session_datetime.date() == session_date:
            folders.append((session_datetime, os.path.join(behavior_folder, session_folder)))
    return [path for _, path in sorted(folders)]


def _to_float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _is_valid_training_type(value):
    if pd.isna(value):
        return False
    value = str(value).strip()
    return value not in ('', '-') and value.lower() != 'none'

def _is_habituation_training_type(value):
    if pd.isna(value):
        return False
    return 'habituation' in str(value).strip().lower()

def _first_non_empty(*values):
    for value in values:
        if pd.isna(value):
            continue
        value = str(value).strip()
        if value not in ('', '-'):
            return value
    return ''

def _resolve_rig_for_subject(dj, subject_id):
    # fallback for rows where the Water Restriction sheet doesn't record a Rig:
    # find it by locating the subject's raw data folder among the known rigs
    behavior_root = os.path.join(dj.config['path.raw_data'], 'behavior')
    matches = [rig_candidate for rig_candidate in os.listdir(behavior_root)
               if os.path.isdir(os.path.join(behavior_root, rig_candidate, subject_id))]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print('multiple rigs found for subject {}: {}, cannot resolve automatically'.format(subject_id, matches))
    return None

VALVE_OUTPUT_BIT = 0x08        # Harp Behavior output line of the water valve (SupplyPort0)
VALVE_MATCH_WINDOW = (-0.05, 1.0)  # (s) a valve opening this close to a GiveReward event belongs to it

def _read_valve_openings(session_dir):
    # every water valve opening in one raw folder, read from the Harp Behavior board:
    # the rig writes the pulse length (ms) to register 49 (PulseSupplyPort0) and then opens the
    # valve by writing the valve bit to register 34 (OutputSet).
    # returns (opening times, pulse lengths in s, register-49 write times, register-49 values in s)
    # in the Harp clock of the SoftwareEvents, or None if the registers were not logged
    harp_dir = os.path.join(session_dir, 'behavior', 'Behavior.harp')
    pulse_path = os.path.join(harp_dir, 'Behavior_49.bin')
    output_set_path = os.path.join(harp_dir, 'Behavior_34.bin')
    if not (os.path.exists(pulse_path) and os.path.exists(output_set_path)):
        return None
    pulse = harp.read(pulse_path, keep_type=True)
    output_set = harp.read(output_set_path, keep_type=True)
    if len(pulse) == 0 or len(output_set) == 0:   # empty register files (e.g. crashed recording)
        return None
    pulse = pulse.sort_index()
    pulse_t = pulse.index.values
    pulse_s = pulse[0].values.astype(float) / 1000
    writes = output_set[(output_set['MessageType'] == 'WRITE') & ((output_set[0].values.astype(int) & VALVE_OUTPUT_BIT) > 0)]
    open_t = writes.index.values
    in_effect = np.searchsorted(pulse_t, open_t, side='right') - 1
    open_s = np.where(in_effect >= 0, pulse_s[np.clip(in_effect, 0, None)], np.nan)
    return open_t, open_s, pulse_t, pulse_s

def _spout_csv_times(t):
    # times of the rows of SpoutPosition.csv. The rig writes a row every ~1 ms, but stamps it with
    # the latest message of a 500 Hz Harp clock, so consecutive rows share a time stamp
    # (Aind.Behavior.Telekinesis issue 46). Rows with the same stamp are spread evenly until the
    # next stamp, at most 1 ms apart.
    t = np.asarray(t, float).copy()
    if len(t) == 0:
        return t
    first = np.flatnonzero(np.r_[True, np.diff(t) != 0])
    stamps = t[first]
    # in some recordings a single stamp at the turn of a second is off by 1 s (or 255 s), between
    # two good ones: put it halfway between them
    before, after = stamps[:-2], stamps[2:]
    middle = (before + after) / 2
    wrong = (after >= before) & (after - before < 0.1) & (np.abs(stamps[1:-1] - middle) > 0.1)
    stamps[1:-1][wrong] = middle[wrong]
    n_rows = np.diff(np.r_[first, len(t)])
    t = np.maximum.accumulate(np.repeat(stamps, n_rows))
    first = np.flatnonzero(np.r_[True, np.diff(t) > 0])
    n_rows = np.diff(np.r_[first, len(t)])
    gap = np.r_[np.diff(t[first]), 0.002]
    step = np.minimum(gap / n_rows, 0.001)
    return t + (np.arange(len(t)) - np.repeat(first, n_rows)) * np.repeat(step, n_rows)

def _feedback_from_action(action_t, action, data_dict):
    # feedback shown on the monitor when the motor is off (human sessions), 0: start, 1: target.
    # Same calculation as the rig (ObserveResponse.bonsai), which logs only the momentary action:
    # from go until the end of the response the action is integrated (speed feedback; trapezoids,
    # never below the lower threshold) or taken as it is (position feedback), then scaled between
    # the lower and the upper threshold. 0 outside of the response period.
    feedback = np.zeros(len(action_t))
    go_times = np.array([e['timestamp'] for e in data_dict.get('ResponsePeriod', [])])
    end_times = np.array([e['timestamp'] for e in data_dict.get('IsValidTrial', [])])
    trials = data_dict.get('Trial', [])
    for trial, next_trial in zip(trials, trials[1:] + [None]):
        trial_end = np.inf if next_trial is None else next_trial['timestamp']
        go = go_times[(go_times > trial['timestamp']) & (go_times < trial_end)]
        if len(go) == 0:
            continue
        end = end_times[(end_times > go[0]) & (end_times < trial_end)]
        i0, i1 = np.searchsorted(action_t, [go[0], end[0] if len(end) else trial_end])
        if i1 <= i0:
            continue
        settings = trial['data']['response_period']['action']
        lower = settings['lower_action_threshold']['distribution_parameters']['value']
        upper = settings['upper_action_threshold']['distribution_parameters']['value']
        value = action[i0:i1]
        if settings.get('action_type') != 'instantaneous':   # not saved before May 2026: integrated
            steps = 0.5 * (value[1:] + value[:-1]) * np.diff(action_t[i0:i1])
            total = np.r_[0, np.cumsum(steps)]
            value = total + np.maximum.accumulate(np.maximum(lower - total, 0))   # floor at lower
        feedback[i0:i1] = np.clip((value - lower) / (upper - lower), 0, 1)
    return feedback

def _read_motor_position(session_dir, rig_dict):
    # lickport position in one raw folder, from the step counter of the Harp StepperDriver
    # (register 90, AccumulatedSteps, logged at 10 Hz): the steps the driver has actually made,
    # unlike SpoutPosition.csv, which is the commanded position. There is no encoder on the rigs.
    # returns (times in the Harp clock of the SoftwareEvents, position in mm), or None if not logged
    path = os.path.join(session_dir, 'behavior', 'StepperDriver.harp', 'StepperDriver_90.bin')
    if not os.path.exists(path):
        return None
    steps = harp.read(path, keep_type=True)
    if len(steps) == 0:   # empty register file (e.g. crashed recording)
        return None
    steps = steps[steps['MessageType'] == 'EVENT']
    if len(steps) == 0:
        return None
    manipulator = rig_dict['manipulator']
    calibration = manipulator['calibration']
    calibration = calibration.get('input', calibration)
    axis = manipulator.get('spout_axis') or 2   # not in the rig files before May 2026: always y1
    full_step_mm = calibration['full_step_to_mm'][{1: 'x', 2: 'y1', 3: 'y2', 4: 'z'}[axis]]
    resolution = next(a['microstep_resolution'] for a in calibration['axis_configuration'] if a['axis'] == axis)
    mm_per_step = full_step_mm / (8 * 2 ** resolution)   # resolution 0, 1, 2, 3: 8, 16, 32, 64 microsteps
    return steps.index.values, steps[axis - 1].values * mm_per_step

def _valve_time_from_rig_calibration(rig_output_dict, reward_size):
    # what the rig software turns reward_amount into: (amount - offset) / slope ms, with the
    # water valve calibration of the rig file (used only when the Harp registers are missing)
    try:
        calibration = rig_output_dict['calibration']['water_valve']
        return (reward_size - calibration['offset']) / calibration['slope'] / 1000
    except (KeyError, TypeError, ZeroDivisionError):
        return None

def _reward_valve_duration(valve_openings, reward_timestamp, fallback):
    # (s) how long the valve was open for the reward given at reward_timestamp (Harp clock)
    if valve_openings is not None:
        open_t, open_s, pulse_t, pulse_s = valve_openings
        candidates = np.where((open_t >= reward_timestamp + VALVE_MATCH_WINDOW[0]) &
                              (open_t <= reward_timestamp + VALVE_MATCH_WINDOW[1]) & ~np.isnan(open_s))[0]
        if len(candidates):
            return float(open_s[candidates[0]])
        in_effect = np.searchsorted(pulse_t, reward_timestamp, side='right') - 1
        if in_effect >= 0:
            return float(pulse_s[in_effect])   # no opening logged: pulse length that was set at the time
    return fallback

def _extract_block_trial_params(trial_statistics, data_version, tasklogic_dict, session_dict):
    # pulls everything needed to set up a block's task settings out of a single
    # block's trial_statistics dict (either a live ActiveBlock event or, for v1 /
    # single-block sessions, tasklogic_dict['...']['block_statistics'][0])
    has_cue = trial_statistics['response_period']['has_cue']
    if data_version == 'v1':
        #old version of data structure. -  VVVVVVVVVV
        reward_size = trial_statistics['left_harvest']['amount']
        valve_open_time = trial_statistics['left_harvest']['amount']*0.05 # placeholder; reward events use the Harp valve log when available
        #old version of data structure. -   AAAAAAAAAAA
        # # old logic here: VVVVVVVVVVVVVV
        loadcell_limits_dict_ = {0:[tasklogic_dict['task_parameters']['operation_control']['force']['force_lookup_table']['left_min'],# TODO is it true that left corresponds to loadcell 0???
                                    tasklogic_dict['task_parameters']['operation_control']['force']['force_lookup_table']['left_max']],
                                1:[tasklogic_dict['task_parameters']['operation_control']['force']['force_lookup_table']['right_min'],
                                    tasklogic_dict['task_parameters']['operation_control']['force']['force_lookup_table']['right_max']]}
        loadcell_offset = tasklogic_dict['task_parameters']['operation_control']['force']['force_lookup_table']['offset']# offset and scale is also here!!
        loadcell_scale = tasklogic_dict['task_parameters']['operation_control']['force']['force_lookup_table']['scale']# offset and scale is also here!!
        lut_reference_name = 'ForceLut'
        cached_threshold = trial_statistics['left_harvest']['upper_force_threshold'] # old logic
        force_duration = trial_statistics['left_harvest']['force_duration'] # old logic
        start_end_mm = trial_statistics['left_harvest']['continuous_feedback']['converter_lut_output'] # old logic
        action_channel = {0: 0, 1: 1}
    elif data_version in ['v2','v3']:
        reward_size = trial_statistics['response_period']['action']['reward_amount']['distribution_parameters']['value']
        valve_open_time = reward_size*0.05 # placeholder; reward events use the Harp valve log when available
        lut_reference_name = trial_statistics.get('lut_reference') or trial_statistics.get('sampler', {}).get('lut_reference')
        if not lut_reference_name:
            lut_reference_name = 'gaussian_2d'
            print('No lut_reference found in tasklogic dict for session {}, using default {}'.format(session_dict,lut_reference_name))

        loadcell_limits_dict_ = {0:[tasklogic_dict['task_parameters']['operation_control']['action_luts'][lut_reference_name]['action0_min'],# TODO is it true that left corresponds to loadcell 0???
                                    tasklogic_dict['task_parameters']['operation_control']['action_luts'][lut_reference_name]['action0_max']],
                                1:[tasklogic_dict['task_parameters']['operation_control']['action_luts'][lut_reference_name]['action1_min'],
                                    tasklogic_dict['task_parameters']['operation_control']['action_luts'][lut_reference_name]['action1_max']]}

        loadcell_offset = tasklogic_dict['task_parameters']['operation_control']['action_luts'][lut_reference_name]['offset']# offset and scale is also here!!
        loadcell_scale = tasklogic_dict['task_parameters']['operation_control']['action_luts'][lut_reference_name]['scale']# offset and scale is also here!!
        cached_threshold = trial_statistics['response_period']['action']['upper_action_threshold']['distribution_parameters']['value'] # new logic
        force_duration = trial_statistics['response_period']['action']['action_duration']['distribution_parameters']['value'] # new logic
        if trial_statistics['response_period']['action']['continuous_feedback'] is None:
            start_end_mm = [0,0]
        else:
            start_end_mm = trial_statistics['response_period']['action']['continuous_feedback']['converter_lut_output'] # new logic
        # load-cell channel feeding each Action (LoadCellActionSource.channel, swapped on 2026-09-10)
        action_channel = {a: (trial_statistics.get('action_source_{}'.format(a)) or {}).get('channel', a) for a in (0, 1)}
    return {
        'reward_size': reward_size,
        'valve_open_time': valve_open_time,
        'loadcell_limits_dict_': loadcell_limits_dict_,
        'loadcell_offset': loadcell_offset,
        'loadcell_scale': loadcell_scale,
        'lut_reference_name': lut_reference_name,
        'cached_threshold': cached_threshold,
        'force_duration': force_duration,
        'start_end_mm': start_end_mm,
        'has_cue': has_cue,
        'action_channel': action_channel,
    }

def _session_default_feedback_type(dj, subject_id, session_dict, session_info_dict, data_version):
    """Session-wide feedback type, before the per-block correction of _block_feedback_type.
    Mice (and every v1 session) always ran 1D feedback. Human sessions mixed 0D/1D/2D, which is
    only recorded in the session notes ('1d'/'2d'/'no feedback', plus 'position' for the older
    sessions that did not save the Instantaneous setting); a human with no such note must be
    listed in the Task_protocol_metadata sheet, and is then 1D."""
    if data_version == 'v1' or 'human' not in subject_id:
        return '1D_speed'
    notes = session_info_dict['notes'].lower()
    modality = 'position' if 'position' in notes else 'speed'
    if '1d' in notes:
        return '1D_' + modality
    if '2d' in notes:
        return '2D_' + modality
    if 'no feedback' in notes:
        return '0D_speed'
    df_task_protocol_metadata = pd.read_csv(os.path.join(dj.config['path.metadata'], 'NDNF behavior notes_Task_protocol_metadata.csv'))
    if subject_id in df_task_protocol_metadata['subject'].values:
        return '1D_speed'
    raise ValueError(
        "Could not determine feedback_type for subject_id={!r}, session={!r}. "
        "Notes={!r} did not contain '1d'/'2d'/'no feedback', and subject is not in "
        "'NDNF behavior notes_Task_protocol_metadata.csv'. "
        "Add this subject to one of those sources.".format(
            subject_id, session_dict.get('session'), session_info_dict['notes']))


def _block_feedback_type(default_feedback_type, trial_statistics):
    """Feedback type actually used by one block: the task GUI's "Instantaneous" checkbox is
    saved in the task logic as response_period.action.action_type - 'instantaneous'
    (position feedback) or 'integrated' (speed feedback). The dimensionality (1D/2D/0D) still
    comes from default_feedback_type; sessions without action_type keep the default."""
    try:
        action_type = trial_statistics['response_period']['action'].get('action_type')
    except (KeyError, TypeError, AttributeError):
        return default_feedback_type
    dimensions = default_feedback_type.split('_')[0]
    if action_type == 'instantaneous':
        return dimensions + '_position'
    if action_type == 'integrated':
        return dimensions + '_speed'
    return default_feedback_type


def _finalize_block(block_dict_list, sessiontrial_dict_list, subject_id, session_dict, block_num, task_setting_id, feedback_type, first_trial_idx):
    if len(sessiontrial_dict_list) > first_trial_idx:
        block_dict_list.append({
            'subject_id': subject_id,
            'session': session_dict['session'],
            'block': block_num,
            'task_setting_id': task_setting_id,
            'feedback_type': feedback_type,
            'block_start_time': sessiontrial_dict_list[first_trial_idx]['trial_start_time'],
            'block_end_time': sessiontrial_dict_list[-1]['trial_end_time'],
        })

def ingest_behavior_sessions(dj, dry_run=False, only=None):
    # dry_run: write nothing; re-process sessions that already exist (even if their trials are
    # ingested) and return {(subject_id, session): {'task_settings', 'force_axes', 'blocks'}}.
    # only: optional set of (subject_id, session_date) to restrict to.
    #%%
    df_surgery = pd.read_csv(dj.config['path.metadata']+'NDNF procedures_Surgeries.csv')
    dry_run_results = {}

    # Capture execution context
    execution_log_id = None if dry_run else log_execution(__file__)
    
    df_surgery = df_surgery[1:] # skip explanation row
    subject_ids = df_surgery['Mouse ID'].tolist()
    metadata_files = os.listdir(dj.config['path.metadata'])

    # sessions with a training type are also logged in the Water Restriction sheet;
    # for subjects whose old-style behavior notes file is no longer maintained, this
    # is the only place recent sessions show up
    df_wr_all = pd.read_csv(dj.config['path.metadata']+'NDNF procedures_Water Restriction.csv')
    df_wr_all = df_wr_all[df_wr_all['Training type'].apply(_is_valid_training_type)]

    for subject_id in subject_ids:
        if only is not None and subject_id not in {s for s, _ in only}:
            continue
        session_rows = []
        if 'NDNF behavior notes_{}.csv'.format(subject_id) in metadata_files:
            df_subject = pd.read_csv(dj.config['path.metadata']+'NDNF behavior notes_{}.csv'.format(subject_id))
            for _, row in df_subject.iterrows():
                session_rows.append({
                    'rig': row['Rig'],
                    'experimenter': row['Experimenter'],
                    'session_date': datetime.strptime(row['Date'], '%Y/%m/%d').date(),
                    'weight': _to_float_or_none(row['Weight']),
                    'water_earned': _to_float_or_none(row['Water during experiment']),
                    'water_extra': _to_float_or_none(row['Extra water']),
                    'comment': row['Comment'],
                    'training_type': row['Training type'],
                })

        known_dates = {sr['session_date'] for sr in session_rows}

        df_wr_subject = df_wr_all[df_wr_all['Mouse ID'] == subject_id]
        for _, row in df_wr_subject.iterrows():
            try:
                session_date = datetime.strptime(str(row['Timestamp']).strip(), '%m/%d/%Y %H:%M:%S').date()
            except ValueError:
                print('Skipping invalid Water Restriction timestamp for subject {}: {}'.format(subject_id, row['Timestamp']))
                continue
            if session_date in known_dates:
                # already represented in the behavior notes file, don't double-upload
                continue
            known_dates.add(session_date)
            rig = row['Rig'] if not pd.isna(row['Rig']) else _resolve_rig_for_subject(dj, subject_id)
            if pd.isna(rig):
                print('could not determine rig for subject {} on {}, skipping session'.format(subject_id, session_date))
                continue
            session_rows.append({
                'rig': rig,
                'experimenter': row['Experimenter'],
                'session_date': session_date,
                'weight': _to_float_or_none(row['Weight (g)']),
                'water_earned': _to_float_or_none(row['Water earned during the task (ml)']),
                'water_extra': _to_float_or_none(row['Water given (ml)']),
                'comment': _first_non_empty(row.get('Behavior notes'), row.get('Notes')),
                'training_type': row['Training type'],
            })

        if not session_rows:
            print('no behavior sessions for subject {}'.format(subject_id))
            continue

        for session_row in session_rows:
            rig = session_row['rig']
            experimenter = session_row['experimenter']
            behavior_folder = os.path.join(dj.config['path.raw_data'],'behavior', rig,subject_id)
            session_date = session_row['session_date']
            if only is not None and (subject_id, session_date) not in only:
                continue
            if not os.path.exists(behavior_folder):
                print('no behavior folder found for subject {}, skipping'.format(subject_id))
                continue
            session_folders_ = np.sort(os.listdir(behavior_folder))
            session_folder_dates = []
            session_folder_times = []
            session_folder_datetimes = []
            session_folders = []
            session_data_versions = []
            for session_folder in session_folders_:
                if session_folder.startswith(subject_id+'_'):
                    session_datetime, data_version = _session_folder_datetime(subject_id, rig, session_folder)
                    session_folder_date = session_datetime.date()
                    session_folder_time = session_datetime.time()
                    session_folder_dates.append(session_folder_date)
                    session_folder_times.append(session_folder_time)
                    session_folder_datetimes.append(session_datetime)
                    session_folders.append(session_folder)
                    session_data_versions.append(data_version)
            session_folder_dates = np.array(session_folder_dates)
            session_folder_times = np.array(session_folder_times)
            session_folders = np.array(session_folders)
            session_data_versions = np.array(session_data_versions) 
            matching_indices = np.where(session_folder_dates == session_date)[0]
            try:
                 session_time = np.min(session_folder_times[matching_indices])
            except:
                print('no session found for subject {}'.format(subject_id))
                continue
            matching_sessions = experiment.Session()&{'subject_id':subject_id,'session_date':session_date,'session_time':session_time}
            if len(matching_sessions)==0 and dry_run:
                continue
            if len(matching_sessions)==0:
                session_id = len(experiment.Session()&{'subject_id':subject_id})
                session_dict = {'subject_id': subject_id,
                                'session': session_id,
                                'session_date': session_date,
                                'session_time': session_time,
                                'rig': rig,
                                'rig': rig,
                                'user_name': experimenter}
                session_provenance_dict = {'subject_id':subject_id,
                                'session':session_dict['session'],
                                'execution_log_id': execution_log_id}
                session_details_dict = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'session_weight': session_row['weight'],
                                        'session_water_earned': session_row['water_earned'],
                                        'session_water_extra': session_row['water_extra']}
                session_comment_dict = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'session_comment': session_row['comment']}
                if type(session_comment_dict['session_comment']) is not str:
                    session_comment_dict['session_comment'] = ''
                
                with dj.conn().transaction: #inserting the session
                    print('uploading session {}'.format(session_dict))            
                    experiment.Session().insert1(session_dict)
                    experiment.SessionProvenance().insert1(session_provenance_dict)
                    experiment.SessionDetails().insert1(session_details_dict)
                    experiment.SessionComment().insert1(session_comment_dict)
                    dj.conn().ping()
            else:
                session_dict = (experiment.Session()&{'subject_id':subject_id,'session_date':session_date,'session_time':session_time}  ).fetch1()
            matching_trials = experiment.SessionTrial()&session_dict
            if len(matching_trials)>0 and not dry_run:
                continue
            #if _is_habituation_training_type(session_row.get('training_type')):
                #print('session {} is a habituation session, skipping trial ingestion'.format(session_dict))
                #continue
            # get load cell calibration
            calibration_dates_all = (lab.Device.DeviceCalibration() &{'rig':rig,'device':'LoadCell'}).fetch('calibration_date')
            calibration_dates = calibration_dates_all[(calibration_dates_all-session_date)<timedelta(0)]
            calibration_date_needed = np.max(calibration_dates)
            calibration_dict = (lab.Device.DeviceCalibration() &{'rig':rig,'device':'LoadCell','calibration_date':calibration_date_needed}).fetch1('calibration_dict')
            p_to_g = []
            for loadcell_i in [0,1,2]:
                if loadcell_i not in calibration_dict.keys():
                    print('no calibration found for loadcell {} in session {}'.format(loadcell_i,session_dict))
                    continue
                x = calibration_dict[loadcell_i]['g']
                y= calibration_dict[loadcell_i]['vals']
                p = np.polyfit(x,y,1)
                xx = [0,35]
                yy = np.polyval(p,xx)
                p_to_g.append(np.polyfit(y,x,1))

            task_settings_dict_list = []
            task_settings_axis_limits_list = []  # parallel to task_settings_dict_list; not inserted into the DB
            task_setting_dict_part_list = []
            block_dict_list = []
            sessiontrial_dict_list = []
            behaviortrial_dict_list = []
            forcetracedict_list = []
            forceaxis_dict_list = []
            trial_event_list = []
            reward_command_dict_list = []
            reward_position_dict_list = []

            session_zero_time = None
            first_file_wall_datetime = None
            previous_file_last_end_time = None
            video_recording_cameras = set()   # (rig, device) pairs seen this session
            video_file_dicts = []
            video_frametimes_raw = []         # list of (vf_dict, raw_frametimes)

            trials_so_far = 0
            for mi in matching_indices:
                session_folder = session_folders[mi]
                data_version = session_data_versions[mi]
                session_dir = os.path.join(behavior_folder,session_folder)
                if 'behavior' not in os.listdir(session_dir):
                    print('no behavior folder found for session {}, skipping'.format(session_dict))
                    continue
                if not os.path.isdir(os.path.join(session_dir,'behavior/SoftwareEvents/')):
                    print('no SoftwareEvents folder found in {}, skipping'.format(session_dir))
                    continue
                try:
                    with open(os.path.join(session_dir,'other/Config/tasklogic_output.json'),'r') as f:
                        tasklogic_dict = json.load(f)
                    with open(os.path.join(session_dir,'other/Config/session_input.json'),'r') as f:
                        session_info_dict = json.load(f)
                    with open(os.path.join(session_dir,'other/Config/rig_input.json'),'r') as f:
                        rig_output_dict = json.load(f)
                except:
                    with open(os.path.join(session_dir,'behavior/Logs/tasklogic_output.json'),'r') as f:
                        tasklogic_dict = json.load(f)
                    with open(os.path.join(session_dir,'behavior/Logs/session_output.json'),'r') as f:
                        session_info_dict = json.load(f)
                    with open(os.path.join(session_dir,'behavior/Logs/rig_input.json'),'r') as f:
                        rig_output_dict = json.load(f)

                # events rebuilt by recover_software_events for logs that were not flushed to disk
                softwareevents_dir = os.path.join(session_dir, 'behavior', RECOVERED_SOFTWARE_EVENTS)
                if os.path.isdir(softwareevents_dir):
                    print('using recovered software events for {}'.format(session_dir))
                else:
                    softwareevents_dir = os.path.join(session_dir,'behavior/SoftwareEvents/')
                data_dict = {}
                for file in os.listdir(softwareevents_dir):
                    softwareevents_path = os.path.join(softwareevents_dir,file)
                    with open(softwareevents_path) as f:
                        list_now = []
                        for line_number, line in enumerate(f, start=1):
                            line = line.replace('null','None')
                            line = line.replace('false','False')
                            line = line.replace('true','True')
                            try:
                                list_now.append(eval(line))
                            except SyntaxError:
                                print('Could not parse line {} of {}, skipping line. Content: {!r}'.format(
                                    line_number, softwareevents_path, line))
                                continue
                        data_dict[file[:-5]] = list_now

                # A later SoftwareEvents file's raw timestamps are either (a) continuous with
                # the first file's - same clock never stopped, e.g. the log just rolled over
                # to a new file - and so already directly comparable, or (b) reset to ~0
                # because the underlying clock (e.g. the Harp device) was restarted between
                # recordings. Detect which case we're in: taken at face value (offset 0),
                # this file's first trial can only land before the previous file's last trial
                # ended if the clock reset - a continuous clock is monotonic by construction.
                # Only in the reset case do we correct it, by anchoring this file's zero to
                # the real wall-clock gap between when each file's recording started (parsed
                # from the session folder name).
                file_wall_datetime = datetime.combine(session_folder_dates[mi], session_folder_times[mi])
                first_trial_raw = data_dict['Trial'][0]['timestamp'] if data_dict.get('Trial') else None

                if session_zero_time is None:
                    # tentative anchor: this file may still get skipped below (missing keys,
                    # no behavior folder), in which case the next candidate file overwrites it
                    first_file_wall_datetime = file_wall_datetime
                    block_time_offset = 0.0
                elif first_trial_raw is None or (first_trial_raw - session_zero_time) >= previous_file_last_end_time:
                    # clock is continuous with the first file - raw timestamps are already
                    # directly comparable, no correction needed
                    block_time_offset = 0.0
                else:
                    # clock reset for this file: raw timestamps restart near 0
                    wall_gap = (file_wall_datetime - first_file_wall_datetime).total_seconds()
                    block_time_offset = wall_gap + session_zero_time

                if data_version == 'v1':
                    if 'TrialOutcome' not in data_dict.keys():
                        print('No TrialOutcome found in data_dict keys for session {},skipping'.format(session_dict))
                        print(data_dict.keys())
                        continue
                elif data_version == 'v2':
                    if 'RewardOutcome' not in data_dict.keys():
                        print('No RewardOutcome found in data_dict keys for session {},skipping'.format(session_dict))
                        print(data_dict.keys())
                        continue    
                    reward_string = 'RewardOutcome'
                elif data_version == 'v3':
                    if 'IsValidRewardOutcome' not in data_dict.keys():
                        print('No IsValidRewardOutcome found in data_dict keys for session {},skipping'.format(session_dict))
                        print(data_dict.keys())
                        continue    
                    reward_string = 'IsValidRewardOutcome'
                if data_version in ('v2', 'v3') and data_dict.get('Trial') and not data_dict[reward_string]:
                    # the rig software did not shut down cleanly, so only full 4 KB blocks of the event
                    # logs reached the disk: rewards, threshold crossings, blocks and load cell baselines
                    # are all missing, and every trial would be ingested as a miss
                    print('{} trials but no {} events in {} (event logs were probably not flushed to disk; '
                          'see recover_software_events.write_recovered_software_events), skipping'.format(
                        len(data_dict['Trial']), reward_string, session_dir))
                    continue
                if data_version == 'v1':
                    hit =np.asarray([a['data']['HarvestAction']['action'] for a in data_dict['TrialOutcome']])=='Left'
                elif data_version == 'v2':
                    hit =np.asarray([a['data'] for a in data_dict[reward_string]])==True

                lickometer_data = harp.read(os.path.join(session_dir,'behavior/Lickometer.harp/LicketySplit_32.bin'), columns=[0])
                valve_openings = _read_valve_openings(session_dir)
                if valve_openings is None:
                    print('no valve registers in {}, reward durations come from the rig calibration'.format(session_dir))
                loadcell_data = harp.read(os.path.join(session_dir,"behavior/LoadCells.harp/LoadCells_33.bin"))
                motor_position = _read_motor_position(session_dir, rig_output_dict)
                if motor_position is None:
                    print('no motor step counter in {}, no TrialRewardPortPosition for its trials'.format(session_dir))
                spout_csv = os.path.join(session_dir,'behavior/OperationControl/SpoutPosition.csv')
                lickport_df = pd.read_csv(spout_csv).dropna()   # the last row can be cut in half
                if len(lickport_df) > 0:
                    # motor active — commanded lickport position
                    lickport_time     = _spout_csv_times(lickport_df['Seconds'].values)
                    lickport_position = lickport_df['Value'].values
                else:
                    # motor off (human sessions) — the feedback on the monitor is the command
                    motor_position = None
                    action_df = pd.read_csv(os.path.join(session_dir,'behavior/OperationControl/CurrentActionVector.csv'))
                    # the 4th column is the projected action; its header is wrong in most files
                    action_df = action_df.iloc[:, [0, 3]].dropna()
                    lickport_time     = action_df.iloc[:, 0].values
                    lickport_position = _feedback_from_action(lickport_time, action_df.iloc[:, 1].values, data_dict)

                # --- video frame times ---
                cameras = rig_output_dict.get('triggered_camera_controller', {}).get('cameras', {})

                frame_bin = os.path.join(session_dir, 'behavior', 'Behavior.harp', 'Behavior_92.bin')
                if os.path.exists(frame_bin) and cameras:
                    raw_frametimes = harp.read(frame_bin).index.values
                    for camera_folder in cameras:
                        # some rig configs used a different name for the same physical camera
                        camera_name = _CAMERA_ALIASES.get(rig, {}).get(camera_folder, camera_folder)
                        video_recording_cameras.add((rig, camera_name))
                        video_dir = os.path.join(session_dir, 'behavior-videos', camera_folder)
                        video_path = None
                        for fname in ['video.mkv', 'video.avi']:
                            cand = os.path.join(video_dir, fname)
                            if os.path.exists(cand):
                                video_path = cand
                                break
                        if video_path is None:
                            print(f'No video file found for {camera_name} in {session_folder}')
                            continue
                        rel_path = os.path.relpath(video_path, dj.config['path.raw_data'])
                        vf_idx = sum(1 for v in video_file_dicts if v['device'] == camera_name)
                        vf_dict = {
                            'subject_id':    subject_id,
                            'session':       session_dict['session'],
                            'rig':           rig,
                            'device':        camera_name,
                            'video_file_idx': vf_idx,
                            'file_path':     rel_path,
                            'n_frames':      len(raw_frametimes),
                        }
                        video_file_dicts.append(vf_dict)
                        video_frametimes_raw.append((vf_dict, raw_frametimes, block_time_offset))

                # per-session baseline: raw ADC value logged by the rig at zero force
                lc_baseline_per_axis = {}
                for entry in data_dict.get('LoadCellCalibration', []):
                    idx = entry['data']['LoadCellIndex']
                    if idx < len(p_to_g):
                        lc_baseline_per_axis[idx] = entry['data']['Baseline']
                rig_slopes = _rig_slopes(data_dict, rig_output_dict)

                for pi,p in enumerate(p_to_g):
                    loadcell_data[pi] = np.polyval(p,loadcell_data[pi])
                    if pi in lc_baseline_per_axis:
                        loadcell_data[pi] = loadcell_data[pi] - np.polyval(p, lc_baseline_per_axis[pi])

                loadcell_t = loadcell_data.index.values
                if session_date == date(2026, 5, 15):
                    # This day probably the loadcell synch was not plugged in.. ?
                    if subject_id == 'mouse_bbenjamin' and session_folder == 'mouse_bbenjamin_2026-05-15T104437.187042Z': # and rig == 'AIND-Rig1': # only apply this shift to the session that is clearly misaligned, not to all sessions of this day, because the other session of this day looks fine
                        loadcell_t = loadcell_t + 243065.47
                    else:
                        loadcell_t = loadcell_t + 244293.20
                elif session_date == date(2026, 5, 20):
                    loadcell_t = loadcell_t + 584628.84
                loadcell_0 = loadcell_data[0].values# - offset_0
                loadcell_1 = loadcell_data[1].values#  - offset_1
                loadcell_2 = loadcell_data[2].values#  - offset_1
                
                loadcell_si = np.median(np.diff(loadcell_t))

                if data_version == 'v1':
#                    threshold_crossing_timestamps = [t['timestamp'] for t in data_dict['TrialOutcome']]# TODO - not set for v1!!
                    threshold_crossing_timestamps = reward_timestamps = [t['timestamp'] for t in data_dict['HarvestActionSelected']]

                elif data_version in ['v2','v3']:
                    threshold_crossing_timestamps = [t['timestamp'] for t in data_dict['IsValidTrial']]# TODO - not set for v1!!
                    reward_timestamps = [t['timestamp'] for t in data_dict['GiveReward']]
                reward_timestamps = np.array(reward_timestamps)
                threshold_crossing_timestamps = np.array(threshold_crossing_timestamps)


                # session-wide default; each block then takes speed vs. position from its own
                # recorded "Instantaneous" setting (see _block_feedback_type)
                feedback_type = _session_default_feedback_type(dj, subject_id, session_dict, session_info_dict, data_version)

                go_cue_timestamps = [t['timestamp'] for t in data_dict['ResponsePeriod']]
                go_cue_timestamps = np.array(go_cue_timestamps)

                # --- assign each trial to the block that was actually active when it started ---
                # (v1 sessions, and any session without an ActiveBlock event, are treated as one
                # single block using the declared block_statistics, exactly as before)
                if data_version in ('v2', 'v3') and data_dict.get('ActiveBlock'):
                    active_block_events = data_dict['ActiveBlock']
                else:
                    active_block_events = [{
                        'timestamp': -np.inf,
                        'data': {'trial_statistics': tasklogic_dict['task_parameters']['environment']['block_statistics'][0]['trial_statistics']},
                    }]
                block_start_times = np.array([be['timestamp'] for be in active_block_events])
                all_trial_times = np.array([t['timestamp'] for t in data_dict['Trial']])
                local_block_idx_per_trial = np.searchsorted(block_start_times, all_trial_times, side='right') - 1
                local_block_idx_per_trial = np.clip(local_block_idx_per_trial, 0, len(active_block_events)-1)

                block_first_trial_idx = len(sessiontrial_dict_list)
                current_block = len(block_dict_list)
                current_block_local_idx = None
                current_block_task_setting_id = None
                current_block_has_cue = None
                current_block_feedback_type = feedback_type

                trial_i = 0
                for trial_i, t_ in enumerate(data_dict['Trial']): # go through trials#hit

                    local_block_idx = local_block_idx_per_trial[trial_i]
                    if local_block_idx != current_block_local_idx:
                        # a new block started: close out the previous one (if any), then set this one up
                        if current_block_local_idx is not None:
                            _finalize_block(block_dict_list, sessiontrial_dict_list, subject_id, session_dict,
                                             current_block, current_block_task_setting_id, current_block_feedback_type, block_first_trial_idx)
                            current_block = len(block_dict_list)
                            block_first_trial_idx = len(sessiontrial_dict_list)
                        current_block_local_idx = local_block_idx

                        block_trial_statistics = active_block_events[local_block_idx]['data']['trial_statistics']
                        current_block_feedback_type = _block_feedback_type(feedback_type, block_trial_statistics)
                        block_params = _extract_block_trial_params(block_trial_statistics, data_version, tasklogic_dict, session_dict)
                        current_block_has_cue = block_params['has_cue']
                        valve_open_time = block_params['valve_open_time']
                        reward_valve_fallback = _valve_time_from_rig_calibration(rig_output_dict, block_params['reward_size'])
                        if reward_valve_fallback is None:
                            reward_valve_fallback = valve_open_time

                        distance = np.diff(block_params['start_end_mm'])[0]
                        forcemap_file = os.path.join(session_dir,"behavior/OperationControl/{}.tiff".format(block_params['lut_reference_name']))

                        forcemap_im = Image.open(forcemap_file)
                        forcemap_im = np.asarray(forcemap_im,float)+block_params['loadcell_offset']
                        forcemap_im = forcemap_im/block_params['cached_threshold']
                        forcemap_im = forcemap_im#*distance # TODO make sure this is in mm/s!!!

                        # action_min/max are baseline-relative raw units; use slope only
                        # (full polyval would add the intercept, shifting the axis extents)
                        if data_version == 'v1':
                            force_axes = {}
                            for pi,p in enumerate(p_to_g):
                                if pi not in block_params['loadcell_limits_dict_'].keys():
                                    print('no limits found for loadcell {} in session {}'.format(pi,session_dict))
                                    continue
                                limits = p[0] * np.array(block_params['loadcell_limits_dict_'][pi])
                                force_axes[pi] = np.linspace(limits[0], limits[1], forcemap_im.shape[pi])
                        else:
                            # stored so that LUT dim d is load-cell channel d, like the force traces
                            lut_row_action = _lut_row_action(session_folder, session_folder_datetimes[mi], forcemap_im)
                            forcemap_im, force_axes = _lut_in_channel_space(
                                forcemap_im, block_params['loadcell_limits_dict_'], block_params['action_channel'],
                                lut_row_action, p_to_g, rig_slopes)

                        # the same normalized LUT image can be reused across blocks with a different
                        # physical axis calibration (e.g. rescaled from +-3000 to +-6000), so the axis
                        # limits must be part of the dedup key too, not just the LUT pixels
                        axis_limits_key = {dim: (float(force_axes[dim][0]), float(force_axes[dim][-1])) for dim in force_axes}

                        task_settings_dict = None
                        add_task_parts = False
                        for tsd, tsd_axis_limits_key in zip(task_settings_dict_list, task_settings_axis_limits_list):
                            if (np.array_equal(tsd['target_force_lut'], forcemap_im) and
                                    tsd['reward_port_start_pos'] == block_params['start_end_mm'][0] and
                                    tsd['reward_port_end_pos'] == block_params['start_end_mm'][1] and
                                    tsd['reward_size'] == block_params['reward_size'] and
                                    tsd_axis_limits_key == axis_limits_key):
                                task_settings_dict = tsd
                                break
                        if task_settings_dict is None:
                            task_settings_dict = {'subject_id': subject_id,
                                                  'session': session_dict['session'],
                                                  'task_setting_id': len(task_settings_dict_list),
                                                  'target_force_lut': forcemap_im,
                                                  'reward_port_start_pos': block_params['start_end_mm'][0],
                                                  'reward_port_end_pos': block_params['start_end_mm'][1],
                                                  'reward_size': block_params['reward_size'],
                                                  }
                            task_settings_dict_list.append(task_settings_dict)
                            task_settings_axis_limits_list.append(axis_limits_key)
                            add_task_parts = True

                        if add_task_parts:
                            for dim in [0,1]:
                                task_setting_dict_part = {'subject_id':subject_id,
                                                        'session':session_dict['session'],
                                                        'task_setting_id':task_settings_dict['task_setting_id'],
                                                        'force_axis_idx': dim,
                                                        'target_force_axes': force_axes[dim],
                                                        'force_direction': calibration_dict[dim]['direction'],
                                                        }
                                task_setting_dict_part_list.append(task_setting_dict_part)
                        current_block_task_setting_id = task_settings_dict['task_setting_id']

                    if trial_i+trials_so_far==0:
                        session_zero_time = data_dict['Trial'][0]['timestamp']
                    trial_start_time = data_dict['Trial'][trial_i]['timestamp']

                    if trial_i == len(data_dict['Trial'])-1:
                        # the last trial of a recording lasts until the recording stops, so the
                        # trials tile the whole recording (e.g. all video frames get a trial)
                        trial_end_time = _recording_end_time(data_dict, loadcell_t, trial_start_time)
                    else:
                        trial_end_time = data_dict['Trial'][trial_i+1]['timestamp']
                    if current_block_has_cue:
                        #go_cue_time = data_dict['ResponsePeriod'][trial_i]['timestamp']
                        go_cue_timestamps_now = go_cue_timestamps[go_cue_timestamps>trial_start_time]
                        go_cue_timestamps_now = go_cue_timestamps_now[go_cue_timestamps_now<trial_end_time]
                    else:
                        go_cue_timestamps_now = []
                    # define if hit happened
                    reward_timestamps_now = reward_timestamps[reward_timestamps>trial_start_time]
                    reward_timestamps_now = reward_timestamps_now[reward_timestamps_now<trial_end_time]

                    threshold_crossing_timestamps_now = threshold_crossing_timestamps[threshold_crossing_timestamps>trial_start_time]
                    threshold_crossing_timestamps_now = threshold_crossing_timestamps_now[threshold_crossing_timestamps_now<trial_end_time]

                    if len(reward_timestamps_now)>0:
                        h = True
                    else:
                        h = False



                    if h:#
                        outcome = 'hit'
                    else:
                        outcome = 'miss'
                    sessiontrial_dict = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'trial_start_time':trial_start_time+block_time_offset-session_zero_time,
                                        'trial_end_time': trial_end_time+block_time_offset-session_zero_time }
                    sessiontrial_dict_list.append(sessiontrial_dict)
                    behaviortrial_dict = {'subject_id': sessiontrial_dict['subject_id'],
                                        'session':sessiontrial_dict['session'],
                                        'trial':sessiontrial_dict['trial'],
                                        'block': current_block,
                                        'outcome':outcome}
                    behaviortrial_dict_list.append(behaviortrial_dict)
                    #%
                    # calculate lick lengths
                    lick_length = np.zeros(len(lickometer_data))*np.nan
                    for i in range(len(lickometer_data)-1):
                        if lickometer_data[0].values[i]==1:
                            lick_length[i] = lickometer_data.index.values[i+1]-lickometer_data.index.values[i]
                    lickometer_data['lick_length'] = lick_length
                    # get the licks for the trial from  lickometer_data and feed it to TrialEvent
                    licks_needed = (lickometer_data.index.values>=trial_start_time)&(lickometer_data.index.values<trial_end_time)
                    licks_now = lickometer_data[licks_needed]
                    licks_now = licks_now[licks_now[0].values==1]  # only licks, not no-licks
                    #%
                    trial_event_id = 0
                    if len(go_cue_timestamps_now)>0:
                        for go_cue_time in go_cue_timestamps_now:
                            go_dict = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'trial_event_type':'go',
                                        'trial_event_id':trial_event_id,
                                        'trial_event_time': go_cue_time - trial_start_time,
                                        'trial_event_duration': .1,# TODO HARD CODED TIME FOR GO CUE
                                            }
                            trial_event_id+=1
                            trial_event_list.append(go_dict)
                        
                    if h:
                        for reward_timestamp in reward_timestamps_now:
                            reward_dict = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'trial_event_type':'reward',
                                        'trial_event_id':trial_event_id,
                                        'trial_event_time': reward_timestamp - trial_start_time,
                                        'trial_event_duration': _reward_valve_duration(valve_openings, reward_timestamp, reward_valve_fallback),  # (s) from the Harp valve log
                                            }
                            trial_event_id+=1
                            trial_event_list.append(reward_dict)
                        
                    for threshold_crossing_timestamp in threshold_crossing_timestamps_now:
                        threshold_crossing_dict = {'subject_id':subject_id,
                                    'session':session_dict['session'],
                                    'trial':trial_i+trials_so_far,
                                    'trial_event_type':'threshold crossing',
                                    'trial_event_id':trial_event_id,
                                    'trial_event_time': threshold_crossing_timestamp - trial_start_time,
                                    'trial_event_duration': valve_open_time,
                                        }
                        trial_event_id+=1
                        trial_event_list.append(threshold_crossing_dict)
                        

                    for lick_time, lick_row in licks_now.iterrows():
                        lick_length_now = lick_row['lick_length']
                        if np.isnan(lick_length_now):  # recording stopped during the lick: ends with the trial
                            lick_length_now = trial_end_time - lick_time
                        lick_dict = {'subject_id':subject_id,
                                    'session':session_dict['session'],
                                    'trial':trial_i+trials_so_far,
                                    'trial_event_type':'lick',
                                    'trial_event_id':trial_event_id,
                                    'trial_event_time': lick_time - trial_start_time,
                                    'trial_event_duration': lick_length_now,
                                    }
                        trial_event_id+=1
                        trial_event_list.append(lick_dict)

                    #%
                    # get the force traces and feed them to ForceTrace
                    force_needed = (loadcell_t>=trial_start_time)&(loadcell_t<trial_end_time)
                    force_now_t = loadcell_t[force_needed]-trial_start_time
                    force_now_0 = loadcell_0[force_needed]
                    force_now_1 = loadcell_1[force_needed]
                    force_now_2 = loadcell_2[force_needed]
                    forcetracedict = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'force_trace_time': force_now_t,
                                        }
                    forcetracedict_list.append(forcetracedict)
                    forceaxis_dict_0 = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'force_axis_idx': 0,
                                        'force_trace_value': force_now_0,
                                        }
                    forceaxis_dict_list.append(forceaxis_dict_0)
                    forceaxis_dict_1 = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'force_axis_idx': 1,
                                        'force_trace_value': force_now_1,
                                        }
                    forceaxis_dict_list.append(forceaxis_dict_1)
                    forceaxis_dict_2 = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'force_axis_idx': 2,
                                        'force_trace_value': force_now_2,
                                        }
                    forceaxis_dict_list.append(forceaxis_dict_2)
                    


                    #%
                    # get the commanded lickport position and feed it to TrialRewardPortCommand

                    lickport_indices_needed = (lickport_time>=trial_start_time)&(lickport_time<trial_end_time)
                    lickport_now_t = lickport_time[lickport_indices_needed]-trial_start_time
                    lickport_now_pos = lickport_position[lickport_indices_needed]
                    reward_command_dict = {'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'reward_port_command_time': lickport_now_t,
                                        'reward_port_command_values': lickport_now_pos,
                                        }
                    reward_command_dict_list.append(reward_command_dict)
                    # and where the motor actually was, for TrialRewardPortPosition
                    if motor_position is not None:
                        motor_t, motor_mm = motor_position
                        motor_needed = (motor_t>=trial_start_time)&(motor_t<trial_end_time)
                        reward_position_dict_list.append({'subject_id':subject_id,
                                        'session':session_dict['session'],
                                        'trial':trial_i+trials_so_far,
                                        'reward_port_position_time': motor_t[motor_needed]-trial_start_time,
                                        'reward_port_position_values': motor_mm[motor_needed],
                                        })
                    # and populate the schema


                    
                trials_so_far += len(data_dict['Trial']) # for multiple files in a given session (also correct for 0- or 1-trial files)
                _finalize_block(block_dict_list, sessiontrial_dict_list, subject_id, session_dict,
                                 current_block, current_block_task_setting_id, current_block_feedback_type, block_first_trial_idx)
                if sessiontrial_dict_list:
                    previous_file_last_end_time = sessiontrial_dict_list[-1]['trial_end_time']
            #% finally, do the insertion
            if dry_run:
                dry_run_results[(subject_id, session_dict['session'])] = {
                    'task_settings': task_settings_dict_list,
                    'force_axes': task_setting_dict_part_list,
                    'blocks': block_dict_list,
                    'reward_events': [e for e in trial_event_list if e['trial_event_type'] == 'reward'],
                }
                continue
            with dj.conn().transaction:
                print('uploading session {}'.format(session_dict))
                experiment.TaskSettings().insert(task_settings_dict_list)
                experiment.TaskSettings.ForceAxis().insert(task_setting_dict_part_list)
                experiment.Block().insert(block_dict_list)
                experiment.SessionTrial().insert(sessiontrial_dict_list)
                experiment.BehaviorTrial().insert(behaviortrial_dict_list)
                experiment.TrialForceTrace().insert(forcetracedict_list)
                experiment.TrialForceTrace.TrialForceAxis().insert(forceaxis_dict_list)
                experiment.TrialEvent().insert(trial_event_list)
                experiment.TrialRewardPortCommand().insert(reward_command_dict_list)
                experiment.TrialRewardPortPosition().insert(reward_position_dict_list)
                if video_recording_cameras and session_zero_time is not None:
                    vr_dicts = [{'subject_id': subject_id, 'session': session_dict['session'],
                                 'rig': r, 'device': cam}
                                for r, cam in video_recording_cameras]
                    videography.VideoRecording().insert(vr_dicts, skip_duplicates=True)
                    videography.VideoFile().insert(video_file_dicts, skip_duplicates=True)
                    for vf_dict, raw_ft, vf_block_time_offset in video_frametimes_raw:
                        vf_key = {k: vf_dict[k] for k in ['subject_id', 'session', 'rig', 'device', 'video_file_idx']}
                        videography.VideoFileFrameTimes().insert1(
                            {**vf_key, 'frame_times': raw_ft + vf_block_time_offset - session_zero_time},
                            skip_duplicates=True)
                dj.conn().ping()
    if dry_run:
        return dry_run_results
    ingest_session_reward_type(dj)


DEFAULT_REWARD_TYPE = 'Water'

def _wr_reward_types(dj):
    # {(subject_id, date): reward type} from the 'Reward Type' column of the Water Restriction sheet.
    # Rows of a training day (with a training type) take precedence over other rows of that day.
    df_wr = pd.read_csv(dj.config['path.metadata']+'NDNF procedures_Water Restriction.csv')
    if 'Reward Type' not in df_wr.columns:
        return {}
    df_wr = df_wr[df_wr['Reward Type'].notna() & (df_wr['Reward Type'].astype(str).str.strip() != '')].copy()
    df_wr['date'] = pd.to_datetime(df_wr['Timestamp'].astype(str).str.strip(), format='%m/%d/%Y %H:%M:%S', errors='coerce').dt.date
    df_wr['is_training'] = df_wr['Training type'].apply(_is_valid_training_type)
    reward_types = {}
    for (subject_id, day), rows in df_wr.dropna(subset=['date']).groupby(['Mouse ID', 'date']):
        types = rows.sort_values('is_training')['Reward Type'].astype(str).str.strip()
        if types.nunique() > 1:
            print('{} on {}: several reward types in the Water Restriction sheet {}, using {}'.format(
                subject_id, day, sorted(set(types)), types.iloc[-1]))
        reward_types[(subject_id, day)] = types.iloc[-1]
    return reward_types

def ingest_session_reward_type(dj, dry_run=False):
    # fills / updates experiment.SessionRewardType for every session: the Reward Type of the
    # Water Restriction sheet on the session's day, or Water if it is not filled out
    reward_types = _wr_reward_types(dj)
    stored = {(r['subject_id'], r['session']): r['reward_type']
              for r in experiment.SessionRewardType.fetch(as_dict=True)}
    known_types = set(experiment.RewardType.fetch('reward_type'))
    n_new = n_changed = 0
    for key in experiment.Session.proj('session_date').fetch(as_dict=True, order_by='subject_id, session'):
        reward_type = reward_types.get((key['subject_id'], key['session_date']), DEFAULT_REWARD_TYPE)
        session_key = {'subject_id': key['subject_id'], 'session': key['session']}
        previous = stored.get((key['subject_id'], key['session']))
        if previous == reward_type:
            continue
        if dry_run:
            print('{} session {} ({}): {} -> {}'.format(key['subject_id'], key['session'], key['session_date'], previous, reward_type))
        else:
            if reward_type not in known_types:
                print('new reward type: {}'.format(reward_type))
                experiment.RewardType.insert1({'reward_type': reward_type}, skip_duplicates=True)
                known_types.add(reward_type)
            if previous is None:
                experiment.SessionRewardType.insert1({**session_key, 'reward_type': reward_type})
            else:
                print('{} session {} ({}): reward type {} -> {}'.format(key['subject_id'], key['session'], key['session_date'], previous, reward_type))
                experiment.SessionRewardType.update1({**session_key, 'reward_type': reward_type})
        n_new += previous is None
        n_changed += previous is not None
    print('session reward type: {} new, {} changed{}'.format(n_new, n_changed, ' (dry run)' if dry_run else ''))


def update_reward_valve_durations(dj, only=None, dry_run=True):
    # re-derives the valve opening time of every ingested reward event from the Harp valve log
    # (same code path as the ingest, run as a dry run) and updates trial_event_duration where it
    # differs. Sessions whose recomputed reward events do not match the stored ones are skipped.
    # Works one subject at a time (a raw-data read error skips that subject; it is listed at the end).
    # only: optional set of (subject_id, session_date)
    sessions_with_rewards = (experiment.Session & (experiment.TrialEvent & {'trial_event_type': 'reward'})).fetch(
        'subject_id', 'session_date')
    by_subject = {}
    for subject_id, session_date in zip(*sessions_with_rewards):
        if only is None or (subject_id, session_date) in only:
            by_subject.setdefault(subject_id, set()).add((subject_id, session_date))
    n_updated = n_sessions = 0
    failed = []
    for subject_id in sorted(by_subject):
        try:
            results = ingest_behavior_sessions(dj, dry_run=True, only=by_subject[subject_id])
        except Exception as err:
            print('{}: could not re-read the raw data ({}: {}), skipping'.format(subject_id, type(err).__name__, err))
            failed.append(subject_id)
            continue
        n_up, n_ses = _apply_reward_duration_changes(dj, results, dry_run)
        n_updated += n_up
        n_sessions += n_ses
    print('{} reward events in {} sessions {}'.format(n_updated, n_sessions, 'to update (dry run)' if dry_run else 'updated'))
    if failed:
        print('failed subjects (run again with only=...): {}'.format(failed))
    return failed

def _apply_reward_duration_changes(dj, results, dry_run):
    n_updated = n_sessions = 0
    for (subject_id, session), result in results.items():
        stored = {(e['trial'], e['trial_event_id']): e for e in
                  (experiment.TrialEvent & {'subject_id': subject_id, 'session': session,
                                            'trial_event_type': 'reward'}).fetch(as_dict=True)}
        recomputed = {(e['trial'], e['trial_event_id']): e for e in result.get('reward_events', [])}
        if not stored:
            continue
        if set(stored) != set(recomputed):
            print('{} session {}: {} stored vs {} recomputed reward events, skipping'.format(
                subject_id, session, len(stored), len(recomputed)))
            continue
        changes = [(key, float(recomputed[key]['trial_event_duration'])) for key in stored
                   if round(float(stored[key]['trial_event_duration']), 5) != round(float(recomputed[key]['trial_event_duration']), 5)]
        if not changes:
            continue
        n_sessions += 1
        n_updated += len(changes)
        durations = sorted({round(d * 1000) for _, d in changes})
        print('{} session {}: {} reward durations -> {} ms{}'.format(subject_id, session, len(changes), durations,
                                                                    ' (dry run)' if dry_run else ''))
        if not dry_run:
            with dj.conn().transaction:
                for (trial, trial_event_id), duration in changes:
                    experiment.TrialEvent.update1({**{k: stored[(trial, trial_event_id)][k] for k in
                                                      ['subject_id', 'session', 'trial', 'trial_event_type', 'trial_event_id']},
                                                   'trial_event_duration': duration})
    return n_updated, n_sessions


def update_block_feedback_types(dj, only=None, dry_run=True):
    # re-derives each ingested block's feedback_type from the raw data (same code path as the
    # ingest, run as a dry run - so the per-block "Instantaneous" setting, see
    # _block_feedback_type) and updates Block.feedback_type in place where it differs. No
    # downstream table stores feedback_type; SessionStructure rows of changed sessions are
    # recomputed. Sessions whose recomputed blocks do not line up with the stored ones (block
    # numbers or start times) are skipped. Works one subject at a time (a raw-data read error
    # skips that subject; it is listed at the end).
    # only: optional set of (subject_id, session_date)
    sessions_with_blocks = (experiment.Session & experiment.Block).fetch('subject_id', 'session_date')
    by_subject = {}
    for subject_id, session_date in zip(*sessions_with_blocks):
        if only is None or (subject_id, session_date) in only:
            by_subject.setdefault(subject_id, set()).add((subject_id, session_date))
    n_updated = n_sessions = 0
    failed = []
    for subject_id in sorted(by_subject):
        try:
            results = ingest_behavior_sessions(dj, dry_run=True, only=by_subject[subject_id])
        except Exception as err:
            print('{}: could not re-read the raw data ({}: {}), skipping'.format(subject_id, type(err).__name__, err))
            failed.append(subject_id)
            continue
        n_up, n_ses = _apply_feedback_type_changes(dj, results, dry_run)
        n_updated += n_up
        n_sessions += n_ses
    print('{} blocks in {} sessions {}'.format(n_updated, n_sessions, 'to update (dry run)' if dry_run else 'updated'))
    if failed:
        print('failed subjects (run again with only=...): {}'.format(failed))
    return failed

def _apply_feedback_type_changes(dj, results, dry_run):
    n_updated = n_sessions = 0
    for (subject_id, session), result in results.items():
        session_key = {'subject_id': subject_id, 'session': session}
        stored = {b['block']: b for b in (experiment.Block & session_key).fetch(as_dict=True)}
        recomputed = {b['block']: b for b in result.get('blocks', [])}
        if not stored:
            continue
        if set(stored) != set(recomputed) or any(
                round(float(stored[b]['block_start_time']), 3) != round(float(recomputed[b]['block_start_time']), 3)
                for b in stored):
            print('{} session {}: stored and recomputed blocks do not match, skipping'.format(subject_id, session))
            continue
        changes = [(b, recomputed[b]['feedback_type']) for b in sorted(stored)
                   if stored[b]['feedback_type'] != recomputed[b]['feedback_type']]
        if not changes:
            continue
        n_sessions += 1
        n_updated += len(changes)
        print('{} session {}: {}{}'.format(
            subject_id, session,
            ', '.join('b{} {} -> {}'.format(b, stored[b]['feedback_type'], ft) for b, ft in changes),
            ' (dry run)' if dry_run else ''))
        if not dry_run:
            with dj.conn().transaction:
                for b, ft in changes:
                    experiment.Block.update1({**session_key, 'block': b, 'feedback_type': ft})
            if experiment.SessionStructure & session_key:
                (experiment.SessionStructure & session_key).delete_quick()
                experiment.SessionStructure.populate(session_key)
    return n_updated, n_sessions


def populate_behavior_analysis(tables=None, exclude=(), processes=None, reserve_jobs=False):
    """Populate every auto-populated table of behavior_analysis (dj.Computed and dj.Imported),
    upstream tables first, each with ndnf_pipeline.utils.parallel.populate: as many processes as
    "populate.processes" in the DataJoint config file (Linux only; one process elsewhere).

    tables: class names to populate (default: all of them); exclude: class names to skip.
    processes: overrides the machine setting. reserve_jobs: use the jobs table, so that several
    machines can populate at the same time.
    A table's errors do not stop the others; its failed keys stay unpopulated (and tables that
    depend on them have nothing to do for those keys). Returns {class name: populate result}.

        from ndnf_pipeline.ingest.ingest_behavior import populate_behavior_analysis
        populate_behavior_analysis()                                   # everything
        populate_behavior_analysis(tables=['BlockResponse', 'BlockEvents'])
    """
    import datajoint as dj
    from .. import behavior_analysis
    from ..utils.parallel import populate

    found = {name: cls for name, cls in vars(behavior_analysis).items()
             if isinstance(cls, type) and issubclass(cls, (dj.Computed, dj.Imported))
             and cls.__module__ == behavior_analysis.__name__}
    unknown = set(tables or ()) | set(exclude)
    unknown -= set(found)
    if unknown:
        raise ValueError('not auto-populated tables of behavior_analysis: {}'.format(sorted(unknown)))
    chosen = [name for name in found if (tables is None or name in tables) and name not in exclude]

    connection = behavior_analysis.schema.connection
    connection.dependencies.load()
    order = {t: i for i, t in enumerate(connection.dependencies.topo_sort())}
    chosen.sort(key=lambda name: order[found[name]().full_table_name])

    results = {}
    for name in chosen:
        results[name] = populate(found[name], processes=processes, reserve_jobs=reserve_jobs)
    return results
