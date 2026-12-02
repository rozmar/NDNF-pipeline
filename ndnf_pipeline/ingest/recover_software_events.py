#%
# Rebuilds the SoftwareEvents of a v3 (Telekinesis) session whose rig software did not shut down
# cleanly. Bonsai writes every event stream through a 4 KB buffer, so after a crash only the busy
# streams (Trial, ResponsePeriod, SpoutReferenceArrival) reach the disk, cut mid-line, while the small
# ones (GiveReward, IsValidTrial, IsValidRewardOutcome, ActiveBlock, LoadCellCalibration) stay empty.
# The harp files and the OperationControl csv files survive, and the missing events follow from them:
#   - every Trial event carries its block's trial_statistics, which gives the blocks (ActiveBlock)
#   - CurrentActionVector.csv logs Action = (raw - baseline) * slope, which gives the baseline of each
#     load cell that feeds an Action (LoadCellCalibration); the other channels need it from elsewhere
#   - the outcome of trial i is logged ITI + 15 ms before trial i+1 starts
#   - during the response period the spout motor gets a command every ~60 ms, and none after the
#     outcome. The reward is only given if the mouse licks within time_to_collect, so only rewarded
#     trials go silent for less than time_to_collect + ITI before the next trial
# The timing constants were measured on the Behavior_0 sessions of 2026-11 (~7600 logged outcomes).
# Rebuilt events go to behavior/SoftwareEvents_recovered/ with "recovered": true, next to the original
# folder, which is left as it is; ingest_behavior reads the recovered folder when it exists.
import os
import re
import json
import numpy as np
import pandas as pd
import harp

RECOVERED_SOFTWARE_EVENTS = 'SoftwareEvents_recovered'
_OUTCOME_TO_NEXT_TRIAL = 0.015              # s on top of the ITI (median 4.014-4.016 s with a 4 s ITI)
_RESPONSE_PERIOD_TO_FIRST_COMMAND = 0.007   # s, ResponsePeriod event -> first spout command of the trial
_ACTIVE_BLOCK_LEAD = (0.176, 0.008)         # s, ActiveBlock event -> first Trial of the block (session start, block switch)
_CALIBRATION_AFTER_RECORDING_START = 0.62   # s, LoadCellCalibration event after the first load cell sample
# s, cut between rewarded trials (silent for at most time_to_collect + ITI - 0.36 s, n=3047)
# and unrewarded ones (at least time_to_collect + ITI + 0.05 s, n=79)
_COLLECT_MARGIN = -0.2
_BASELINE_CHANNELS = (0, 1, 2)              # load cells ingest_behavior subtracts a baseline from


def _value(distribution):
    if distribution['family'] != 'Scalar':
        raise ValueError('only Scalar distributions can be rebuilt, got {!r}'.format(distribution['family']))
    return distribution['distribution_parameters']['value']


def _load_config(session_dir, name):
    for folder in ('other/Config', 'behavior/Logs'):
        path = os.path.join(session_dir, folder, name)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    raise FileNotFoundError('no {} in {}'.format(name, session_dir))


def _read_event_lines(path):
    # (line, event) for every complete line; the last line of a crashed log is usually cut mid-way
    lines = []
    with open(path) as f:
        for line in f:
            try:
                lines.append((line.rstrip('\n'), json.loads(line)))
            except ValueError:
                continue
    return lines


def _timestamps(path):
    # unlike _read_event_lines, also takes the timestamp of a cut last line when it is still whole
    with open(path) as f:
        return np.array([float(m.group(1)) for m in (re.search(r'"timestamp":([0-9.]+),', line) for line in f) if m])


def _event_line(name, timestamp, data, data_type):
    event = {'name': name, 'timestamp': float(timestamp), 'timestamp_source': 'harp', 'frame_index': None,
             'frame_timestamp': None, 'data': data, 'data_type': data_type, 'data_type_hint': None, 'recovered': True}
    return json.dumps(event, separators=(',', ':'))


def _baselines_from_action_vector(behavior_dir, action_channel, slopes):
    # the header of CurrentActionVector.csv names more columns than its rows have; the first three are
    # Seconds, Action0 and Action1, logged for every load cell sample
    actions = pd.read_csv(os.path.join(behavior_dir, 'OperationControl/CurrentActionVector.csv'),
                          header=None, skiprows=1, usecols=[0, 1, 2], names=['t', 0, 1], nrows=200000)
    raw = harp.read(os.path.join(behavior_dir, 'LoadCells.harp/LoadCells_33.bin'))
    matched = actions.merge(raw.rename(columns=lambda c: 'raw{}'.format(c)), left_on='t', right_index=True)
    if len(matched) == 0:
        raise ValueError('no CurrentActionVector rows match a load cell sample in {}'.format(behavior_dir))
    baselines = {}
    for action, channel in action_channel.items():
        baseline = matched['raw{}'.format(channel)] - matched[action] / slopes.get(channel, 1.0)
        if baseline.max() - baseline.min() > 1:
            raise ValueError('baseline of load cell {} is not constant ({} to {})'.format(channel, baseline.min(), baseline.max()))
        baselines[channel] = int(round(baseline.median()))
    return baselines, raw.index.values[0]


def rebuild_software_events(session_dir, fallback_baselines=None):
    # returns {stream name: [json lines]} for every stream ingest_behavior needs. Trials without an
    # outcome on disk (the one running when the rig stopped) are dropped. fallback_baselines gives the
    # baseline of load cells that feed no Action, e.g. from the previous session on the same rig.
    behavior_dir = os.path.join(session_dir, 'behavior')
    events_dir = os.path.join(behavior_dir, 'SoftwareEvents')
    tasklogic = _load_config(session_dir, 'tasklogic_output.json')
    rig = _load_config(session_dir, 'rig_input.json')
    block_statistics = tasklogic['task_parameters']['environment']['block_statistics']

    trial_lines = _read_event_lines(os.path.join(events_dir, 'Trial.json'))
    trial_times = _timestamps(os.path.join(events_dir, 'Trial.json'))
    if not np.array_equal(trial_times[:len(trial_lines)], [trial['timestamp'] for _, trial in trial_lines]):
        raise ValueError('Trial.json has unreadable lines before its last one in {}'.format(events_dir))
    response_lines = _read_event_lines(os.path.join(events_dir, 'ResponsePeriod.json'))
    response_times = _timestamps(os.path.join(events_dir, 'ResponsePeriod.json'))
    motor_t = harp.read(os.path.join(behavior_dir, 'StepperDriver.harp/StepperDriver_87.bin')).index.values

    events = {name: [] for name in ['Trial', 'ResponsePeriod', 'IsValidTrial', 'IsValidRewardOutcome', 'GiveReward', 'ActiveBlock']}
    previous_block = None
    for i, (line, trial) in enumerate(trial_lines):
        if i + 1 >= len(trial_times):
            print('trial {} (t={}) has no outcome on disk, the rig stopped during it; dropping it'.format(i, trial['timestamp']))
            break
        start, next_start = trial_times[i], trial_times[i + 1]
        stats = trial['data']
        response = stats['response_period']
        iti = _value(stats['inter_trial_interval'])
        if _value(response['action']['reward_probability']) != 1:
            raise ValueError('trial {}: with reward_probability < 1 a success can go unrewarded, which cannot be rebuilt'.format(i))
        if next_start - start > _value(response['duration']):
            raise ValueError('trial {} may have timed out, which the spout commands cannot tell apart from a success'.format(i))
        commands = motor_t[(motor_t > start) & (motor_t < next_start)]
        if len(commands) == 0:
            raise ValueError('no spout commands during trial {}'.format(i))

        blocks = [b for b, block in enumerate(block_statistics) if block['trial_statistics'] == stats]
        if len(blocks) != 1:
            raise ValueError('trial {} matches blocks {} of block_statistics'.format(i, blocks))
        if blocks[0] != previous_block:
            lead = _ACTIVE_BLOCK_LEAD[0] if previous_block is None else _ACTIVE_BLOCK_LEAD[1]
            events['ActiveBlock'].append(_event_line('ActiveBlock', start - lead, block_statistics[blocks[0]], 'array'))
            previous_block = blocks[0]

        events['Trial'].append(line)
        complete = [l for l, rp in response_lines if start < rp['timestamp'] < next_start]
        if complete:
            events['ResponsePeriod'].extend(complete)
        else:
            cut = response_times[(response_times > start) & (response_times < next_start)]
            response_start = cut[0] if len(cut) else commands[0] - _RESPONSE_PERIOD_TO_FIRST_COMMAND
            events['ResponsePeriod'].append(_event_line('ResponsePeriod', response_start, response, 'array'))

        outcome_time = next_start - iti - _OUTCOME_TO_NEXT_TRIAL
        rewarded = bool(next_start - commands[-1] < _value(response['action']['time_to_collect']) + iti + _COLLECT_MARGIN)
        events['IsValidTrial'].append(_event_line('IsValidTrial', outcome_time, True, 'object'))
        events['IsValidRewardOutcome'].append(_event_line('IsValidRewardOutcome', outcome_time, rewarded, 'object'))
        if rewarded:
            events['GiveReward'].append(_event_line('GiveReward', outcome_time, _value(response['action']['reward_amount']), 'number'))

    first_stats = trial_lines[0][1]['data']
    action_channel = {a: first_stats['action_source_{}'.format(a)]['channel'] for a in (0, 1)}
    # the slope LoadCellCalibration would have logged is the rig file's (see _rig_slopes in ingest_behavior)
    calibration = (rig.get('harp_load_cells') or {}).get('calibration') or {}
    slopes = {channel['channel']: float(channel.get('slope', 1.0)) for channel in calibration.get('channels') or []}
    baselines, recording_start = _baselines_from_action_vector(behavior_dir, action_channel, slopes)
    for channel in _BASELINE_CHANNELS:
        if channel not in baselines:
            if channel not in (fallback_baselines or {}):
                raise ValueError('load cell {} feeds no Action, pass its baseline in fallback_baselines'.format(channel))
            baselines[channel] = fallback_baselines[channel]
    events['LoadCellCalibration'] = [
        _event_line('LoadCellCalibration', recording_start + _CALIBRATION_AFTER_RECORDING_START,
                    {'Baseline': baselines[channel], 'LoadCellIndex': channel, 'Slope': slopes.get(channel, 1.0)}, 'array')
        for channel in _BASELINE_CHANNELS]
    return events


def write_recovered_software_events(session_dir, fallback_baselines=None):
    # streams that are not rebuilt (e.g. SpoutReferenceArrival) are copied over, complete lines only
    events = rebuild_software_events(session_dir, fallback_baselines)
    events_dir = os.path.join(session_dir, 'behavior', 'SoftwareEvents')
    for file in os.listdir(events_dir):
        if file[:-5] not in events:
            events[file[:-5]] = [line for line, _ in _read_event_lines(os.path.join(events_dir, file))]
    out_dir = os.path.join(session_dir, 'behavior', RECOVERED_SOFTWARE_EVENTS)
    os.makedirs(out_dir)  # fails if it exists: never overwrite an earlier recovery silently
    for name, lines in events.items():
        if lines:
            with open(os.path.join(out_dir, name + '.json'), 'w', newline='\n') as f:
                f.write(''.join(line + '\n' for line in lines))
    print('wrote {} trials ({} rewarded) to {}'.format(len(events['Trial']), len(events['GiveReward']), out_dir))
    return events
