#!/usr/bin/env python
"""Set up Mighty Mouse fine-tuning on the labels of a Lightning Pose project.

Mighty Mouse (lightning-pose >= 2.5.0) is a pre-trained single-view model with 42 mouse
keypoints. LP can fine-tune it only when the keypoint list matches the model's head, so this
script builds everything needed to fine-tune one model per camera view on a project such as
~/LPProjects/test_marton, without changing that project:

  1. starting weights: the Mighty Mouse weights with EXTRA output channels appended to the
     heatmap readout layer, one for every project keypoint that has no Mighty Mouse
     equivalent (lickport, lever, ...). The 42 pretrained channels are kept as they are, the
     new ones start untrained (same init as LP's own head).
  2. labels: CollectedData_<view>.csv rewritten in the 42 + extra keypoint layout. Project
     keypoints listed in KEYPOINT_MAP are written into their Mighty Mouse column; all other
     Mighty Mouse columns are left empty. Image paths are unchanged, so data_dir stays the
     project directory.
  3. config_<view>.yaml: the Mighty Mouse training config, adapted for fine-tuning with
     model.checkpoint (the weights of step 1) and model.anchor, which keeps the Mighty Mouse
     keypoints the project does not label (eyes, ears, whisker pad, digits) close to the
     original model.

Usage:
    python lp_mightymouse.py ~/LPProjects/test_marton ~/LPProjects/mightymouse_ft --app-project test_marton_mm
    # retrain after labeling more frames in the app project:
    python lp_mightymouse.py ~/LPProjects/test_marton_mm ~/LPProjects/mightymouse_ft --pooled-model NAME
    python lp_mightymouse.py ~/LPProjects/test_marton ~/LPProjects/mightymouse_ft
    litpose train ~/LPProjects/mightymouse_ft/config_FrontCamera.yaml \
        --output_dir ~/LPProjects/mightymouse_ft/models/FrontCamera

KEYPOINT_MAP was chosen from zero-shot predictions on the test_marton labeled frames (median
distance between each label and the nearest Mighty Mouse keypoint, 6-13 px). Use --map to
change it, e.g. --map jaw=mouth.
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import yaml

# project keypoint -> Mighty Mouse keypoint
KEYPOINT_MAP = {
    'nose': 'nose_tip',
    'left-paw': 'wrist_left',
    'right-paw': 'wrist_right',
    'jaw': 'lowerlip',
    'tongue': 'tongue_tip',
}

HEADER_ROWS = 3  # scorer, bodyparts, coords
READOUT = 'head.upsampling_layers.4'  # final 1x1 conv of the heatmap_cnn_nonlinear head

# fine-tuning schedule; the labeled sets are small (tens of frames per view)
TRAINING = {
    'train_batch_size': 16,
    'val_batch_size': 32,
    'test_batch_size': 32,
    'train_prob': 0.9,
    'val_prob': 0.1,
    'train_frames': 1,
    'unfreezing_step': 300,  # train the head (and the new channels) first
    'unfreezing_ramp': 'linear',
    'unfreezing_ramp_steps': 300,
    'min_steps': 3000,
    'max_steps': 3000,
    'val_check_interval': 100,
    'check_val_every_n_epoch': None,
    'log_every_n_steps': 10,
    'optimizer': 'Adam',
    'optimizer_params': {'learning_rate': 5.0e-05},
    'lr_scheduler': 'multisteplr',
    'lr_scheduler_params': {'multisteplr': {'milestone_steps': [1500, 2250], 'gamma': 0.5}},
}


def read_project(project_dir: Path):
    with open(project_dir / 'project.yaml') as f:
        cfg = yaml.safe_load(f)
    return list(cfg['keypoint_names']), list(cfg.get('view_names') or [])


def build_weights(model_name: str, mm_keypoints: list, extra: list, out_dir: Path) -> Path:
    """Write Mighty Mouse weights with len(extra) channels appended to the readout layer."""
    import torch
    from safetensors.torch import load_file, save_file
    from lightning_pose.models import hub

    src = hub.download(model_name)
    state = load_file(src / 'model.safetensors')
    w, b = state[f'{READOUT}.weight'], state[f'{READOUT}.bias']
    if w.shape[0] != len(mm_keypoints):
        sys.exit(f'{READOUT} has {w.shape[0]} channels, config lists {len(mm_keypoints)} keypoints')
    if extra:
        new_w = torch.empty(len(extra), *w.shape[1:], dtype=w.dtype)
        torch.nn.init.xavier_uniform_(new_w, gain=0.01)  # as HeatmapNonlinearHead
        state[f'{READOUT}.weight'] = torch.cat([w, new_w]).contiguous()
        state[f'{READOUT}.bias'] = torch.cat([b, torch.zeros(len(extra), dtype=b.dtype)])

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state, out_dir / 'model.safetensors')
    shutil.copy(src / 'backbone_config.json', out_dir / 'backbone_config.json')
    shutil.copy(src / 'config.yaml', out_dir / 'config.yaml')
    (out_dir / 'README.txt').write_text(
        f'{model_name} weights with {len(extra)} untrained readout channels appended for: '
        f'{", ".join(extra)}\nKeypoint order: Mighty Mouse 42, then the extra ones.\n'
    )
    return out_dir


def convert_labels(src: Path, dst: Path, keypoints: list, kp_map: dict) -> int:
    """Rewrite a label CSV in the `keypoints` layout; values are copied as text."""
    with open(src, newline='') as f:
        rows = list(csv.reader(f))
    scorer_row, bodypart_row, coord_row = rows[:HEADER_ROWS]
    col = {(bp, c): i for i, (bp, c) in enumerate(zip(bodypart_row, coord_row)) if i > 0}
    inverse = {mm: proj for proj, mm in kp_map.items()}
    scorer = scorer_row[1] if len(scorer_row) > 1 else 'scorer'

    out = [['scorer'] + [scorer] * 2 * len(keypoints),
           ['bodyparts'] + [k for k in keypoints for _ in 'xy'],
           ['coords'] + ['x', 'y'] * len(keypoints)]
    for row in rows[HEADER_ROWS:]:
        new = [row[0]]
        for k in keypoints:
            proj = inverse.get(k, k)
            for c in 'xy':
                i = col.get((proj, c))
                new.append(row[i] if i is not None and i < len(row) else '')
        out.append(new)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows(out)
    return len(rows) - HEADER_ROWS


def write_config(mm_cfg: dict, project_dir: Path, csv_file: Path, keypoints: list,
                 mm_keypoints: list, weights_dir: Path, view: str, out: Path,
                 anchor_weight: float) -> None:
    cfg = json.loads(json.dumps(mm_cfg))  # deep copy
    data = cfg['data']
    data.pop('dataset_names', None)  # multi-dataset training only
    data.update({
        'data_dir': str(project_dir),
        'video_dir': str(project_dir / 'videos'),
        'csv_file': str(csv_file),
        'num_keypoints': len(keypoints),
        'keypoint_names': keypoints,
        'columns_for_singleview_pca': None,
    })
    tr = cfg['training']
    for k in ('imgaug_per_dataset_zoom', 'sampling_temperature'):
        tr.pop(k, None)
    tr.update(TRAINING)
    m = cfg['model']
    m.update({
        'model_name': f'mightymouse-ft-{view}',
        'checkpoint': str(weights_dir),
        'anchor': {'weight': anchor_weight, 'keypoints': mm_keypoints},
        'losses_to_use': [],
    })
    m.pop('lightning_pose_version', None)
    cfg.setdefault('eval', {}).update({
        'predict_vids_after_training': False,
        'save_vids_after_training': False,
        'test_videos_directory': str(project_dir / 'videos'),
    })
    cfg.pop('creation_datetime', None)
    with open(out, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def concat_labels(srcs: list, dst: Path) -> int:
    """Concatenate label CSVs that share the same header (e.g. the views of one project)."""
    rows, header = [], None
    for src in srcs:
        with open(src, newline='') as f:
            r = list(csv.reader(f))
        if header is None:
            header = r[:HEADER_ROWS]
        elif r[:HEADER_ROWS] != header:
            sys.exit(f'{src} has a different header than {srcs[0]}')
        rows += r[HEADER_ROWS:]
    with open(dst, 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows(header + rows)
    return len(rows)


def register_project(key: str, data_dir: Path) -> None:
    """Add a project to the LP app registry (~/.lightning-pose/projects.toml)."""
    import tomli
    import tomli_w

    toml_path = Path.home() / '.lightning-pose' / 'projects.toml'
    data = tomli.loads(toml_path.read_text()) if toml_path.is_file() else {}
    if key in data:
        print(f'{key} already in {toml_path}')
        return
    if toml_path.is_file():
        shutil.copy(toml_path, toml_path.with_name(toml_path.name + '.bak'))
    data[key] = {'data_dir': str(data_dir)}
    toml_path.parent.mkdir(exist_ok=True)
    toml_path.write_text(tomli_w.dumps(data))
    print(f'registered {key} in {toml_path}')


def make_app_project(src: Path, dst: Path, views: list, keypoints: list, kp_map: dict,
                     mm_cfg: dict, mm_kps: list, weights_dir: Path, model_name: str,
                     anchor_weight: float) -> Path:
    """Create an LP app project with the Mighty Mouse keypoint list.

    Copies labeled-data, videos and configs of `src`, writes the converted labels, a
    `mightymouse_zeroshot` model (the published weights, ready for prediction) and the config
    of a `mightymouse_ft` model trained on the labels of all views pooled. Returns the config
    path of that model.
    """
    from lightning_pose.models import hub

    if dst.exists():
        sys.exit(f'{dst} exists; remove it or choose another --app-project name')
    dst.mkdir(parents=True)
    for d in ('labeled-data', 'videos', 'configs'):
        if (src / d).is_dir():
            shutil.copytree(src / d, dst / d)

    with open(src / 'project.yaml') as f:
        proj_cfg = yaml.safe_load(f)
    proj_cfg['keypoint_names'] = keypoints
    proj_cfg.pop('skeleton', None)  # refers to the old keypoint names
    with open(dst / 'project.yaml', 'w') as f:
        yaml.safe_dump(proj_cfg, f, sort_keys=False)

    label_csvs = []
    for view in views or ['']:
        suffix = f'_{view}' if view else ''
        out_csv = dst / f'CollectedData{suffix}.csv'
        convert_labels(src / f'CollectedData{suffix}.csv', out_csv, keypoints, kp_map)
        label_csvs.append(out_csv)
        # frames waiting to be labeled; their predictions use the old keypoint names
        queue = src / f'CollectedData{suffix}.unlabeled.jsonl'
        if queue.is_file():
            lines = [json.loads(ln) for ln in queue.read_text().splitlines() if ln.strip()]
            with open(dst / queue.name, 'w') as f:
                for entry in lines:
                    f.write(json.dumps({'frame_path': entry['frame_path'], 'predictions': None}) + '\n')

    # the published model, unchanged
    zs = dst / 'models' / 'mightymouse_zeroshot'
    zs.mkdir(parents=True)
    hub_dir = hub.download(model_name)
    for name in ('model.safetensors', 'backbone_config.json'):
        shutil.copy(hub_dir / name, zs / name)
    zs_cfg = json.loads(json.dumps(mm_cfg))
    zs_cfg['data'].update({'data_dir': str(dst), 'video_dir': str(dst / 'videos')})
    zs_cfg['model']['model_name'] = 'mightymouse_zeroshot'
    with open(zs / 'config.yaml', 'w') as f:
        yaml.safe_dump(zs_cfg, f, sort_keys=False)
    (zs / 'train_status.json').write_text(json.dumps({'status': 'COMPLETED'}))

    ft_cfg = make_pooled_model(dst, label_csvs, 'mightymouse_ft', keypoints, mm_cfg, mm_kps,
                               weights_dir, anchor_weight)
    print(f'app project {dst}')
    register_project(dst.name, dst)
    return ft_cfg


def make_pooled_model(project: Path, label_csvs: list, name: str, keypoints: list, mm_cfg: dict,
                      mm_kps: list, weights_dir: Path, anchor_weight: float) -> Path:
    """Write <project>/models/<name>/config.yaml for one model trained on all views pooled.

    The pooled labels go to <project>/labels_<name>.csv (not into the model dir: litpose train
    copies the label file there and fails if it already is that file). Returns the config path.
    """
    model_dir = project / 'models' / name
    if model_dir.exists():
        sys.exit(f'{model_dir} exists; choose another model name')
    model_dir.mkdir(parents=True)
    pooled = project / f'labels_{name}.csv'
    n = concat_labels(label_csvs, pooled)
    cfg_path = model_dir / 'config.yaml'
    write_config(mm_cfg, project, pooled, keypoints, mm_kps, weights_dir, name, cfg_path,
                 anchor_weight)
    with open(cfg_path) as f:
        c = yaml.safe_load(f)
    c['model']['model_name'] = name
    with open(cfg_path, 'w') as f:
        yaml.safe_dump(c, f, sort_keys=False)
    print(f'{name}: {n} labeled frames pooled over {len(label_csvs)} view(s) -> {pooled.name}')
    return cfg_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('project', type=Path, help='Lightning Pose project directory (has project.yaml)')
    ap.add_argument('out', type=Path, help='output directory for weights, labels and configs')
    ap.add_argument('--model', default='mightymouse-v14-base', help='published Mighty Mouse name')
    ap.add_argument('--map', nargs='*', default=[], metavar='PROJ=MM',
                    help='override KEYPOINT_MAP entries; PROJ= (empty) unmaps a keypoint')
    ap.add_argument('--anchor-weight', type=float, default=1.0)
    ap.add_argument('--app-project', metavar='NAME',
                    help='also create the LP app project NAME next to PROJECT (Mighty Mouse '
                         'keypoints, zero-shot model, pooled fine-tuning config) and register it')
    ap.add_argument('--pooled-model', metavar='NAME',
                    help='PROJECT already uses the Mighty Mouse keypoints (e.g. made with '
                         '--app-project): write the config of a new model NAME in its models/ '
                         'folder, trained on its current labels of all views pooled')
    ap.add_argument('--skip-views', action='store_true',
                    help='do not (re)write the per-view labels and configs in OUT')
    args = ap.parse_args()

    project, out = args.project.expanduser().resolve(), args.out.expanduser().resolve()
    proj_kps, views = read_project(project)
    kp_map = dict(KEYPOINT_MAP)
    for item in args.map:
        k, _, v = item.partition('=')
        if v:
            kp_map[k] = v
        else:
            kp_map.pop(k, None)

    from lightning_pose.models import hub
    mm_cfg = yaml.safe_load(open(hub.download(args.model) / 'config.yaml'))
    mm_kps = list(mm_cfg['data']['keypoint_names'])

    if args.pooled_model:
        if proj_kps[:len(mm_kps)] != mm_kps:
            sys.exit('--pooled-model needs a project whose keypoints start with the Mighty Mouse ones')
        extra = proj_kps[len(mm_kps):]
        weights_dir = out / 'weights' / f'{args.model}-ext{len(extra)}'
        if not (weights_dir / 'model.safetensors').is_file():
            build_weights(args.model, mm_kps, extra, weights_dir)
        csvs = [project / f'CollectedData_{v}.csv' for v in views] if views else [project / 'CollectedData.csv']
        cfg = make_pooled_model(project, csvs, args.pooled_model, proj_kps, mm_cfg, mm_kps,
                                weights_dir, args.anchor_weight)
        print(f'  litpose train {cfg} --output_dir {cfg.parent}')
        return

    bad = {k: v for k, v in kp_map.items() if k in proj_kps and v not in mm_kps}
    if bad:
        sys.exit(f'not Mighty Mouse keypoints: {bad}')
    kp_map = {k: v for k, v in kp_map.items() if k in proj_kps}
    if len(set(kp_map.values())) != len(kp_map):
        sys.exit(f'two project keypoints map to the same Mighty Mouse keypoint: {kp_map}')
    extra = [k for k in proj_kps if k not in kp_map]
    clash = [k for k in extra if k in mm_kps]
    if clash:
        sys.exit(f'unmapped project keypoints clash with Mighty Mouse names: {clash}')
    keypoints = mm_kps + extra

    print('mapped:', ', '.join(f'{k} -> {v}' for k, v in kp_map.items()))
    print('extra channels:', ', '.join(extra) or 'none')

    weights_dir = out / 'weights' / f'{args.model}-ext{len(extra)}'
    if not (weights_dir / 'model.safetensors').is_file():
        build_weights(args.model, mm_kps, extra, weights_dir)
    print(f'weights: {weights_dir}')

    if args.app_project:
        ft_cfg = make_app_project(project, project.parent / args.app_project, views, keypoints,
                                  kp_map, mm_cfg, mm_kps, weights_dir, args.model,
                                  args.anchor_weight)
        print(f'  litpose train {ft_cfg} --output_dir {ft_cfg.parent}')

    for view in ([] if args.skip_views else views or ['']):
        suffix = f'_{view}' if view else ''
        src = project / f'CollectedData{suffix}.csv'
        dst = out / f'CollectedData{suffix}.csv'
        n = convert_labels(src, dst, keypoints, kp_map)
        cfg_path = out / f'config{suffix or "_single"}.yaml'
        write_config(mm_cfg, project, dst, keypoints, mm_kps, weights_dir, view or 'single',
                     cfg_path, args.anchor_weight)
        print(f'{view or "single view"}: {n} labeled frames -> {dst.name}, {cfg_path.name}')
        print(f'  litpose train {cfg_path} --output_dir {out / "models" / (view or "single")}')


if __name__ == '__main__':
    main()
