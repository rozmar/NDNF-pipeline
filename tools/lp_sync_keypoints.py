#!/usr/bin/env python
"""Sync Lightning Pose ground-truth CSVs with the keypoints listed in project.yaml.

When keypoints are added to a Lightning Pose project after frames have been labeled,
the existing CollectedData_<view>.csv files keep only the old keypoints. This script:

  1. reads `keypoint_names` and `view_names` from <project>/project.yaml
  2. for each CollectedData*.csv in the project root, compares the CSV's bodyparts
     with the project keypoints
  3. if they differ, adds the missing keypoints as empty (NaN) x/y columns and
     reorders the columns to follow the project's keypoint order

Existing label values are copied as text, so nothing is rounded or reformatted.
Keypoints that are in the CSV but not in project.yaml are kept at the end (with a
warning) unless --drop-extra is given. Before a CSV is overwritten, it is backed up
to <name>.csv.<timestamp>.bak.

Usage:
    python lp_sync_keypoints.py ~/LPProjects/test_marton            # check + fix
    python lp_sync_keypoints.py ~/LPProjects/test_marton --dry-run  # check only
"""

import argparse
import csv
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

HEADER_ROWS = 3  # scorer, bodyparts, coords


def read_project(project_dir: Path):
    with open(project_dir / "project.yaml") as f:
        cfg = yaml.safe_load(f)
    keypoints = list(cfg.get("keypoint_names") or [])
    views = list(cfg.get("view_names") or [])
    if not keypoints:
        sys.exit(f"No keypoint_names found in {project_dir / 'project.yaml'}")
    return keypoints, views


def find_label_csvs(project_dir: Path, views):
    if views:
        csvs = [project_dir / f"CollectedData_{v}.csv" for v in views]
        missing = [p for p in csvs if not p.exists()]
        for p in missing:
            print(f"WARNING: expected label file not found: {p.name}")
        return [p for p in csvs if p.exists()]
    return sorted(project_dir.glob("CollectedData*.csv"))


def parse_columns(header):
    """Return {bodypart: {coord: column_index}} and the ordered list of bodyparts."""
    scorer_row, bodypart_row, coord_row = header
    if scorer_row[0] != "scorer" or bodypart_row[0] != "bodyparts" or coord_row[0] != "coords":
        raise ValueError("Unexpected header; expected scorer/bodyparts/coords rows")
    columns, order = {}, []
    for i in range(1, len(bodypart_row)):
        bp, coord = bodypart_row[i], coord_row[i]
        if bp not in columns:
            columns[bp] = {}
            order.append(bp)
        columns[bp][coord] = i
    return columns, order


def sync_csv(path: Path, keypoints, drop_extra=False, dry_run=False, backup=True):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, data = rows[:HEADER_ROWS], rows[HEADER_ROWS:]
    columns, csv_order = parse_columns(header)

    missing = [k for k in keypoints if k not in columns]
    extra = [k for k in csv_order if k not in keypoints]
    shared_in_csv_order = [k for k in csv_order if k in keypoints]
    shared_in_project_order = [k for k in keypoints if k in columns]
    reordered = shared_in_csv_order != shared_in_project_order

    print(f"\n{path.name}: {len(data)} labeled frames, {len(csv_order)} keypoints in CSV")
    if not (missing or extra or reordered):
        print("  OK: keypoints match project.yaml")
        return False
    if missing:
        print(f"  missing (will be added as empty): {missing}")
    if extra:
        action = "will be DROPPED" if drop_extra else "kept at the end"
        print(f"  WARNING: not in project.yaml ({action}): {extra}")
    if reordered:
        print("  column order differs from project.yaml (will be reordered)")

    target = keypoints + ([] if drop_extra else extra)
    scorer = header[0][1] if len(header[0]) > 1 else "scorer"

    new_header = [["scorer"], ["bodyparts"], ["coords"]]
    sources = []  # column index in old CSV, or None for an empty cell
    for bp in target:
        coords = columns.get(bp, {"x": None, "y": None})
        for coord, idx in coords.items():
            new_header[0].append(scorer)
            new_header[1].append(bp)
            new_header[2].append(coord)
            sources.append(idx)

    new_data = []
    for row in data:
        new_row = [row[0]]
        for idx in sources:
            new_row.append(row[idx] if idx is not None and idx < len(row) else "")
        new_data.append(new_row)

    if dry_run:
        print("  dry run: file not changed")
        return True

    if backup:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        bak = path.with_name(f"{path.name}.{stamp}.bak")
        shutil.copy2(path, bak)
        print(f"  backup: {bak.name}")
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(new_header + new_data)
    print(f"  written: {len(target)} keypoints -> {path.name}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project_dir", type=Path, help="Lightning Pose project folder (contains project.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="only report differences, do not write")
    ap.add_argument("--drop-extra", action="store_true", help="remove CSV keypoints not in project.yaml")
    ap.add_argument("--no-backup", action="store_true", help="do not back up CSVs before overwriting")
    args = ap.parse_args()

    project_dir = args.project_dir.expanduser().resolve()
    keypoints, views = read_project(project_dir)
    print(f"Project: {project_dir}")
    print(f"Project keypoints ({len(keypoints)}): {keypoints}")

    csvs = find_label_csvs(project_dir, views)
    if not csvs:
        sys.exit("No CollectedData*.csv files found")
    changed = [
        p.name for p in csvs
        if sync_csv(p, keypoints, args.drop_extra, args.dry_run, not args.no_backup)
    ]
    print(f"\n{'Would change' if args.dry_run else 'Changed'}: {changed or 'nothing'}")


if __name__ == "__main__":
    main()
