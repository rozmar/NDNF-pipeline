"""Report the logging errors in the metadata sheets, so they can be fixed in the google sheets.

Birth date, sex and mouse line of the KOKI mice are compared with OGR (needs "ogr.url" and
"ogr.token" in the DataJoint config file); the sheets are also checked against each other. Nothing is changed.
ndnf_pipeline_main.py runs the same check after updating the metadata. The errors are printed as
warnings and written to metadata_check/ in the repository: metadata_errors.html and metadata_errors.csv.
The checks themselves are in ndnf_pipeline/utils/metadata_check.py.

    python tools/check_animal_metadata.py                 # everything
    python tools/check_animal_metadata.py --download      # get the current google sheets first
    python tools/check_animal_metadata.py --offline       # without asking OGR
    python tools/check_animal_metadata.py --mouse M016    # print what OGR has on these mice
"""
import argparse
import json
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))
from ndnf_pipeline.utils import metadata_check, ogr  # noqa: E402
from ndnf_pipeline.utils.local_config import dj_config_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--download', action='store_true', help='update the csv files from the google sheets first')
    ap.add_argument('--offline', action='store_true', help='do not ask OGR')
    ap.add_argument('--mouse', nargs='+', metavar='ID', help='only print the OGR answer of these mice (Mouse ID)')
    ap.add_argument('--out', type=Path, default=metadata_check.REPORT_DIR, help='output folder')
    args = ap.parse_args()

    # read as plain json: paths and the token are enough, no database connection is needed
    config = json.loads(Path(dj_config_path()).read_text(encoding='utf-8'))
    metadata_dir = config['path.metadata']
    if args.download:
        from ndnf_pipeline.utils.google_notebook import update_metadata
        for spreadsheet in config['metadata.spreadsheet_names']:
            update_metadata(spreadsheet, metadata_dir, config['path.google_creds_json'])

    if args.mouse:
        animals = metadata_check.read_animals(metadata_dir)
        mice = animals[animals['Mouse ID'].isin(args.mouse) & animals.apply(metadata_check.is_koki_mouse, axis=1)]
        answers, failure = ogr.fetch_animals(config, mice['animal#'])
        if failure:
            print(f'OGR not used: {failure}')
        for _, row in mice.iterrows():
            answer = answers.get(row['animal#'], {})
            print(f'--- {row["Mouse ID"]} {row["animal#"]}\n{answer.get("raw") or answer.get("error", "")}')
        return
    metadata_check.run_check(config, args.out, args.offline)


if __name__ == '__main__':
    main()
