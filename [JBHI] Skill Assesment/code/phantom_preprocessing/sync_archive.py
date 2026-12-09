"""Synchronize the archived phantom glove and tip tracking CSVs."""

import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from bronchoscopy_data.stage1 import Trial, prepare_trial


DATA = Path(__file__).resolve().parents[2] / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory for synchronized NPZ files")
    args = parser.parse_args()

    with (DATA / "phantom_trials.csv").open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["emt_csv"]]

    with ZipFile(DATA / "phantom_raw_sensors.zip") as archive, TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        emt, left, right = (tmp / name for name in ("emt.csv", "left.csv", "right.csv"))
        for row in rows:
            for file, key in zip((emt, left, right), ("emt_csv", "left_glove_csv", "right_glove_csv")):
                file.write_bytes(archive.read(row[key]))

            trial = Trial(
                trial_id=row["trial_id"],
                collection=row["emt_csv"].split("/")[0],
                operator_raw=row["operator"],
                operator=row["operator"],
                skill=row["expertise"].capitalize(),
                control_hand="unknown",
                task=row["task"],
                video=None,
                emt=emt,
                left=left,
                right=right,
                match_note="matched by operator and task",
            )
            prepare_trial(trial, args.output_dir / f"{trial.trial_id}.npz")
    print(f"Synchronized {len(rows)} phantom trials.")


if __name__ == "__main__":
    main()
