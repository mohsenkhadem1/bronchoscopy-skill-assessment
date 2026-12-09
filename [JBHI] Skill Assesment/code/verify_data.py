"""Verify the archived JBHI study files without deserializing Python objects."""

import csv
from pathlib import Path
from zipfile import ZipFile


DATA = Path(__file__).resolve().parents[1] / "data"
MPPI_SUFFIXES = ("optimal_traj.npy", "optimal_input.npy", "traj_seg.npy", "turning_idx.npy")
RAW_COLUMNS = ("emt_csv", "left_glove_csv", "right_glove_csv")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    with (DATA / "phantom_trials.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    trial_ids = {row["trial_id"] for row in rows}
    require(len(trial_ids) == len(rows) == 95, "Expected 95 unique phantom trial IDs.")

    raw_entries = set()
    raw_trial_count = 0
    for row in rows:
        paths = [row[column] for column in RAW_COLUMNS if row[column]]
        require(len(paths) in (0, 3), f"Incomplete raw sensor paths for {row['trial_id']}.")
        raw_entries.update(paths)
        raw_trial_count += bool(paths)
    require(raw_trial_count == 52 and len(raw_entries) == 156, "Expected 52 raw sensor triplets.")

    with ZipFile(DATA / "phantom_raw_sensors.zip") as archive:
        require(archive.testzip() is None, "A raw sensor archive entry is corrupt.")
        require(set(archive.namelist()) == raw_entries, "Raw sensor file paths differ from the manifest.")

    with ZipFile(DATA / "data_st_gcn.zip") as archive:
        require(archive.testzip() is None, "A processed study archive entry is corrupt.")
        entries = set(archive.namelist())
    for suffix in MPPI_SUFFIXES:
        prefix = "data_st_gcn/mppi_results/"
        expected = {f"{prefix}{trial_id}_{suffix}" for trial_id in trial_ids}
        observed = {path for path in entries if path.startswith(prefix) and path.endswith(f"_{suffix}")}
        require(observed == expected, f"Archived {suffix} files differ from the phantom trial list.")

    clinical_ids = set()
    for folder, suffix in (
        ("annotations", "-annotations.csv"),
        ("annotations", "-segments.csv"),
        ("predictions", "-predictions.npy"),
    ):
        prefix = f"data_st_gcn/{folder}/"
        ids = {
            path.removeprefix(prefix).removesuffix(suffix)
            for path in entries
            if path.startswith(prefix) and path.endswith(suffix)
        }
        require(len(ids) == 6, f"Expected six clinical {suffix} entries.")
        require(not clinical_ids or ids == clinical_ids, f"Clinical case IDs differ for {suffix}.")
        clinical_ids = ids
    require(len({case.split("-")[0] for case in clinical_ids}) == 3, "Expected three clinician IDs.")
    require("data_st_gcn/model/model_v10.pth" in entries, "The trained checkpoint is missing.")

    print("Verified 95 phantom trials, 52 raw sensor triplets, six clinical cases, and the model checkpoint.")


if __name__ == "__main__":
    main()
