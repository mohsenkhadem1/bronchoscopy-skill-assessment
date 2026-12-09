from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src"))

from bronchoscopy_data.stage1 import discover_trials, prepare_trial, video_metadata


def relative(path: Path | None) -> str:
    return str(path.relative_to(WORKSPACE)) if path else ""


def make_loso_folds(records: list[dict[str, object]]) -> dict[str, object]:
    by_skill: dict[str, list[str]] = {}
    for record in records:
        by_skill.setdefault(str(record["skill"]), []).append(str(record["operator"]))
    by_skill = {key: sorted(set(value)) for key, value in by_skill.items()}
    all_operators = sorted({operator for values in by_skill.values() for operator in values})
    folds = []
    for test_operator in all_operators:
        skill = next(key for key, values in by_skill.items() if test_operator in values)
        peers = by_skill[skill]
        validation_operator = peers[(peers.index(test_operator) + 1) % len(peers)]
        train = [op for op in all_operators if op not in {test_operator, validation_operator}]
        folds.append({
            "name": f"test_{test_operator.lower()}",
            "train_operators": train,
            "validation_operators": [validation_operator],
            "test_operators": [test_operator],
        })
    return {"strategy": "leave-one-operator-out with same-skill validation operator", "folds": folds}


def main() -> None:
    metadata_dir = WORKSPACE / "metadata"
    processed_dir = WORKSPACE / "processed" / "stage1"
    metadata_dir.mkdir(exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Stage 1 files are reproducible derivatives. Remove stale outputs left by
    # earlier indexing rules before rebuilding the canonical set.
    for stale_output in processed_dir.glob("*.npz"):
        stale_output.unlink()

    trials = discover_trials(WORKSPACE)
    records: list[dict[str, object]] = []
    errors: list[str] = []
    for trial in trials:
        frames, fps, video_duration, width, height = video_metadata(trial.video)
        complete = all(path is not None for path in (trial.emt, trial.left, trial.right))
        record: dict[str, object] = {
            "trial_id": trial.trial_id,
            "collection": trial.collection,
            "operator_raw": trial.operator_raw,
            "operator": trial.operator,
            "skill": trial.skill,
            "control_hand": trial.control_hand,
            "task": trial.task,
            "video_path": relative(trial.video),
            "emt_path": relative(trial.emt),
            "left_glove_path": relative(trial.left),
            "right_glove_path": relative(trial.right),
            "stream_match": trial.match_note,
            "stage1_complete": complete,
            "video_frames": frames,
            "video_fps": fps,
            "video_duration_s": round(video_duration, 6),
            "video_width": width,
            "video_height": height,
            "processed_path": "",
            "emt_rows_raw": "",
            "emt_invalid_rows": "",
            "emt_dropout_fraction": "",
            "emt_longest_dropout_s": "",
            "samples_synced": "",
            "sensor_duration_s": "",
            "max_stream_start_skew_ms": "",
            "max_stream_end_skew_ms": "",
        }
        if complete:
            output = processed_dir / f"{trial.trial_id}.npz"
            try:
                stats = prepare_trial(trial, output)
                record.update(stats)
                record["processed_path"] = relative(output)
            except Exception as exc:
                record["stage1_complete"] = False
                errors.append(f"{trial.trial_id}: {exc}")
        records.append(record)

    manifest = metadata_dir / "dataset_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    usable = [record for record in records if record["stage1_complete"]]
    folds = make_loso_folds(usable)
    (metadata_dir / "loso_folds.json").write_text(json.dumps(folds, indent=2) + "\n")

    summary = {
        "trials_total": len(records),
        "trials_stage1_usable": len(usable),
        "trials_missing_stream": len(records) - len(usable),
        "operators": len({record["operator"] for record in records}),
        "experts": len({record["operator"] for record in records if record["skill"] == "Expert"}),
        "novices": len({record["operator"] for record in records if record["skill"] == "Novice"}),
        "video_duration_s": round(sum(float(record["video_duration_s"]) for record in records), 3),
        "video_frames": sum(int(record["video_frames"]) for record in records),
        "synchronized_samples": sum(int(record["samples_synced"]) for record in usable),
        "collection_counts": dict(Counter(str(record["collection"]) for record in records)),
        "errors": errors,
    }
    (metadata_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
