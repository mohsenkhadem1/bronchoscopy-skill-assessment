from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


VIDEO_RE = re.compile(
    r"^(?P<operator>(?:Expert|Novice)_\d+(?:_(?:left|right|\d+))?)-"
    r"(?P<task>(?:task|target|left|right)_\d+(?:_\d+)?)"
    r"(?:-(?P<stamp>\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}))?$"
    , re.IGNORECASE
)
OPERATOR_DIR_RE = re.compile(r"^(?:Expert|Novice)_\d+(?:_(?:left|right))?$", re.IGNORECASE)
SENSOR_SUFFIXES = {
    "emt": "-emt_6d.csv",
    "left": "-left.csv",
    "right": "-right.csv",
}


@dataclass(frozen=True)
class Trial:
    trial_id: str
    collection: str
    operator_raw: str
    operator: str
    skill: str
    control_hand: str
    task: str
    video: Path | None
    emt: Path | None
    left: Path | None
    right: Path | None
    match_note: str


def _parse_stem(stem: str) -> tuple[str, str, datetime | None] | None:
    match = VIDEO_RE.match(stem)
    if not match:
        return None
    stamp = match.group("stamp")
    parsed_stamp = datetime.strptime(stamp, "%Y-%m-%d-%H-%M-%S") if stamp else None
    return match.group("operator"), match.group("task").lower(), parsed_stamp


def _sensor_base(path: Path, suffix: str) -> str:
    return path.name[: -len(suffix)]


def _find_sensor(video: Path, modality: str) -> tuple[Path | None, str]:
    suffix = SENSOR_SUFFIXES[modality]
    exact = video.with_name(video.stem + suffix)
    if exact.exists():
        return exact, "exact"

    video_info = _parse_stem(video.stem)
    if video_info is None:
        return None, "unparsed_video_name"
    operator, task, video_stamp = video_info
    candidates: list[tuple[float, Path]] = []
    matching_identity: list[Path] = []
    for candidate in video.parent.glob(f"*{suffix}"):
        info = _parse_stem(_sensor_base(candidate, suffix))
        if info is None or info[:2] != (operator, task):
            continue
        matching_identity.append(candidate)
        sensor_stamp = info[2]
        if video_stamp is not None and sensor_stamp is not None:
            candidates.append((abs((video_stamp - sensor_stamp).total_seconds()), candidate))
    if candidates:
        delta, candidate = min(candidates, key=lambda item: item[0])
        if delta <= 2:
            return candidate, f"timestamp_nearest_{delta:g}s"
    if len(matching_identity) == 1:
        return matching_identity[0], "unique_operator_task_match"
    return None, "missing"


def discover_trials(workspace: Path) -> list[Trial]:
    roots = [
        workspace / "Data_02_10_2024",
        workspace / "Data_18_09_2024" / "Data_18_09_2024",
    ]
    trials: list[Trial] = []
    for root in roots:
        if not root.exists():
            continue
        collection = root.parent.name if root.parent.name == root.name else root.name
        for video in sorted(root.rglob("*.mp4")):
            info = _parse_stem(video.stem)
            if info is None:
                continue
            filename_operator, task, stamp = info
            operator_dir = next(
                (parent.name for parent in video.parents if OPERATOR_DIR_RE.match(parent.name)),
                filename_operator,
            )
            operator_raw = operator_dir
            skill = operator_raw.split("_", 1)[0].title()
            hand_match = re.search(r"_(left|right)$", operator_raw)
            control_hand = hand_match.group(1) if hand_match else "unknown"
            operator = re.sub(r"_(left|right)$", "", operator_raw)
            emt, emt_note = _find_sensor(video, "emt")
            left, left_note = _find_sensor(video, "left")
            right, right_note = _find_sensor(video, "right")
            stamp_text = stamp.strftime("%Y%m%dT%H%M%S") if stamp else collection
            trial_id = f"{operator_raw.lower()}_{task}_{stamp_text}".replace("-", "_")
            notes = {emt_note, left_note, right_note} - {"exact"}
            trials.append(
                Trial(
                    trial_id=trial_id,
                    collection=collection,
                    operator_raw=operator_raw,
                    operator=operator,
                    skill=skill,
                    control_hand=control_hand,
                    task=task,
                    video=video,
                    emt=emt,
                    left=left,
                    right=right,
                    match_note=";".join(sorted(notes)) if notes else "exact",
                )
            )
    return trials


def read_numeric_csv(path: Path, columns: int) -> np.ndarray:
    with path.open(newline="") as handle:
        values = np.asarray([[float(value) for value in row] for row in csv.reader(handle)])
    if values.ndim != 2 or values.shape[1] != columns:
        raise ValueError(f"Expected {columns} columns in {path}, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite value found in {path}")
    if np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError(f"Timestamps are not strictly increasing in {path}")
    return values


def video_metadata(path: Path) -> tuple[int, float, float, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    duration = frames / fps if fps else 0.0
    return frames, fps, duration, width, height


def _interp(source: np.ndarray, target_ms: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.interp(target_ms, source[:, 0], source[:, column]) for column in range(1, source.shape[1])]
    )


def prepare_trial(trial: Trial, output_path: Path) -> dict[str, float | int]:
    if trial.emt is None or trial.left is None or trial.right is None:
        raise ValueError(f"Trial {trial.trial_id} lacks a required Stage 1 stream")
    emt = read_numeric_csv(trial.emt, 8)
    left = read_numeric_csv(trial.left, 25)
    right = read_numeric_csv(trial.right, 25)

    quaternion_norm = np.linalg.norm(emt[:, 4:8], axis=1)
    emt_valid = (
        (np.max(np.abs(emt[:, 1:4]), axis=1) < 1e6)
        & (np.max(np.abs(emt[:, 4:8]), axis=1) < 2.0)
        & (quaternion_norm > 0.5)
        & (quaternion_norm < 1.5)
    )
    raw_dt_ms = float(np.median(np.diff(emt[:, 0])))
    longest_dropout = 0
    current_dropout = 0
    for is_valid in emt_valid:
        current_dropout = 0 if is_valid else current_dropout + 1
        longest_dropout = max(longest_dropout, current_dropout)

    overlap_start = max(emt[0, 0], left[0, 0], right[0, 0])
    overlap_end = min(emt[-1, 0], left[-1, 0], right[-1, 0])
    keep = (emt[:, 0] >= overlap_start) & (emt[:, 0] <= overlap_end) & emt_valid
    synced_emt = emt[keep]
    if len(synced_emt) < 2:
        raise ValueError(f"Insufficient synchronized samples in {trial.trial_id}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        time_s=((synced_emt[:, 0] - synced_emt[0, 0]) / 1000.0).astype(np.float32),
        glove_left=_interp(left, synced_emt[:, 0]).astype(np.float32),
        glove_right=_interp(right, synced_emt[:, 0]).astype(np.float32),
        emt_position=synced_emt[:, 1:4].astype(np.float32),
        emt_quaternion=synced_emt[:, 4:8].astype(np.float32),
    )
    return {
        "emt_rows_raw": len(emt),
        "emt_invalid_rows": int(np.sum(~emt_valid)),
        "emt_dropout_fraction": float(np.mean(~emt_valid)),
        "emt_longest_dropout_s": float(longest_dropout * raw_dt_ms / 1000.0),
        "samples_synced": len(synced_emt),
        "sensor_duration_s": float((synced_emt[-1, 0] - synced_emt[0, 0]) / 1000.0),
        "max_stream_start_skew_ms": float(max(emt[0, 0], left[0, 0], right[0, 0]) - min(emt[0, 0], left[0, 0], right[0, 0])),
        "max_stream_end_skew_ms": float(max(emt[-1, 0], left[-1, 0], right[-1, 0]) - min(emt[-1, 0], left[-1, 0], right[-1, 0])),
    }
