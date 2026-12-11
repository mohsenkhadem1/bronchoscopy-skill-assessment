# Study data

| File | Contents |
|---|---|
| [data_st_gcn.zip](data_st_gcn.zip) | Processed phantom trajectories, glove tensors, scores, ST-GCN checkpoint, clinical predictions and expert intervals |
| [phantom_raw_sensors.zip](phantom_raw_sensors.zip) | Electromagnetic tip tracker and bilateral glove CSVs for 52 phantom trials |
| [phantom_trials.csv](phantom_trials.csv) | One row per retained phantom trial, with experience group, operator, task and paths into the raw ZIP where available |
| [reconstructed_seed42_split.csv](reconstructed_seed42_split.csv) | One row per original or augmented record, with zero-based indices, partition, counterpart and first-epoch position/batch |
| [Clinical case files](clinical/README.md) | Model-input tensors for all 1,153 bilateral glove windows, six anonymised MP4 downloads, reviewed and error intervals, video visibility and checksums |
| [clinical_window_scores.csv](clinical_window_scores.csv) | Six verified case score series with start and end timestamps in milliseconds |
| [clinical_glove_sources.csv](clinical_glove_sources.csv) | SHA-256 fingerprints of the two restricted source glove streams per procedure |
| [SHA256SUMS](SHA256SUMS) | SHA-256 digests of the study data files |

The phantom cohort comprised five experts and six novices. Of 99 recorded trials, four were excluded after sensor damage was identified. The 95 retained trials comprise 42 expert and 53 novice trials. They yielded 924 three-second windows at a 1.5-second stride. Hand swapping gives 1,848 network inputs. The clinical files contain prediction and annotation derivatives for six procedures from three clinicians.

## Processed archive

All paths inside the ZIP start with `data_st_gcn/`. The analysis scripts read the members directly.

| Directory | Unit of observation and use |
|---|---|
| `mppi_results/` | Each trial’s measured tip trajectory, simulated reference poses, applied controls and waypoint boundary indices |
| `processed_data/` | Dictionaries keyed by trial or segment, including trajectory features, aligned segments, original and hand-swapped glove arrays, and score tensors |
| `time_series/` | Trial-keyed segment scores and window times |
| `model/` | The PyTorch state dictionary used by the checkpoint evaluation |
| `predictions/` | Source score dictionaries for replay audits. The evaluation reads `clinical_window_scores.csv`, which pairs C2-P3 with its own glove recording |
| `annotations/` | Reviewed navigation segments and expert-marked error intervals for the same procedure IDs |

A key such as `Expert_04_task_01_02_seg_1` names one segment from one phantom trial. Its `_aug` counterpart exchanges the hands. The first 924 records are originals and the next 924 are their swaps in matching order. Time-overlapping windows retain separate segment IDs.

## Raw sensor synchronisation

The raw files are headerless numeric CSVs. Column zero holds the acquisition time in milliseconds. Tracker rows contain position in millimetres followed by quaternion components in **x, y, z, w** order. Each glove row contains a wrist quaternion and 20 glove measurements. The processed motion replay represents poses with a **w, x, y, z** quaternion.

Run `python reproduce.py sync` from the repository root. Each NPZ contains `time_s` from the first valid shared sample, `emt_position`, `emt_quaternion`, `glove_left` and `glove_right`. All arrays share their first dimension. The synchroniser removes invalid tracker poses and interpolates glove channels to tracker timestamps within the shared recording period. The accompanying `quality.csv` records stream overlap, tracker dropouts and sample counts for each trial. [Synchronisation code](../code/sync_phantom.py)
