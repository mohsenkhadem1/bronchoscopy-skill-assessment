# Reproduce the paper

Run commands from the repository root. The CPU workflow uses CPython 3.12 and the package versions in [requirements-cpu.txt](../requirements-cpu.txt). The [quick start](../README.md#run-the-study) creates the environment. Inputs are included in the clone. All generated outputs go under `build/`; pass `--output PATH` to keep independent runs in different directories.

## Choose an analysis

| Command | What it computes | Output under `build/` |
|---|---|---|
| `python reproduce.py verify` | Checks SHA-256 digests, trial IDs, raw sensor triplets and clinical archive membership using the Python standard library | Verification summary on the console |
| `python reproduce.py clinical` | Replays all six glove tensors, applies the 0.4 threshold to midpoint-aligned predictions and tests clinician-held-out threshold selection | `clinical_checkpoint.txt`, `clinical_agreement.csv`, `clinical_agreement.tex`, `clinical_agreement.pdf`, `clinical_thresholds.txt` |
| `python reproduce.py phantom` | Checks four features in 924 windows; compares MPPI with smoothing; evaluates label refinement, experience discrimination and a glove-only ridge baseline | `phantom_features.txt`, `label_refinement.txt`, `refinement_rounds.txt`, `glove_ridge.txt` |
| `python reproduce.py motion` | Replays 16,171 motion updates, reconstructs waypoints and compares sampled candidate costs | `motion_replay.txt`, `waypoints.txt`, `control_costs.txt`, `heading_costs.txt` |
| `python reproduce.py model` | Loads the saved network, evaluates glove scores and reconstructs the split and first-epoch batch order | `checkpoint.txt`, `split.txt`, `split.csv` |
| `python reproduce.py sync` | Aligns the two glove streams with valid electromagnetic samples in each of 52 raw phantom trials | `sensors/*.npz`, `sensors/quality.csv` |
| `python reproduce.py train --device cuda` | Trains the clinical comparator for 15 epochs per fold and fresh phantom networks for 200 epochs per fit | `train_record.txt`, `train_record_fixed.txt`, `train_grouped.txt`, `train_fold_targets.txt` |
| `python reproduce.py manuscript` | Compiles the LaTeX source and bibliography with Tectonic on the system path | `main.pdf` |

With no arguments, the runner executes the first six rows. The clinical CSV, LaTeX table and split manifest must match the tracked files byte for byte. The motion and feature scripts check numerical tolerances against the archived arrays. Use `--threads N` to set the number of CPU math threads, which defaults to two.

## Clinical agreement

The clinical inputs are the [six-case glove windows and anonymised videos](../data/clinical/README.md), published window scores, recording-relative times and expert-reviewed intervals. Videos are optional for the numerical analyses. The clinical workflow compares every checkpoint prediction with its released four-decimal score, matching both window endpoints before scoring. A window is eligible when its midpoint falls inside a reviewed segment, including the start and excluding the end. A score below 0.4 predicts error. The CSV gives both classes’ metrics; Table II treats good performance as positive. The pooled row sums the confusion counts before division. Window timing can be explored directly:

```bash
python code/evaluate_clinical.py --anchor start
python code/evaluate_clinical.py --anchor end
python code/evaluate_clinical.py --figure build/clinical_agreement.png
```

For midpoint scoring the expected good-class counts are TP 748, FP 135, FN 239 and TN 30. For the error class, precision is 0.112 and recall is 0.182. The threshold experiment fits on two clinicians and evaluates the remaining clinician on all their procedures. [Clinical scoring](../code/evaluate_clinical.py) · [Threshold selection](../code/evaluate_clinical_thresholds.py)

### Verify the clinical glove recordings

The default clinical workflow runs from the public tensors. To train the expert-supervised comparator from these inputs and compare its predictions to the study run on the documented GPU environment:

```bash
mkdir -p build
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python code/train_clinical_expert.py build/clinical_expert_held_out.csv --device cuda
cmp results/clinical_expert_held_out.csv build/clinical_expert_held_out.csv
```

For an independent reconstruction from authorised source recordings, the following command exports both the model inputs and the window scores:

```bash
python code/replay_clinical_gloves.py "$CLINICAL_ZIP" build/clinical_window_scores.csv --window-directory build/clinical_windows
cmp data/clinical_window_scores.csv build/clinical_window_scores.csv
```

Replay checks each glove file by SHA-256, both timestamp endpoints and the checkpoint predictions. Five cases reproduce all 1,029 archived scores at four-decimal precision. All 124 archived C2-P3 scores reproduce using C2-P2 input. For C2-P3, the scorer takes the last 49 samples strictly before each scheduled end second (282–364 and 500–540 inclusive) on its own bilateral clock. The same rule recovers every endpoint on the historical C2-P3 schedule. The annotated video and glove streams use elapsed time from their respective recording starts. The files do not establish their physical synchronisation to a video frame. The replay preserves the recorded signs of wrist quaternions. A sign change can yield a large apparent angular velocity even for a small physical rotation.

The expert-label experiment uses the same midpoint windows with all procedures for each test clinician held out. The seed, 15 epochs, batch size and class weighting are fixed before fitting. The reported run used PyTorch 2.11 and CUDA 13.0 on an RTX 5090. GPU and CPU training can differ numerically. At a good-score cutoff of 0.5 the network detected 111 of 165 errors and raised 800 false alerts. Its pooled AUROC was 0.420. [Held-out scores and labels](../results/clinical_expert_held_out.csv)

## Phantom targets and motion

Position error is in mm², heading deviation in degrees, excess turning in radians, and backward movement is a count. For the reference comparison, each operator contributes one median per method. The four-round label update gives equal weight to the previous target and classifier probability. The eight-round sensitivity check uses the same retrospectively fitted operator weights. Experience discrimination is evaluated separately by holding out an expert and a novice together. [Feature definitions](../code/evaluate_phantom.py) · [Label fits](../code/evaluate_label_refinement.py) · [Round-count check](../code/audit_refinement_rounds.py)

The one-step dynamics test uses each saved pose and applied control. The independent controller test starts at a measured pose and generates all 15 commands of one reverse interval. Across the 95 trials, the waypoint test compares 24,507 projected tip positions with the saved positions. These checks establish different levels of replication. The stage-cost analysis identifies the heading and insertion-speed-change terms; the separate reversal gate on forward intervals limits full controller replay. [Motion integrator](../code/verify_mppi.py) · [Waypoint reconstruction](../code/reconstruct_waypoints.py) · [Control costs](../code/compare_mppi_costs.py) · [Heading comparison](../code/verify_mppi_heading.py)

## Glove checkpoint and training

Each input has shape **3 channels × 49 frames × 16 nodes × 2 hands**. The checkpoint uses four graph blocks and a sigmoid readout. The seed-42 record split puts 1,478 augmented records in training and 370 in testing. All 11 operators appear in both partitions. Of the 370 test records, 296 have their hand-swapped counterpart in training. The checkpoint gives train MSE 0.00075 and test MSE 0.01202 on that partition.

The `train` command evaluates four configurations. The shared-seed fit uses full-precision targets, holds input normalisation statistics fixed after the first epoch and halves the initial learning rate of 0.0004 after epoch 100. This is a reproducible reconstruction of the training configuration. A fixed-rate fit on the same records provides the comparison for the window and operator experiments. The grouped fits keep each hand swap with its original and evaluate original test windows only. The last command fits targets and target percentiles using only each training fold.

| Training evaluation | Test windows or records | Expected result |
|---|---:|---|
| Shared-seed record split | 370 | Test MSE 0.01253 |
| Fixed-rate record split | 370 | MAE 0.135, RMSE 0.160 |
| Original-window holdout | 185 | MAE 0.195, RMSE 0.250 |
| Three operators held out | 291 | MAE 0.278, RMSE 0.332 |
| Training-fold targets, three operators held out | 291 | MAE 0.292, RMSE 0.346 |

The 200-epoch figures were obtained on an NVIDIA RTX 5090 with Python 3.12, PyTorch 2.11.0+cu130, NumPy 2.5.1, SciPy 1.17.0 and scikit-learn 1.9.0. To use this configuration on a compatible NVIDIA system, create a separate Python 3.12 environment:

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install numpy==2.5.1 scipy==1.17.0 scikit-learn==1.9.0
python reproduce.py train --device cuda
```

The CPU environment also supports `python reproduce.py train --device cpu`. Floating-point reductions can vary by device and library version. For one configuration, run the trainer directly; for example, `python code/evaluate_stgcn_splits.py --device cuda --fold-targets`. [ST-GCN and split implementation](../code/evaluate_stgcn_splits.py) · [Checkpoint structure](../code/verify_checkpoint.py) · [Glove ridge baseline](../code/evaluate_glove_splits.py)
