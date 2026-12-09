# Bronchoscopy Skill Assessment Using Operator Hand Gestures

[Manuscript source](main.tex) by Deng et al.

## Data

- [Processed study archive](data/data_st_gcn.zip) contains saved MPPI trajectories, controls and segment results for 95 phantom trials, processed glove signals, skill scores, figures and the trained ST-GCN checkpoint. It also contains expert annotations, segment timings and model predictions for six clinical cases from three clinicians.
- [Raw phantom sensor archive](data/phantom_raw_sensors.zip) contains the electromagnetic tip tracking CSV and two glove CSVs for each of the 52 manuscript trials matched to raw recordings. Archived CSVs retain the values recorded by the acquisition software. Tip tracking columns are time, x, y, z, qx, qy, qz and q0. The glove streams store time, wrist quaternion and 20 glove measurements.
- [Phantom trial manifest](data/phantom_trials.csv) indexes the full set of 95 trials and gives archive paths for the raw sensor files where available.

The clinical archive entries contain derived outputs. The raw phantom video recordings are held locally.

## Code

Verify the archives with Python 3.10 or later from this folder.

    python code/verify_data.py

[MPPI prototype](code/mppi_control.py) demonstrates the controller for a single target and requires PyTorch and Matplotlib. It is an earlier standalone prototype.

[Phantom preprocessing](code/phantom_preprocessing) contains the local sensor synchronization utilities. To rebuild synchronized NumPy files for the 52 raw sensor trials, run these commands from this folder.

    python -m pip install -r code/phantom_preprocessing/requirements.txt
    python code/phantom_preprocessing/sync_archive.py synced_phantom

The original indexing script at [prepare_stage1.py](code/phantom_preprocessing/scripts/prepare_stage1.py) uses the acquisition layout with videos and corresponding sensor CSVs.

The checkpoint and saved outputs support inspection of the study results. The final study-specific MPPI generation and ST-GCN training source are still needed for end-to-end reproduction.
