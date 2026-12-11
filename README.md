# Bronchoscopy Skill Assessment Using Operator Hand Gestures

**[Read the paper (PDF)](paper/main.pdf)** · [Study data](data/README.md) · [Clinical videos, glove windows and annotations](data/clinical/README.md) · [Reproduce the analyses](docs/reproduction.md) · [Clinical results by procedure](results/clinical_agreement.csv)

How much can a bronchoscopist’s hand movements tell us about a few seconds of navigation? In a lung phantom, we recorded both hands and tracked the bronchoscope tip. A model predictive path integral (MPPI) controller generated a feasible reference for each recorded route. Four motion features and the operator’s experience group supplied local training targets for a spatiotemporal graph convolutional network (ST-GCN). In six patient procedures, we compared glove-only predictions with an expert’s video annotations.

![Bronchoscopy study setup showing the instrumented phantom and clinical data collection](paper/figures/experiment.jpg)

## Run the study

From a Linux x86-64 workstation with Python 3.12 and its virtual environment module:

```bash
git clone https://github.com/mohsenkhadem1/bronchoscopy-skill-assessment.git
cd bronchoscopy-skill-assessment
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python reproduce.py
```

Open `build/clinical_agreement.pdf` for the clinical figure, `build/clinical_agreement.csv` for all six procedures, and `build/split.txt` for checkpoint performance. The command verifies input checksums, regenerates the paper’s clinical table, replays the reference trajectories, checks the network and split indices, and synchronises the 52 raw sensor triplets. To run just the clinical comparison, use `python reproduce.py clinical`. Fresh network training has its own command and hardware notes. [Reproduction guide](docs/reproduction.md)

## Score a glove window

Use the supplied checkpoint on a segment listed in the split manifest:

```bash
python code/predict_glove.py --segment Expert_04_task_01_02_seg_1
```

The example gives a score of **0.838** on CPU. For a batch in the study’s preprocessed representation, use `--input windows.npy` instead. The array axes are window, channel, frame, joint and hand, with shape `(N, 3, 49, 16, 2)`. The command writes one score per window as CSV. [Window keys](data/reconstructed_seed42_split.csv) · [Inference code](code/predict_glove.py)

## Results

| Question | Evaluation | Result |
|---|---|---|
| Does the choice of reference affect the positional feature? | Five expert and six novice phantom operators, ranked by median squared tip deviation | MPPI ranked 22 of 30 expert–novice pairs correctly (AUC **0.733**). A 17-frame cubic smoother ranked 15 of 30 (**0.500**). |
| How well do glove scores transfer to new operators? | Fresh fits against phantom targets, with hand-swapped copies kept together | Mean absolute error was **0.195** on 185 held-out windows and **0.278** on 291 windows from three held-out operators. |
| How closely did clinical predictions agree with expert review? | Six procedures, three clinicians, 1,152 reviewed window midpoints, threshold 0.4 | The model identified **748 of 987 good windows** (75.8%) and **30 of 165 error windows** (18.2%). |

The phantom scores measure agreement with trajectory-derived targets. The clinical comparison uses independently reviewed procedures. Good windows were common, and the model missed most expert-marked errors. Overlapping windows from the same procedure are dependent observations.

<p align="center"><img src="results/clinical_agreement.png" width="450" alt="Continuous glove scores for two procedures with a threshold at 0.4 and separate rows for model and expert error marks"></p>

The blue curve is the glove score. The two rows beneath each curve show where the model and the expert marked errors. [All six procedures, with both classes’ precision, recall and intersection over union](results/clinical_agreement.csv)

## Explore the repository

| Resource | Contents |
|---|---|
| [Paper and figures](paper/main.pdf) · [LaTeX source](paper/main.tex) | The method, figures, clinical table and cited literature |
| [Data guide](data/README.md) | Archive layout, sensor units, window identifiers, checkpoint and split manifest |
| [Analysis code](code/) · [Command guide](docs/reproduction.md) | Clinical scoring, motion replay, phantom features, label refinement, glove baselines and training |
| [Trial manifest](data/phantom_trials.csv) · [Split indices](data/reconstructed_seed42_split.csv) | 95 retained phantom trials and the partition of 1,848 original and hand-swapped records |

**Authors.** Zhaoxing Deng, Francis Xiatian Zhang, Katie Hamilton, Lewis Bain, Ahsan A. Akram, Adam Marshall, Kevin Dhaliwal and Mohsen Khadem. [Citation metadata](CITATION.cff)
