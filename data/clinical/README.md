# Clinical glove windows and endoscopic videos

The six case codes match Table II. Each NPZ contains only two numeric arrays: `features` (float32, window × 3 channels × 49 frames × 16 hand nodes × 2 hands) and `bounds_ms` (int64, start and end in milliseconds from the recording origin). Left hand precedes right hand. The 1,153 windows include the one whose midpoint falls outside a reviewed interval. The expert comparison uses the remaining 1,152. The [reviewed and error intervals](review_intervals.csv) are in elapsed seconds; starts are inclusive and ends exclusive. The windows preserve the values used for checkpoint inference and clinician-held-out training.

| Procedure | Glove windows | Anonymised procedure video |
|---|---|---|
| C2-P2 | [C2-P2.npz](C2-P2.npz) | [MP4](https://github.com/mohsenkhadem1/bronchoscopy-skill-assessment/releases/download/clinical-data-v1/C2-P2_procedure.mp4) |
| C2-P3 | [C2-P3.npz](C2-P3.npz) | [MP4](https://github.com/mohsenkhadem1/bronchoscopy-skill-assessment/releases/download/clinical-data-v1/C2-P3_procedure.mp4) |
| C2-P6 | [C2-P6.npz](C2-P6.npz) | [MP4](https://github.com/mohsenkhadem1/bronchoscopy-skill-assessment/releases/download/clinical-data-v1/C2-P6_procedure.mp4) |
| C4-P1 | [C4-P1.npz](C4-P1.npz) | [MP4](https://github.com/mohsenkhadem1/bronchoscopy-skill-assessment/releases/download/clinical-data-v1/C4-P1_procedure.mp4) |
| C5-P1 | [C5-P1.npz](C5-P1.npz) | [MP4](https://github.com/mohsenkhadem1/bronchoscopy-skill-assessment/releases/download/clinical-data-v1/C5-P1_procedure.mp4) |
| C5-P2 | [C5-P2.npz](C5-P2.npz) | [MP4](https://github.com/mohsenkhadem1/bronchoscopy-skill-assessment/releases/download/clinical-data-v1/C5-P2_procedure.mp4) |

Each silent recording retains the endoscopic viewing field. Hidden spans display “Footage removed for anonymity” on the original timeline. The [video index](video_index.csv) records durations, frame counts and reviewed coverage. [Visibility intervals](video_visibility.csv) identify the spans shown and hidden. The release uses the study's elapsed-time alignment. There was no documented shared hardware clock between gloves and video.

To download and verify the videos from the repository root, run:

```bash
gh release download clinical-data-v1 --pattern '*.mp4' --dir build/videos
(cd build/videos && sha256sum -c ../../data/clinical/videos.sha256)
```

[Analysis and training instructions](../../docs/reproduction.md#clinical-agreement)
