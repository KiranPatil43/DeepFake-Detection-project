# TRACE verdicts and evaluation, Phase 15.1

The dashboard and local PDF share frontend/src/decision.ts. Experimental labels remain separate from the official API verdict. A failed job follows the existing error path. The application only needs one file.

## Reading a result

- Advanced MP4 uses the server's FAKE or REAL label, displayed as Likely fake or Likely real under Experimental prediction. The official verdict remains Inconclusive. The Phase 12 video rule uses margin >= +0.05 for FAKE. The UI checks the returned cutoff and full margin for consistency and never derives a missing label.
- Incomplete component results, missing clips, poor tracking or an absent prediction give no binary prediction. Technical details preserve raw values.
- Standard image and Standard video follow the backend verdict. The default thresholds are disabled. A numeric score alone cannot establish a decision, even if it is close to 0 or 1.
- The models address visual face swaps. They cannot verify provenance, speaker identity or audio. The GenConViT output order is provisional.

## Evaluation record

The existing Phase 12 mixed-source pilot has 18 manipulated and 18 original clips. Reviewed its frozen protocol, verified saved decisions and replayed the production label function on the saved margins. No new Advanced inference or independent test set in this pass. All clips count in the overall denominator.

| Source | Correct | False alarms | Misses | Unavailable |
|---|---:|---:|---:|---:|
| DFDC crops | 6/12 | 4 | 2 | 0 |
| Celeb-DF v2 | 11/12 | 0 | 0 | 1 |
| RTFS-10K | 10/12 | 0 | 2 | 0 |
| Total | 27/36 | 4 | 4 | 1 |

Accuracy was 75.0% overall and 77.1% among scored clips. Compared with a zero cutoff on the same fallback route, +0.05 prevented one false alarm and added no misses. These small familiar dataset families allow no broad accuracy claim. The older 86% result belongs to a different two-model system.

## Standard mode diagnostics

Ran the baseline on all 36 videos and one midpoint PNG per clip using the frozen file list. Source labels are only proxies for stills. A single frame may contain no visible manipulation. Video and still results are correlated. No threshold was fitted or enabled.

| Mode | Diagnostic cutoff | Correct | False alarms | Misses | Unavailable |
|---|---:|---:|---:|---:|---:|
| Video | 0.25 | 16 | 8 | 5 | 7 |
| Video | 0.50 | 17 | 2 | 10 | 7 |
| Video | 0.75 | 15 | 0 | 14 | 7 |
| Midpoint | 0.25 | 14 | 11 | 7 | 4 |
| Midpoint | 0.50 | 18 | 3 | 11 | 4 |
| Midpoint | 0.75 | 17 | 0 | 15 | 4 |

The 0.25 and 0.75 comparisons were added after the initial 0.50 diagnostic. Five videos failed coverage, one had ambiguous tracking and one had no face samples. Six of these seven retained numeric scores. All seven count as unavailable. Four still images had no usable face.

A reliable standalone photo rule requires independently labelled photographs. For each mode, select thresholds on development sources only and test once on fresh, disjoint sources. Keep all previously examined groups out of that final test.

## Focused comparison on new files

The two trials ran outside the live detector. Only the evaluation scripts and their local data directories are needed to reproduce the calculations. No trained weights, API decisions or production cutoffs changed. All-file counts include unavailable results. The files were new to these project experiments. Pretraining overlap and repeated people under different filenames remain possible.

### Standalone image trial

Used [Sowaiba01/Deepfake](https://huggingface.co/datasets/Sowaiba01/Deepfake) revision d8b18950, an InSwapper collection of paired JPEGs. We selected 60 pairs by deterministic hash order, excluding repeated source or target identifiers across both roles. Thirty pairs formed the development split. The remaining 30 were held back for the test. All 120 file hashes were distinct. JPEGs were processed in memory. This is a narrow benchmark of portraits from one generator.

Compared DeepfakeGuard's current Haar face crop against the [quantized ViT image detector](https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX) revision 4ea3d66d with a hash-checked ONNX file, full image, RGB, 224 by 224, input range -1 to 1 and softmax class 1. These pipelines differ in face handling. The ViT is designed to return a score for the entire image. Its ability to score every portrait cannot establish safe behaviour on files without faces.

The development search tested cutoffs 0.05 to 0.95 in 0.05 steps for each detector. A false alarm cost 1.5 times a miss. Ties favoured fewer misses, then proximity to 0.5 and the smaller cutoff. Unavailable counts were constant per detector across cutoffs. Frozen test results follow.

| Image pipeline | Trial cutoff | Correct | False alarms | Misses | Unavailable | ROC-AUC scored |
|---|---:|---:|---:|---:|---:|---:|
| DeepfakeGuard | 0.40 | 34/60 | 9 | 10 | 7 | 0.729 |
| ViT | 0.70 | 42/60 | 3 | 15 | 0 | 0.664 |

On the same 53 images that both scored, ViT was correct on 38 and DeepfakeGuard on 34. The other four extra correct decisions came from images skipped by the face detector. The ViT missed half the swaps. DeepfakeGuard detected 16 of 30, missed 10 and skipped four. Neither trial cutoff is enabled. The app continues to treat Standard image scores as uncalibrated.

### Video errors and frozen comparison

The earlier DFDC sample contained six source pairs. The live rule assigned the same label to both members in each pair, giving four false alarms and two misses. The median SIFTA score was 0.932 on originals and 0.936 on swaps. GenConViT-ED ranked the swapped clip higher in all six pairs. This suggested a testable change to the existing combination. It does not identify a causal fault in any model. The GenConViT export label order remains provisional.

We treated 24 Phase 11 and 35 scorable Phase 12 clips as development data. We tried adding a gain times (GenConViT score minus 0.5) to the existing margin, with gain in {0, 0.5, 1, 1.5, 2} and cutoffs in {-0.10, 0, 0.05, 0.10, 0.20, 0.30}. The loss was 1.5 times the number of false alarms plus misses. The chosen gain was 1 and the cutoff remained 0.05. Development correct decisions increased from 47 to 52 of 59.

The new test comprised one matched pair from each of DFDC crop parts 4 to 7 and one pair per RTFS generator. The ordered file list was fixed before scoring. Each video was scored independently using the Phase 12 evaluator. Both policies used the same component outputs. Eight DFDC clips and four RTFS clips provide a small stress test. This mix differs from the previous pilot. Directly comparing percentages across those cohorts would be misleading.

| New videos | Current correct | Trial correct | Current false alarms / misses | Trial false alarms / misses |
|---|---:|---:|---:|---:|
| DFDC crops | 7/8 | 7/8 | 0 / 1 | 1 / 0 |
| RTFS | 4/4 | 4/4 | 0 / 0 | 0 / 0 |
| Total | 11/12 | 11/12 | 0 / 1 | 1 / 0 |

All clips were scored. One source pair improved and one worsened. Under the chosen error costs the current rule incurred 1 point and the trial 1.5 points. The gain seen on development clips did not carry over. Six pairs provide little precision. These results describe experimental labels and do not establish an overall accuracy for the application.

### Decision and verification

Keep the existing video rule and leave the image cutoffs disabled. Neither change demonstrated a convincing benefit for detecting swaps on independent files. No changes to the app, model weights in use, or reported verdicts were made during this comparison.

Local scripts in `storage/phase15_1` are `trial_image.py`, `trial_video.py` and `check_trial.py`. Run `.venv\Scripts\python.exe -B storage\phase15_1\check_trial.py` from the project root to verify cached decisions without downloading media or repeating inference. The trial drivers use public downloads. Local data under the user's Deepfake-Evaluation folder is split between phase15_1_image and phase15_1_video. Keep these evaluation files separate from the deployed app.

## Local checks

Run npm run build and node --test tests/decision.test.mjs from frontend. The tests render the React report and check PDF text using synthetic cases. Run python -m pytest ml/tests backend/tests -q with the project interpreter. Local evaluation assets are required for storage/phase12/test_phase12.py and storage/phase15_1/audit.py. The latter reads cached scalar results when present. Media and generated data stay outside version control.