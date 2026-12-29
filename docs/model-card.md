# Model card — deepfakeguard_v2 (Part 02)

## Source and licence

- Author: Samson Siby
- Source: <https://huggingface.co/Samson5827/deepfakeguard-v2>
- Terms: research and non-commercial use only, per the author. Out of
  scope per the author: commercial use, and legal, disciplinary, or
  journalistic decisions.
- No code from the model repository was executed, and no replacement
  weights were downloaded. The weights file was supplied by the project
  owner as an attachment.

## Local file

- Expected location: `ml/weights/deepfakeguard_v2.onnx` (ignored by Git).
- Attached copy: 16,134,671 bytes, SHA-256
  `87facafa6ff2752f9e4d463ee22a43c369efa7e247eb627886f2b42c50ee9212`.
  It is a real ONNX binary (tf2onnx producer), not an HTML page or a Git
  LFS pointer.
- No trusted published hash was found on the model card, so this hash is a
  local record only — no integrity match against the publisher is claimed.
  `ml.verify_model --inspect` recomputes the hash of the file actually on
  disk; if it differs from the value above, it is a different file.

## Labels and score direction

`ml/weights/labels_v2.json` was supplied by the user (not independently
downloaded) and is consistent with the model card:

- Class 0 = `fake`, class 1 = `real`.
- The single sigmoid output `p` is the probability of **real**:
  `real_score = p`, `fake_score = 1 - p`. Sigmoid is never applied twice.
- In the labels file, `"positive_class_name": "real"` names the sigmoid
  output class. Evaluation (`ml/evaluate.py`) separately treats **fake**
  as the positive class. Do not confuse the two conventions.

## Verified tensor contract

- Input `input`: `[batch, 224, 224, 3]` float32, NHWC.
- Output `output_0`: `[batch, 1]` float32.
- Runtime: ONNX Runtime, `CPUExecutionProvider` only.

## Preprocessing contract

Largest frontal face (OpenCV Haar cascade) → expand the box by 18% on each
side, clipped to the image → resize 224×224 with `INTER_AREA` → BGR to RGB
→ float32 pixels in the original 0–255 range → batch dimension. No
division by 255 and no ImageNet normalisation: the exported graph rescales
internally and the model card specifies raw 0–255 input. If no usable face
is found, the result is inconclusive with null scores; the whole image is
never classified as a fallback.

## Training background (author-reported)

EfficientNetB0 transfer learning, trained on Celeb-DF v2 frames split by
video. The author reports held-out accuracy of 80% and fake recall of 0.78
on 2,416 images. **That is the author's result on the author's data, not
this project's result.** This project has not yet run a labelled evaluation
(see `ml/evaluate.py`); until it does, no accuracy is claimed here.

## Limitations

- Trained on one dataset of face-swap manipulations; not validated for
  fully AI-generated media or other manipulation types.
- Haar cascade misses side-on, covered, or very small faces.
- Roughly 1 in 5 fakes was classified real in the author's evaluation.
- Scores are raw model outputs: not measured accuracy, not calibrated
  confidence, not proof of authenticity. No decision threshold is
  validated yet, so Part 02 returns scores with an inconclusive verdict
  (`threshold_not_validated`) unless a threshold is configured explicitly
  as an unvalidated experiment.
- Video analysis is frame-based sampling only: no audio, no motion
  learning, sparse samples are not continuous evidence.

## Deferred

- **Grad-CAM**: deferred. It requires gradients from a verified
  gradient-enabled version of this exact model; the ONNX export is
  inference-only. Part 02 provides occlusion-sensitivity maps instead and
  never labels them Grad-CAM.
- **FFT-CNN / CNN-LSTM fusion and calibration**: deferred. No compatible
  pretrained checkpoints exist locally, and none were downloaded. Fusion
  weights will not be invented, and a frame average is not temporal deep
  learning.
- **FFT spectrum visualisation**: optional descriptive extra, not a
  trained frequency detector; deferred behind the verified baseline.