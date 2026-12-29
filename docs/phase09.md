# Phase 09 | Three-model single-video experiment

Open the project in VS Code. Choose **Terminal > Run Task > Phase 09: Analyze one MP4 (three models, experimental)**. Paste the path to a single local MP4, with or without surrounding quotes. A matching original is unnecessary. The default input is a familiar demonstration clip. To try an unknown file, replace the default path.

From project-root PowerShell, use either command.

```powershell
.\.venv\Scripts\python.exe -m ml.phase09 "data\samples\pair_02\test2.mp4"
.\.venv\Scripts\python.exe -m ml.phase09 "data\samples\pair_02\fake2.mp4" --json
```

## Interpreting the result

- A nonnegative signed margin produces an experimental FAKE indication. A negative margin produces REAL. Neither is a calibrated probability. The formal verdict stays inconclusive. A missing label indicates insufficient evidence or a failed analysis. Check the reason and warnings.
- These models examine facial manipulation in video. They do not analyse audio, check provenance or establish authenticity. SIFTA may select a different face. Poor quality, missed detections and distribution changes can affect predictions.
- The tool runs locally on CPU. The input file is read directly. No uploads, reference clip, external APIs, score manifest or label lookup are needed during inference. Keep the model assets and the local Python environments installed.
- The app, HTTP endpoints, image pipeline and Phase 06 command are unchanged. All use is subject to the research restrictions of the source models.

## Implementation

The entry point is `ml/phase09.py`. It preserves the previous size, duration and input checks. One Haar detection pass supplies primary-track boxes for DeepfakeGuard and GenConViT. Both expand by 18% on each side. DeepfakeGuard rounds the padding. GenConViT rounds the endpoints before clipping, following the stored Group A evaluation. Half-pixel ties can produce a one-pixel difference. Separate 224-pixel tensors preserve both preprocessing contracts. SIFTA uses its existing isolated CPU worker and requires four valid clips.

The GenConViT-ED ONNX file is hash-checked and runs on RGB ImageNet-normalized NCHW float32 inputs. Its two outputs are averaged separately after sigmoid. Column 0 is the extra classifier feature. The authors' ED branch emits two logits. Their prediction code maps winning index 0 to fake through an index flip. The converter's examples and output interpretation agree, but the summary table reverses the columns. The ONNX export carries no class names. No original PyTorch checkpoint comparison was performed. Preserve both the score convention and the weights together.

- [Author inference code at the inspected commit](https://github.com/erprogs/GenConViT/blob/2c1d0bd7eecea94926595781a744e3f4b8b55290/model/pred_func.py)
- [Converter model card](https://huggingface.co/pranjal-pravesh/GenConViT-onnx)
- [Exact ONNX artifact](https://huggingface.co/pranjal-pravesh/GenConViT-onnx/blob/b1078f3c9c92dab1df2cdf019e149f43770d9160/genconvit_ed_inference.onnx)

The pretrained networks are unchanged. A local ridge classifier combines their outputs. It uses the Phase 08 three-model recipe with visual kernel weight 4, a unit penalty and a standardized logit for GenConViT column 0. The final refit uses all 200 Group A rows. Its file lives at `~/.deepfake-detector/phase09/candidate.json`. The runtime verifies a pinned SHA-256 digest before use. The Desktop copy of GenConViT is preserved and a verified copy is installed in `ml/weights/`. Do not edit the pin to work around an integrity failure.

## Reproducibility

`storage/phase09/build.py` checks the earlier Group A artifacts, independently reproduces the 200 held-out development decisions and exports the research classifier. Training and verification utilities need the development caches. Run the standalone command without them. The build refuses to overwrite different artifacts. `storage/phase09/export.json` records the export. `export_check_v2.json` compares the final serialized model with the matrix calculation across all 200 rows for numerical consistency only. The unversioned export check predates the crop fix. Versioned smoke records include runtime and classifier hashes.

The earlier Phase 08 comparison reached 185/200 (92.5%) on its primary source-grouped split. The median across the same 20 dependent splits was 88.5%. These are development figures. The earlier independent 86% result belongs to the two-model system. The new classifier needs a separate untouched evaluation before claims about unseen videos.

## Windows CPU smoke checks

The checks invoked the real single-file JSON command in a fresh Python process per video. Elapsed wall time includes interpreter startup. These familiar examples are for integration checks only. Group A examples were included in the final refit and the other two examples have been inspected repeatedly.

| Input | Expected | Experimental label | Margin | Wall time |
|---|---|---|---:|---:|
| Group A 001 original | REAL | REAL | -0.9381 | 45.97 s |
| Group A 001 manipulated | FAKE | FAKE | +0.5944 | 49.51 s |
| test2.mp4 | REAL | REAL | -0.7013 | 43.07 s |
| fake2.mp4 | FAKE | REAL | -0.0958 | 43.07 s |

Average wall time was 45.4 seconds. The GenConViT stage took 2.38 to 4.59 seconds and SIFTA took 34.12 to 37.48 seconds. Maximum reported process peaks were 452.6 MiB for the main process and 1,436.7 MiB for the SIFTA worker. These are separate measurements. Simultaneous total memory was not measured.

The first attempt on the original differed from the cached GenConViT score by 0.00158 due to rounding. After preserving the endpoint rule, the largest absolute difference across both GenConViT columns for the two Group A clips was below 6e-9. DeepfakeGuard and SIFTA matched the stored scalar scores exactly. The final exported classifier reproduced the matrix calculation on all 200 development rows within 1.1e-14.

The missed swap on fake2.mp4 deserves particular attention. GenConViT scores were 0.074185 and 0.926222, consistent with the earlier recorded frame logits within 1e-8. In the new refitted classifier, the other terms totalled +0.10551 and the GenConViT term contributed -0.20133. The resulting negative margin is a real classification miss. The other terms are not a replay of the older classifier because the coefficients were refitted. The threshold was left unchanged. Retain the previous standalone detector alongside this experiment. Do not promote the new classifier based on these examples.

Local regression command

```powershell
.\.venv\Scripts\python.exe -B -m pytest ml/tests backend/tests storage/phase08/test_audit.py -q -p no:cacheprovider
```

The suite passed 187 tests with one existing HTTP client deprecation warning. The task definition and quoted path handling were checked programmatically. Manual selection in the VS Code interface was not exercised.