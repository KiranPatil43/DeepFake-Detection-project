# Phase 06 single-video detector

Run this research tool from the project root. It needs a single local MP4. It does not use a reference video, a manifest, a network service, a results CSV or a running API.

## Run in VS Code

Press Ctrl+Shift+P, choose **Tasks: Run Task**, then **Phase 06: Analyze one MP4 (experimental)**. Replace the sample path with a single MP4 path. You can paste Windows **Copy as path** directly, including its quotes. Unquoted paths and paths relative to the project root work too. Run this once per video. The older SIFTA task runs a different model.

## Run in PowerShell

```powershell
.\.venv\Scripts\python.exe -m ml.standalone "data\samples\pair_02\test2.mp4"
.\.venv\Scripts\python.exe -m ml.standalone "data\samples\pair_02\fake2.mp4" --json
```

For machine use, read standard output with --json. Exit code 0 means analysis completed, including a clip with insufficient evidence. Exit code 1 indicates a processing failure. Invalid CLI arguments return 2. The Python entry point is `ml.standalone.analyze(path)` in the main environment.

## Read the output

- The experimental face-swap classifier emits REAL for a negative margin and FAKE for zero or above. A small absolute margin is close to the boundary. The margin has no probability interpretation. REAL cannot authenticate a video.
- The formal verdict stays inconclusive and validated stays false until independent testing. Missing or insufficient evidence yields a null experimental label. Always inspect reason, quality and warnings.
- The two model scores have different scales. Fusion also uses visual features. No reference score is subtracted and no score is a measured confidence percentage.
- Timings cover analysis including worker startup, excluding startup of the main interpreter. Worker load and analysis are parts of worker time. Peak memory is a separate process high-water mark in MiB for each process. The peaks can occur at different times.
- Only sparse visual samples are analysed. The two face-selection methods can follow different faces. Competing detections, clipped margins and low coverage deserve inspection. No audio, identity checks, generated-scene detection or forensic proof are provided.

## Local prerequisites

The main project environment runs OpenCV and ONNX Runtime on CPU. The child interpreter in `storage/sifta-env` runs the pinned SIFTA adapter and PyTorch in offline mode. Models live under `ml/weights`. The final research classifier is stored separately at `%USERPROFILE%\.deepfake-detector\phase06\candidate.json` outside the synced project. Its SHA-256 is `994f2de6f52b3a87f656d1122d125141d6ab1e43cd991859fc85dc932d4996e6`. A checkout alone omits weights, local environments and this private classifier. Keep the original files and their applicable research-use terms.

## Pipeline and safeguards

1. Check local MP4, metadata, size (200 MiB maximum) and duration (10 minutes maximum). A 15-frame clip is the minimum span of a single SIFTA window. Four distinct usable windows are required, so some short videos remain inconclusive.
2. Use the existing DeepfakeGuard frame sampler, primary track and median. Only successful primary face tensors contribute to 1,280-dimensional pooled feature summaries. Check every corresponding OpenCV score against ONNX Runtime within 0.0001.
3. Use SIFTA's YuNet primary crop and four 8-frame windows. Extract the 512-dimensional vector before classification for each window. Only summary values pass through the private subprocess pipe. No face crops, thumbnails or vectors are written by the command.
4. Feed the two scores and both sets of feature means and population standard deviations to the saved Group A refit. Its visual weight already lives in its coefficients. A missing model or incomplete input never silently falls back to another classifier.
5. Inspect the result. Each invocation loads the models independently. This tool leaves the web application's detector and decision policy unchanged.

## Troubleshooting

Use the main project Python for the command. For candidate_missing or candidate_hash_mismatch restore the exact pinned classifier to the local path. For sifta_environment_missing or sifta_load_failed check the isolated environment and SIFTA assets. For insufficient_sifta_faces or no_usable_face_samples try a longer clip with a clearly visible face. Avoid changing the file while the command runs.

Run `.\.venv\Scripts\python.exe -m pytest ml/tests backend/tests -q` for the automated checks. Evaluation data is used only by the separate local parity tests. The 90.5% figure from Group A describes cross-validation on development data. Comparing a refit to stored features checks the implementation, not real-world performance.