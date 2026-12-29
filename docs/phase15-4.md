# TRACE | Phase 15.4 demo guide

Start with **one file**. TRACE looks for visual evidence of a face swap. A paired original is useful when measuring accuracy, but the analyser never requires one.

## Start on the prepared Windows laptop

Open two PowerShell terminals at the project root. If both URLs already work, use the existing services. Keep one API worker and keep both services on loopback.

**Terminal 1**

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2**

```powershell
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [TRACE](http://127.0.0.1:5173/) and choose **Analyse media**. Check for an online indicator. The [health endpoint](http://127.0.0.1:8000/api/v1/health) can show `not_loaded` until the first inference. A healthy API alone cannot confirm that all three models are available.

## Walkthrough for the guide

1. Open [the analyser](http://127.0.0.1:5173/analyze). Select one MP4, leave **Advanced** selected, and start the analysis. Keep the tab open. Loading SIFTA can slow down the first file after two minutes of inactivity. In one laptop run the first clip took 92 seconds and the next took 26 seconds. Allow a couple of minutes per video during a live demo.
2. Read the **experimental prediction** and the **official verdict** together. Advanced combines three signals. A Likely fake prediction requires a signed margin at or above +0.05 and usable model results. The margin is a decision value, never a probability. The official verdict remains inconclusive because the cutoff needs broader validation.
3. Show the quality warnings and select a point on the frame timeline. The points are DeepfakeGuard sample scores. Gaps mean the sample could not be scored. Moving between points seeks the player locally.
4. Generate a frame heatmap explicitly. This sends a separate Standard image request to the local API. It may select a different face and leaves the video's prediction unchanged. Red means masking the region lowered the fake score. Blue means masking raised it. The 7 by 7 grid shows sensitivity and cannot identify edited pixels.
5. Export a PDF. Leave the media option unchecked for a text-only report without the source filename or images. An opt-in preview can reveal the person's face. The exported file stays on disk until you remove it.
6. Choose **New analysis** for a JPEG or PNG. Use **Generate face heatmap** to compare Original, Heatmap and Overlay. Standard mode reports raw scores and can remain inconclusive even for an extreme score.

### Repeatable local examples

These two public DFDC crops were used in earlier checks. They demonstrate the workflow and do not measure accuracy. Submit each separately. Open the sample folder in File Explorer by running this PowerShell command.

```powershell
Invoke-Item -LiteralPath "$HOME\Deepfake-Evaluation\phase15_1_video"
```

| MP4 | Known source | Expected Advanced prediction | Reference margin |
|---|---|---|---:|
| `a2927e56da20323df30e.mp4` | Original | Likely real | -0.229096 |
| `6662d45b4d18d9b7a198.mp4` | Manipulated | Likely fake | +0.058605 |

The second result is close to the +0.05 cutoff. Small changes to the input could change the prediction. Neither result establishes authenticity.

## What to say about accuracy

| Experiment | Result | What it supports |
|---|---|---|
| Phase 07, earlier DeepfakeGuard + SIFTA | 172 of 200 correct (86%), 198 scored | Held-out RTFS-10k video benchmark for the earlier system |
| Phase 12, three-model pilot at +0.05 | 27 of 36 correct (75%), 4 false alarms, 4 misses, 1 unavailable | Small mixed-source test of the Advanced decision rule |

The datasets differ. Subtracting these percentages cannot isolate the effect of the third model. Neither number gives the probability that an upload is fake. No image accuracy follows from the video tests. Audio and identity verification are outside the system's scope. GenConViT's output interpretation remains provisional.

## Reproduce the checks

Run from the project root. The first browser command uses a generated blank image and an invalid PNG. The extended run also checks the hashes of the two local MP4s and their manifest, runs both Advanced predictions and one Standard video, requests one frame explanation, and analyses one decoded still. Both runs use local services and a disposable Chrome or Edge profile. No fixture downloads are needed. Run the browser checks one at a time with the server idle.

```powershell
.\.venv\Scripts\python.exe -m pytest ml/tests backend/tests storage/phase12/test_phase12.py -q
.\.venv\Scripts\python.exe -B storage/phase15_1/check_trial.py
node --test frontend/tests/analysis.test.mjs frontend/tests/decision.test.mjs
npm.cmd --prefix frontend run build
node frontend/tests/browser-smoke.mjs
node frontend/tests/browser-smoke.mjs --public
```

The saved trial checks require this laptop's evaluation records. The extended run needs the pinned Advanced assets described in the [README](../README.md). The two fixture predictions are regression checks. No thresholds are fitted during the demo.

## If something interrupts the demo

- **Backend offline**. Check the health URL, restart the API if needed and select Retry.
- **Still processing**. Allow the CPU job to finish. Stop waiting ends monitoring only. A second submission can be rejected while the first job runs.
- **Advanced unavailable**. Check the candidate, model assets and SIFTA interpreter. Select Standard explicitly for a simpler check and identify the mode to the audience.
- **No usable face**. Show the reported reason. Try a clearer front-facing clip. A missing score is never a zero.
- **Missing frame preview**. Verify that the browser supports the MP4 codec. A failed browser preview does not establish anything about manipulation.