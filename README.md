# TRACE · Deepfake Image and Video Detection

Check a single photo or video for signs of a face swap. TRACE runs on a local CPU and needs no original file for comparison. Review crop warnings, explore individual frames and save a PDF report.

[Quick start](#quick-start) · [First-time setup](#first-time-setup) · [Reading a result](#reading-a-result) · [Evaluation](#evaluation) · [Troubleshooting](#troubleshooting) · [Demo guide](docs/phase15-4.md)

| Mode | Supported files | What runs |
| --- | --- | --- |
| **Standard** | JPEG, PNG and MP4 | DeepfakeGuard V2 scores a face crop. For video, TRACE takes the median score across usable samples of the primary face. |
| **Advanced** · Experimental | MP4 only | A trained classifier combines DeepfakeGuard V2, GenConViT-ED and SIFTA to assess individual frames and short clips. |

The website selects **Advanced** for videos and **Standard** for photos. You can switch a video to Standard before submitting it. The API defaults to Standard when you omit `engine`.

## Quick start

Open **two PowerShell terminals** in the project root. New machine? Start with [first-time setup](#first-time-setup).

**Terminal 1 · FastAPI**

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 · React and Vite**

```powershell
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

**[Open TRACE](http://127.0.0.1:5173/)** · [Go straight to the analyser](http://127.0.0.1:5173/analyze) · [Check API health](http://127.0.0.1:8000/api/v1/health)

1. Choose one image (up to 20 MiB) or MP4 (up to 200 MiB and 10 minutes).
2. Check the preview and mode, then start the analysis. Allow extra time for the first Advanced video.
3. Review the verdict and quality warnings. Select a video timestamp to inspect a frame or export the report as a PDF.

Keep both terminals open during the demo. Press `Ctrl+C` in each to stop. TRACE accepts one job at a time. Keep the API on loopback with a single worker because it has no user authentication.

## First-time setup

<details>
<summary><strong>Install dependencies and prepare Standard mode</strong></summary>

The development laptop used **Windows, Python 3.14.0, Node.js 26.0.0 and npm 11.12.1**. Check the [frontend manifest](frontend/package.json) for compatible Node.js versions. The pinned Python dependencies have yet to be verified on Python 3.11.

### 1. Install the local dependencies

Run from the project root. Python uses `.venv` and npm installs the locked packages in `frontend/node_modules`.

```powershell
if (-not (Test-Path .venv)) { py -3.14 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt -r ml/requirements.txt
npm.cmd --prefix frontend ci
```

### 2. Prepare Standard mode

Place Samson Siby's DeepfakeGuard V2 weights at `ml/weights/deepfakeguard_v2.onnx`. Use the [model card](docs/model-card.md) to check the source, non-commercial research terms and SHA-256 hash. The API never downloads weights.

```powershell
.\.venv\Scripts\python.exe -m ml.verify_model --inspect
```

For Standard mode, you can now [start both services](#quick-start). Select **Standard** manually for MP4 files if you have only installed DeepfakeGuard.

</details>

<details>
<summary><strong>Enable Advanced video analysis</strong> (optional)</summary>

Advanced needs the Standard setup plus these local research assets. Installing the Python packages alone does not supply the trained classifier.

| Required asset | Local path |
| --- | --- |
| GenConViT-ED | `ml/weights/genconvit_ed_inference.onnx` |
| SIFTA weights, handler, configuration files and YuNet | `ml/weights/sifta/` |
| Trained Phase 09 classifier | `$HOME\.deepfake-detector\phase09\candidate.json` |
| Isolated SIFTA interpreter | `storage/sifta-env/Scripts/python.exe` |

Create the separate CPU environment for SIFTA from the project root.

```powershell
if (-not (Test-Path .\storage\sifta-env)) { py -3.14 -m venv .\storage\sifta-env }
.\storage\sifta-env\Scripts\python.exe -m pip install -r ml/requirements-sifta.txt
```

Check the [SIFTA asset list](docs/sifta.md) and [classifier files](docs/phase09.md#implementation). The [web API](docs/api.md) uses a newer cutoff than the original Phase 09 command. The API loads SIFTA on demand and releases it after two idle minutes. Each upload receives a fresh analysis. If Advanced fails, choose Standard explicitly to try again.

</details>

## Reading a result

> **Why can “Likely fake” appear beside “Inconclusive”?** Advanced can make an experimental prediction while the official verdict stays inconclusive. The decision cutoff still needs broader validation. If no prediction appears, check the reported reason.

| Report section | How to read it |
| --- | --- |
| **Experimental prediction** | When the models return usable evidence, a signed margin of `+0.05` or higher gives “Likely fake”. A lower margin gives “Likely real”. The margin and model scores are uncalibrated. |
| **Frame timeline** | Each point shows a DeepfakeGuard sample score. A gap marks a skipped sample. Check the warnings for missed faces, clipped crops or sudden changes in position. |
| **Heatmap** | TRACE masks each region of a 7 × 7 grid in turn. Red means masking lowered the fake score. Blue means it raised the score. The map shows model sensitivity and cannot locate confirmed edits. |
| **PDF export** | TRACE creates the report in the browser. The default export omits the filename and images. Including a preview can reveal a person's face. |

A manually requested frame heatmap runs a separate Standard image analysis. It can select another face and leaves the video result unchanged. TRACE does not analyse audio or verify identity.

## Evaluation

| Video evaluation | Correct / total | Accuracy | Other outcomes |
| --- | ---: | ---: | --- |
| **Current Advanced pilot** · three models, mixed sources | 27 / 36 | **75%** | 4 false alarms, 4 missed swaps, 1 unscored |
| **Earlier held-out test** · DeepfakeGuard V2 and SIFTA, RTFS-10k | 172 / 200 | **86%** | 14 false alarms, 12 missed swaps, 2 unscored |

Both percentages include unscored videos in the denominator. The two studies used different clips, so the difference cannot establish what adding GenConViT-ED changed. Neither evaluation measured still-image accuracy. See the [evaluation notes](docs/phase15-4.md#what-to-say-about-accuracy).

## Troubleshooting

<details>
<summary><strong>Connection, model and media errors</strong></summary>

| Symptom | What to check |
| --- | --- |
| **Backend offline** | Open [API health](http://127.0.0.1:8000/api/v1/health). Restart FastAPI if needed, then choose **Retry**. A cold `not_loaded` status is normal before first use. |
| **Model unavailable** | Check the weights path and run `ml.verify_model --inspect` as shown above. A healthy API does not confirm that the Advanced assets are ready. |
| **No usable face** | Try a clearer, front-facing image or clip. A missing score is different from a score of zero. |
| **MP4 preview or decoding fails** | Try an H.264 MP4 supported by both the browser and OpenCV. |
| **Busy after Stop waiting** | The button stops polling. The server finishes the current analysis before accepting another one. |
| **Port or origin error** | Run `Get-NetTCPConnection -LocalPort 8000,5173 -State Listen`. Check for an existing server and match the frontend origin to the API settings. |

</details>

## Developer reference

| Directory | Responsibility |
| --- | --- |
| `frontend/` | React, TypeScript, Vite and Tailwind CSS power the upload screen, timeline and PDF export. |
| `backend/` | FastAPI validates uploads, tracks jobs and removes temporary files. |
| `ml/` | OpenCV prepares face crops. ONNX Runtime runs DeepfakeGuard and GenConViT-ED. A separate PyTorch process runs SIFTA. |

[Architecture](docs/architecture.md) · [API contract](docs/api.md) · [Runtime notes](docs/phase15-2.md) · [Agent guidelines](AGENTS.md) · [Repository](https://github.com/KiranPatil43/DeepFake-Detection-project)

<details>
<summary><strong>Configuration and privacy</strong></summary>

Both services start with local defaults. To override them, copy the corresponding `.env.example` only if the destination does not already exist.

| Optional file | Settings |
| --- | --- |
| `backend/.env` | `APP_ENV=development`, `DEVICE=cpu` and `FRONTEND_ORIGINS=http://localhost:5173,http://127.0.0.1:5173` |
| `frontend/.env.local` | `VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1` |

Restart the affected services after changes. Never put secrets in `VITE_` variables because the browser can read them.

The server deletes temporary uploads after processing, including failed jobs. It keeps up to 32 job records in memory. Completed records expire after 15 minutes. Downloaded PDFs stay on your device. Keep media, model weights, local settings and generated reports out of Git.

</details>

<details>
<summary><strong>Submit an MP4 through the API</strong> · PowerShell 7</summary>

Start FastAPI and replace the example path with a local MP4 you have permission to analyse. This example requests Advanced mode and an explanation for one sampled frame.

```powershell
$base = 'http://127.0.0.1:8000/api/v1/analyses'
$media = Get-Item -LiteralPath '.\data\samples\test.mp4'
$job = Invoke-RestMethod -Method Post -Uri "${base}?engine=ensemble&explain=true" -Form @{ file = $media }
do {
    Start-Sleep -Seconds 1
    $state = Invoke-RestMethod -Uri "$base/$($job.analysis_id)"
} while ($state.status -in @('queued', 'running'))
if ($state.status -eq 'failed') { throw $state.error }
$state.result | Select-Object verdict, reason, ensemble, explanation
```

The top-level frame scores describe DeepfakeGuard. Read `result.ensemble` for the combined prediction. GenConViT-ED's class order remains provisional and SIFTA can follow a different face.

</details>

<details>
<summary><strong>Model checks, heatmaps and labelled evaluation</strong></summary>

Use permitted samples in `data/samples/`. Run these examples from the project root after preparing the files.

```powershell
.\.venv\Scripts\python.exe -m ml.verify_model --image "data\samples\test.jpg"
.\.venv\Scripts\python.exe -m ml.verify_model --video "data\samples\test.mp4"
.\.venv\Scripts\python.exe -m ml.verify_model --image "data\samples\test.jpg" --explain --output-dir "storage\explanations"
.\.venv\Scripts\python.exe -m ml.evaluate --manifest "data\evaluation.csv"
```

Add `--json` for machine-readable output. The [manifest template](ml/evaluation_manifest.example.csv) shows the expected format. Evaluation accepts `path,label,group_id` or `file_path,label,pair_id,source_id,split`. Keep each source and pair in one split. Select thresholds on validation data only.

Standard mode uses OpenCV face detection, 18% crop padding and 224 × 224 RGB inputs. It samples roughly one frame per second, up to 24 across the clip. DeepfakeGuard returns a real-side score `p` and the fake-side score is `1 - p`. See the [model card](docs/model-card.md) for preprocessing and limitations.

</details>

<details>
<summary><strong>Tests and production build</strong></summary>

Run from the project root. The browser check needs both services running and Chrome or Edge on Windows.

```powershell
.\.venv\Scripts\python.exe -m pytest ml/tests backend/tests -q
node --test frontend/tests/analysis.test.mjs frontend/tests/decision.test.mjs
npm.cmd --prefix frontend run build
node frontend/tests/browser-smoke.mjs
```

The default browser check uses a generated blank image and an invalid upload. Add `--public` only with the two pinned demo clips and Advanced assets available. See the [demo guide](docs/phase15-4.md) for the expected results.

The optional local check `.\.venv\Scripts\python.exe -B storage/phase13/smoke.py` starts its own loopback server. It requires the local test image, pair 02 videos and Phase 12 records.

</details>

---

**Research use only.** Respect the licences of the pretrained models. Verify the source and context of any media before drawing conclusions about a person or recording.
