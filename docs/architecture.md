# Architecture

The React/Vite frontend calls FastAPI over localhost. The browser previews
the selected file using an object URL. The configured API receives one file
and returns a job ID. No reference media or label is required.

## Local integration through Phase 15

- `frontend/src/App.tsx` checks the health contract, supports retry and
  mounts Workspace. `frontend/src/api/` handles requests and polling.
  Preview and Report04 render model outputs, sample times and warnings.
  The UI requests Advanced by default for MP4 and Standard for images.
  The API still defaults to Standard when no engine is supplied.
- `backend/app/api/analyses.py` validates multipart uploads and assigns
  random file paths under the system temp folder, outside the repository.
- `backend/app/services/analysis.py` owns a bounded in-memory job store.
  A single Uvicorn worker admits one analysis at a time. CPU work runs
  in a thread while the event loop handles health and progress requests.
  See `docs/api.md` for limits and cleanup.
- Use loopback and the default local Vite and API origins. The service
  has no user accounts. Do not expose this single-user demo to a network.
- Standard uses DeepfakeGuard. Advanced combines DeepfakeGuard, GenConViT-ED
  and SIFTA. The API can return a separate experimental video label. The
  dashboard and PDF share decision.ts and keep the official verdict visible.
- The browser creates PDFs locally. Including imagery is opt-in. Frame
  heatmaps use a separate Standard image request and leave the video result
  intact. See [the demo guide](phase15-4.md) for operational checks.

## Original repository map (Part 01)

```text
AGENTS.md                  Shared rules for every coding agent
README.md                  Setup, run, tests, troubleshooting
.gitignore                 Excludes private and generated assets
docs/
  architecture.md          This file: boundaries and decisions
  api.md                   Current and planned HTTP contracts
backend/
  __init__.py
  requirements.txt         Direct runtime dependencies (pinned)
  requirements-dev.txt     Runtime include + test dependencies (pinned)
  .env.example
  app/
    __init__.py
    main.py                App setup and allowed browser origins
    config.py              Validated environment settings
    api/
      __init__.py
      health.py            GET /api/v1/health
  tests/
    test_health.py         Contract, origin, and config tests
frontend/
  .env.example
  package.json             Scripts and dependencies (pinned)
  package-lock.json        Reproducible npm install
  index.html
  vite.config.ts
  tsconfig.json            Project references
  tsconfig.app.json        Strict TypeScript for src/
  tsconfig.node.json       TypeScript for vite.config.ts
  src/
    main.tsx               Entry point
    App.tsx                Diagnostics view and Retry button
    index.css              Page styling (no external assets)
    vite-env.d.ts          Vite client types
    api/
      health.ts            Typed request and response validation
```

## Part 02 — ML engine (implemented)

`ml/` now exists and is independent of FastAPI and React: it imports
neither. The API calls it through `backend/app/services/`. Public entry points:
`from ml import analyze_image, analyze_video, inspect_model`, each
returning a typed `AnalysisResult` (`.to_dict()` / `.to_json()`), with
verdict vocabulary `likely_real` / `likely_fake` / `inconclusive` matching
`docs/api.md`. No HTTP routes were added in Part 02; the health endpoint
and frontend are unchanged.

- `ml/config.py` — paths resolved from the repo root, limits, sampling,
  and the (unvalidated, default-off) decision thresholds.
- `ml/assets.py` — label consistency and weights-file validation + SHA-256.
- `ml/face.py` — replaceable detector (OpenCV Haar baseline), largest-face
  selection, 18% margin crop, 224×224 RGB float32 0–255 NHWC preprocessing.
- `ml/model.py` — one reusable CPU ONNX session per process, tensor
  contract verification, score direction (`real = p`, `fake = 1 - p`),
  decision policy kept separate from inference.
- `ml/image.py` / `ml/video.py` — image analysis and sampled video
  analysis with approximate face tracks, per-track median aggregation,
  coverage reporting, and ranked timestamps. No usable face means
  inconclusive with null scores; the whole image is never classified.
- `ml/explain.py` — occlusion-sensitivity maps (not Grad-CAM; deferred,
  see `docs/model-card.md`), saved only on explicit request.
- `ml/evaluate.py` — local CSV-manifest evaluation, fake as positive
  class, group aggregation so frames from one video count once.
- `ml/verify_model.py` — the single CLI (`--inspect`, `--image`,
  `--video`, `--explain`, `--json`).

Weights live in `ml/weights/` and are ignored by Git (labels JSON is
tracked). Samples, frames, crops, and outputs stay in ignored `data/` /
`storage/` paths. Model provenance, licence, and limitations:
`docs/model-card.md`.

## Phase 13 experimental video integration

The analyses router accepts an explicit ensemble engine for MP4. The
single-job service runs ml/ensemble.py in a worker thread. Per-request
detector instances share a crop collector for DeepfakeGuard and GenConViT.
Haar gets the first pass. Only no_usable_face_samples and insufficient_coverage
trigger a full YuNet retry. A retry needs at least three primary frames and
40% primary coverage in addition to the standard tracking checks.

The Phase 09 model combines the visual features and component scores. The
isolated CPU SIFTA worker uses the existing local interpreter and a pipe.
The final label uses the Phase 12 cutoff, overriding Phase 09's zero cutoff.
Experimental uploads need no evaluation datasets. Model files and the
research environments remain local. No frontend changes are required for
the default API. See docs/api.md for opting into the ensemble.

In the 36-clip Phase 12 pilot, 27 predictions were correct, 8 were wrong
and 1 was unavailable. This is a small evaluation across familiar datasets.
It does not establish accuracy for arbitrary uploads or still images.