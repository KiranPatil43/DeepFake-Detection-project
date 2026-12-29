# Local API v1

Run a single Uvicorn worker. The default base URL is
`http://127.0.0.1:8000/api/v1`. Browser GET and POST are limited to the
configured frontend origins. Do not expose this research demo publicly.

## GET /health

HTTP 200 with four fields: status ("ok"), api_version ("v1"), device
("cpu") and model_status ("not_loaded" or "loaded"). The health check
does not initialize inference. POST prepares the CPU session on demand.

## POST /analyses

Submit one multipart/form-data field named `file`, with matching extension
and file signature. Include Content-Length. JPEG/PNG up to 20 MiB,
8,000 pixels per side and 40 megapixels. MP4 up to 200 MiB and 10 minutes
when duration can be determined. Add `?explain=true` to obtain the
image occlusion grid in memory. This increases processing time.

HTTP 202 example: `{"analysis_id":"<id>","status":"queued"}`.
One job at a time. Errors include 400 missing/extra/empty input,
403 unlisted browser origin, 411 missing length, 413 byte limit,
415 unsupported extension/signature, 429 busy and 503 model or storage
unavailable. Dimension, duration and decode errors can appear after queueing.

## GET /analyses/{analysis_id}

Poll until completed or failed. Unknown, expired or evicted IDs return 404.
HTTP 200 has analysis_id, status (queued/running/completed/failed), result
and error. Result is null until completed. Failures have an error code.
Completed results include media_type, processing_status, verdict, reason,
real_score, fake_score, model, decision_policy, warnings, limitations,
timings_ms, face_count, selected_bbox, crop_box, explanation, quality,
frame_samples, track_summaries, coverage and ranked_timestamps.

A completed inconclusive result can have null scores (no usable face)
or raw scores. No threshold is validated. Do not interpret scores as
calibrated confidence or proof. Track summaries identify the primary
track. Timestamps are in seconds and may be null. An optional image
explanation contains a 7x7 matrix of signed score changes under masking.
It is an influence visualization, never evidence of specific edited pixels.

The worker removes the temporary upload on success or failure. At most 32
job records live in process memory. Completed records expire after 15 min
and are pruned on access or submission. Restarting clears the store.
Results have Cache-Control: no-store. There is no permanent upload history.

## Phase 13 single-video ensemble

With no engine parameter, the existing image and video requests keep their
DeepfakeGuard behaviour. For one MP4, submit the same multipart file to
`POST /api/v1/analyses?engine=ensemble&explain=true`. Poll the normal job URL.
No reference file or label is needed. Use the baseline for JPEG and PNG.
An ensemble request for an image returns 400 `ensemble_requires_video`.
An unknown engine returns 422. The explain flag defaults to false.

Only ensemble jobs add `result.ensemble`. The main verdict stays
`inconclusive`. A completed job may have a null prediction. Display the
reason and avoid substituting REAL when the prediction is absent.

| Field under result.ensemble | Meaning |
|---|---|
| version, validated | phase12 and false |
| experimental_label | REAL, FAKE, or null when evidence is insufficient |
| margin, cutoff | Uncalibrated decision value or null, and a fixed video cutoff of +0.05. Equality selects FAKE. |
| route, retry_reason | haar or yunet, and the original reason for retry. Route may be null before detection. |
| haar_primary_coverage | Initial primary track fraction when available |
| primary_frames, sifta_clips | Counts when available. An ensemble prediction requires four SIFTA clips. |
| components | deepfakeguard, genconvit_ed and sifta raw signals. Values may be null. GenConViT class order is provisional. |

Keep the margin separate from confidence percentages. Top-level real_score,
fake_score, track summaries and frame scores describe DeepfakeGuard alone.
SIFTA can use a different face. Audio and identity verification are outside scope.
Treat either experimental label as an indication requiring human review.

With explain=true on a scored ensemble video, explanation contains the
DeepfakeGuard occlusion grid for the highest fake-scoring sampled frame on
the primary track. Use frame_index, timestamp_seconds, track_id and crop_box
to associate the grid with that frame. Timestamps can be null. Target is
deepfakeguard_frame_fake_score. The map describes one model on one frame.
A positive cell means masking it reduced that frame's fake score. No image
or overlay is saved. A missing explanation can coexist with a prediction.

The health endpoint only describes the baseline model. Missing ensemble
assets or a worker failure return a failed job with a reason code. No
baseline-only result is presented as an ensemble decision. Polling an
existing job avoids executing inference again.