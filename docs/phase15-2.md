# Phase 15.2 | Advanced analysis runtime

Advanced MP4 uploads continue to use the three original components and the
experimental +0.05 cutoff. Standard uploads and the one-shot research scripts
keep their existing paths. This change concerns latency and reliability only.

## Lifecycle

One FastAPI instance owns one lazy SIFTA subprocess in the isolated CPU
environment. The API accepts a single analysis at a time. The subprocess
reuses the model, checks pinned assets again for each new job, validates
the video, and extracts features independently. Each pipe request has a
unique ID. No media, predictions or feature arrays are cached for reuse.
The existing bounded in-memory job store still holds reports for polling.

The worker is released after 120 seconds idle or on application shutdown.
This trades RAM during that interval for less setup on nearby uploads.
Broken pipes, invalid replies and timeouts discard the worker. A later upload
starts a new process. Advanced failures never switch to Standard automatically.
The worker deadline is 600 seconds per call.

## Waiting in the browser

Advanced waits up to 15 minutes for upload and processing combined. Standard
waits up to five. A deadline surfaces an error. Stop waiting only stops the
browser. Neither action cancels processing on the server. Temporary network
errors during polling trigger up to three further GETs after 1, 2 and 4
seconds for the same job ID. Uploads never retry automatically.

## Verification

Run from the project root with the project interpreter.

- `python -m pytest ml/tests backend/tests storage/phase12/test_phase12.py -q` includes the local evaluation integrity checks, which require the original frozen files.
- In frontend run `node --test tests/analysis.test.mjs tests/decision.test.mjs` and `npm run build`.
- The local `storage/phase15_2/bench.py after` needs the original local baseline and Phase 15.1 public test files. It submits A, B and A using FastAPI TestClient and checks every returned result field except timings against the earlier run. TestClient includes processing but excludes browser and real network latency.

## Observed API timings

The local comparison used two public DFDC test videos from Phase 15.1.
The earlier code received A then B. The final API received A then B then A.
Times include synchronous processing in TestClient, rounded to 0.1 seconds.

| Video | Earlier API | First call with cold worker | Call with loaded worker |
|---|---:|---:|---:|
| A | 48.8 s | 59.2 s | 28.7 s |
| B | 57.2 s | No cold measurement | 27.1 s |

The cold start for A was slower. Across the first two requests including
startup, elapsed time went from 106.0 to 86.3 seconds. All three results
matched their earlier reference exactly after omitting timings. This
includes frame samples, component scores, margins, warnings and verdicts.

Timing varies with CPU load, video content and model startup. Two clips
can check response consistency for those examples only. They cannot measure
accuracy or guarantee performance on other uploads.