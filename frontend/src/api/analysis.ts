import { getApiBaseUrl } from "./health";

type Box = [number, number, number, number];
export interface Sample {
  frame_index: number;
  timestamp_seconds: number | null;
  track_id: number | null;
  fake_score: number | null;
  skip_reason: string | null;
  face_count?: number | null;
}
export interface Analysis {
  media_type: "image" | "video";
  verdict: "inconclusive" | "likely_fake" | "likely_real";
  reason: string | null;
  fake_score: number | null;
  real_score: number | null;
  face_count: number | null;
  crop_box: Box | null;
  frame_samples: Sample[];
  track_summaries: { track_id: number; is_primary: boolean }[];
  quality: { status: string; reason?: string | null; sampled_frames?: number | null;
    primary_scored_frames?: number | null; primary_coverage?: number | null;
    counts?: Record<string, number> | null; note?: string;
    warnings: { code?: string; message: string; count: number }[] } | null;
  coverage?: { sampled?: number; usable?: number; ratio?: number } | null;
  timings_ms: { total_ms?: number; preprocessing_ms?: number; inference_ms?: number; genconvit_ms?: number; sifta_ms?: number };
  warnings: string[];
  explanation: { deltas: number[][]; crop_box: Box; grid?: number;
    delta_definition?: string; original_fake_score?: number } | null;
  ensemble?: { experimental_label: string | null; margin: number | null; cutoff?: number | null;
    validated?: boolean | null; sifta_clips?: number | null; route?: string | null;
    components?: Record<string, unknown> } | null;
  [key: string]: unknown;
}
export type Phase = "Uploading" | "Queued" | "Analyzing" | "Reconnecting";

const errors: Record<string, string> = {
  model_unavailable: "The model could not load. Check the local ONNX file and restart the API.",
  analysis_busy: "Another analysis is in progress. Try again after it finishes.",
  empty_file: "The file is empty. Choose another file.",
  image_dimensions_too_large: "Resize this image to at most 8,000 pixels per side and 40 megapixels.",
  image_decode_failed: "This image could not be decoded. Try another JPEG or PNG.",
  video_open_failed: "Unable to open this video. Try an H.264 MP4.",
  video_decode_failed: "Unable to decode the video. Try an H.264 MP4.",
  video_too_long: "Choose a clip up to 10 minutes long.",
  unsupported_format: "File contents must match the JPEG, PNG or MP4 extension.",
  file_too_large: "Choose an image up to 20 MiB or a video up to 200 MiB.",
  analysis_not_found: "This result expired. Run the analysis again.",
  sifta_timeout: "The Advanced video model timed out. Try a shorter video or choose Standard.",
  sifta_worker_failed: "The Advanced video worker stopped. Retry the analysis or choose Standard.",
  sifta_load_failed: "The Advanced video model could not load. Check its local files or choose Standard.",
  sifta_environment_missing: "The Advanced video environment is missing. Select Standard or restore the local environment.",
};

export function validateFile(file: File): string | null {
  if (!/\.(jpe?g|png|mp4)$/i.test(file.name)) return errors.unsupported_format;
  if (!file.size) return errors.empty_file;
  return file.size > (/\.mp4$/i.test(file.name) ? 200 : 20) * 1048576 ? errors.file_too_large : null;
}

async function request(path: string, signal: AbortSignal, body?: FormData) {
  const response = await fetch(getApiBaseUrl() + path, {
    signal, method: body ? "POST" : "GET", body, cache: "no-store",
  });
  const data = await response.json();
  if (!response.ok || data?.status === "failed") {
    throw new Error(errors[data?.error ?? data?.detail] ?? "Analysis failed. Check the file and local service, then retry.");
  }
  return data;
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const stop = () => {
      window.clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", stop);
      resolve();
    }, ms);
    signal.addEventListener("abort", stop, { once: true });
  });
}

export type Engine = "baseline" | "ensemble";
export async function analyze(file: File, explain: boolean, onPhase: (phase: Phase) => void,
                              controller: AbortController, engine: Engine = "baseline"): Promise<Analysis> {
  const body = new FormData();
  body.append("file", file);
  // A caller abort means "Stop waiting". Keep deadline errors visible to the caller.
  const deadline = new AbortController();
  const signal = AbortSignal.any([controller.signal, deadline.signal]);
  const timer = window.setTimeout(() => deadline.abort(), engine === "ensemble" ? 900000 : 300000);
  const invalid = "Unexpected response from the local analysis service.";
  try {
    onPhase("Uploading");
    const job = await request(`/analyses?engine=${engine}` + (explain ? "&explain=true" : ""), signal, body);
    if (job?.status !== "queued" || typeof job.analysis_id !== "string") throw new Error(invalid);
    onPhase("Queued");
    let interruptions = 0;
    const path = "/analyses/" + encodeURIComponent(job.analysis_id);
    while (true) {
      await pause(interruptions ? 500 * 2 ** interruptions : 450, signal);
      let state;
      try {
        state = await request(path, signal);
      } catch (err) {
        // Only retry transient reads of this same job. Never retry an upload.
        if (signal.aborted || !(err instanceof TypeError)) throw err;
        if (++interruptions > 3) {
          throw new Error("Lost contact with the local service. The analysis may still be running.");
        }
        onPhase("Reconnecting");
        continue;
      }
      interruptions = 0;
      signal.throwIfAborted();
      if (state?.analysis_id !== job.analysis_id) throw new Error(invalid);
      if (state.status === "completed") {
        const r = state.result;
        if (r?.processing_status !== "completed" ||
            r.media_type !== (/\.mp4$/i.test(file.name) ? "video" : "image") ||
            !["inconclusive", "likely_real", "likely_fake"].includes(r.verdict) ||
            ![r.real_score, r.fake_score].every(s => s === null || (Number.isFinite(s) && s >= 0 && s <= 1)) ||
            !Array.isArray(r.warnings) || !Array.isArray(r.frame_samples) ||
            !Array.isArray(r.track_summaries) || !r.timings_ms) throw new Error(invalid);
        return r;
      }
      if (state.status === "running") onPhase("Analyzing");
      else if (state.status === "queued") onPhase("Queued");
      else throw new Error(invalid);
    }
  } catch (err) {
    if (controller.signal.aborted) throw new Error("Stopped waiting for the analysis.");
    if (deadline.signal.aborted) throw new Error("Timed out waiting for the result. The server may still be processing this file.");
    if (err instanceof TypeError) throw new Error("Could not reach the local service. Check the connection and retry.");
    if (err instanceof SyntaxError) throw new Error(invalid);
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}
