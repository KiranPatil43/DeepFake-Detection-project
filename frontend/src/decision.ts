import type { Analysis, Engine } from "./api/analysis";

const reasons = new Map([
  ["no_usable_face", "No usable face was found. Try a well-lit, front-facing photo."],
  ["no_usable_face_samples", "No usable face was found in the sampled frames. Try a clearer clip."],
  ["insufficient_coverage", "Too few sampled frames showed the same face clearly. Try a steadier clip."],
  ["insufficient_primary_support", "The second face detector also found too few consistent frames."],
  ["ambiguous_tracking", "The detector could not follow one face reliably. Try a clip with one visible face."],
  ["below_configured_decision_threshold", "The scores did not meet the configured decision thresholds."],
]);

type ResultSummary = {
  tone: "fake" | "real" | "uncertain" | "error";
  title: string;
  experimental: boolean;
  official: string;
  explanation: string;
};

function uncertain(explanation: string): ResultSummary {
  return { tone: "uncertain", title: "Inconclusive", official: "Inconclusive", experimental: false, explanation };
}

function validScore(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

// One presentation policy for the dashboard and PDF. Only the server assigns a label.
export function summarizeDecision(r: Analysis, engine: Engine): ResultSummary {
  if (r.processing_status === "failed") {
    return { tone: "error", title: "Analysis failed", official: "Unavailable", experimental: false,
      explanation: "Check the file and local service, then try again." };
  }
  const missing = () => uncertain("The analysis returned incomplete or inconsistent evidence. Try again.");
  if (r.processing_status !== "completed" || !["image", "video"].includes(r.media_type)) return missing();
  const reason = reasons.get(r.reason ?? "");
  if (reason) return uncertain(reason);
  if (engine === "baseline") {
    if (r.ensemble) return missing();
    if (r.verdict === "inconclusive") {
      if (r.reason !== "threshold_not_validated" || !validScore(r.fake_score)) return missing();
      return uncertain(r.media_type === "image"
        ? "The face was scored, but a reliable decision threshold for standalone photos has not been established."
        : "Standard mode scored the sampled faces. Its video threshold is unvalidated. Advanced mode can provide an experimental prediction.");
    }
    if (!validScore(r.fake_score) || !validScore(r.real_score)) return missing();
    if (r.verdict !== "likely_real" && r.verdict !== "likely_fake") return missing();
    const fake = r.verdict === "likely_fake";
    const configured = fake ? "fake_score_above_configured_threshold" : "real_score_above_configured_threshold";
    if (r.reason && r.reason !== configured) return missing();
    const title = fake ? "Likely fake" : "Likely real";
    return { title, official: title, experimental: false, tone: fake ? "fake" : "real",
      explanation: r.reason === configured
        ? "This decision uses a manually configured, unvalidated threshold. Verify the source."
        : "Verify the source before relying on this result." };
  }
  const e = r.ensemble;
  if (r.media_type !== "video" || r.verdict !== "inconclusive" || r.reason !== "threshold_not_validated" ||
      !e || e.sifta_clips !== 4 || !Number.isFinite(e.margin) || !Number.isFinite(e.cutoff) ||
      !["deepfakeguard", "genconvit_ed", "sifta"].every(key => validScore(e.components?.[key]))) return missing();
  if (e.experimental_label !== "FAKE" && e.experimental_label !== "REAL") return missing();
  const fake = e.experimental_label === "FAKE";
  if (typeof e.margin !== "number" || typeof e.cutoff !== "number" ||
      fake !== (e.margin >= e.cutoff)) return missing();
  return {
    title: fake ? "Likely fake" : "Likely real",
    tone: fake ? "fake" : "real",
    official: "Inconclusive",
    experimental: true,
    explanation: fake
      ? "The video model flagged a possible face swap. Check the original source before drawing conclusions."
      : "The video model found no strong face-swap signal. It can miss edits and cannot confirm authenticity.",
  };
}