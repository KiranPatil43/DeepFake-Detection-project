import { useEffect, useRef, useState, type RefObject } from "react";
import { analyze, type Analysis, type Engine } from "./api/analysis";
import type { FrameSnapshot } from "./Preview";
import { buildPdf, fmt, full, renderPreviewJpeg, secs } from "./pdf";
import { summarizeDecision } from "./decision";
import { ShieldQuestion, ScanFace, TriangleAlert } from "lucide-react";
import { createPortal } from "react-dom";
import { Timeline } from "./Timeline";
import { Download, Activity, Layers, Clock3 } from "lucide-react";
import "./dashboard.css";

type Props = {
  result: Analysis; engine: Engine; file: File;
  video: RefObject<HTMLVideoElement | null>;
  snapshot: FrameSnapshot | null; stage: "media" | "frame";
  onStage: (s: "media" | "frame") => void;
  onSnapshot: (s: FrameSnapshot | null) => void;
  tools?: HTMLDivElement | null;
  videoTime: number;
};

export function Report04({ tools, result, engine, file, video, snapshot, stage, onStage, onSnapshot, videoTime }: Props) {
  const [selected, setSelected] = useState<number | null>(null);
  const [seekState, setSeekState] = useState<"idle" | "seeking" | "ready" | "unavailable">("idle");
  const [seekNote, setSeekNote] = useState("");
  const [detached, setDetached] = useState(false);
  const [busy, setBusy] = useState(false);
  const [frameError, setFrameError] = useState("");
  const [includeMedia, setIncludeMedia] = useState(false);
  const [pdfError, setPdfError] = useState("");
  const [pdfBusy, setPdfBusy] = useState(false);
  const token = useRef(0);
  const active = useRef<AbortController | null>(null);
  const fileKey = `${file.name}:${file.size}:${file.lastModified}`;
  useEffect(() => { // reset per new file/result
    token.current++; active.current?.abort(); active.current = null;
    setSelected(null); setSeekState("idle"); setSeekNote(""); setDetached(false);
    setBusy(false); setFrameError(""); setIncludeMedia(false); setPdfError("");
  }, [fileKey, result]);
  useEffect(() => () => { token.current++; active.current?.abort(); }, []);

  const ens = result.ensemble ?? null;
  const comp = (ens?.components ?? {}) as Record<string, unknown>;
  const label = ens?.experimental_label ?? null;
  const decision = summarizeDecision(result, engine);
  const Icon = decision.tone === "real" ? ScanFace : decision.tone === "fake" ? TriangleAlert : ShieldQuestion;
  const samples = result.frame_samples ?? [];
  const sel = selected !== null ? samples[selected] : undefined;

  // Manual scrub/playback detaches the selected-sample label.
  useEffect(() => {
    if (sel?.timestamp_seconds != null && seekState === "ready" &&
        Math.abs(videoTime - sel.timestamp_seconds) > 0.1) setDetached(true);
  }, [videoTime, sel, seekState]);

  async function select(i: number) {
    const s = samples[i]; if (!s || busy || active.current) return;
    const my = ++token.current;
    setSelected(i); setDetached(false); setFrameError("");
    if (s.timestamp_seconds === null || !Number.isFinite(s.timestamp_seconds)) {
      setSeekState("unavailable");
      setSeekNote("Seek unavailable: this sample has no returned timestamp, and none is invented from an assumed frame rate.");
      return;
    }
    const player = video.current;
    if (!player) { setSeekState("unavailable"); setSeekNote("Seek unavailable: no playable preview."); return; }
    onStage("media");
    setSeekState("seeking"); setSeekNote("");
    try {
      player.pause();
      if (player.readyState < 1) await new Promise<void>((res, rej) => {
        const t = setTimeout(() => rej(new Error("metadata timeout")), 8000);
        player.addEventListener("loadedmetadata", () => { clearTimeout(t); res(); }, { once: true });
      });
      if (token.current !== my) return;
      const dur = player.duration;
      const target = Number.isFinite(dur) && dur > 0 && s.timestamp_seconds > dur
        ? Math.max(0, dur - 0.01) : Math.max(0, s.timestamp_seconds);
      if (Math.abs(player.currentTime - target) > 0.01) {
        await new Promise<void>((res, rej) => {
          const t = setTimeout(() => rej(new Error("seek timeout")), 8000);
          player.addEventListener("seeked", () => { clearTimeout(t); res(); }, { once: true });
          player.currentTime = target;
        });
      }
      if (token.current !== my) return;
      // Wait for a decoded frame where supported, with a timed fallback.
      const rvfc = (player as HTMLVideoElement & {
        requestVideoFrameCallback?: (cb: () => void) => number }).requestVideoFrameCallback;
      if (rvfc) await Promise.race([
        new Promise<void>(res => rvfc.call(player, () => res())),
        new Promise<void>(res => setTimeout(res, 800)),
      ]);
      if (token.current !== my) return;
      setSeekState("ready");
      setSeekNote(Math.abs(target - s.timestamp_seconds) > 0.005
        ? `Seeked to ${target.toFixed(2)} s (clamped to the playable range).`
        : `Showing the frame at ${target.toFixed(2)} s.`);
    } catch {
      if (token.current !== my) return;
      setSeekState("unavailable");
      setSeekNote("Seek could not be completed in this browser. Sample details remain available.");
    }
  }

  async function generateHeatmap() {
    const player = video.current;
    if (busy || active.current) return;
    if (!player) {
      setFrameError("A playable video preview is required. Try an H.264 MP4.");
      return;
    }
    if (player.readyState < 2 || player.seeking || !player.videoWidth) {
      setFrameError("Wait for the frame to finish loading, then try again."); return;
    }
    const my = ++token.current;
    const controller = new AbortController(); active.current = controller;
    setBusy(true); setFrameError("");
    const time = player.currentTime;
    try {
      player.pause();
      const canvas = document.createElement("canvas");
      canvas.width = player.videoWidth; canvas.height = player.videoHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Unable to capture this frame in your browser.");
      ctx.drawImage(player, 0, 0);
      const blob = await new Promise<Blob | null>(r => canvas.toBlob(r, "image/png"));
      if (token.current !== my) return;
      if (!blob || blob.size > 20 * 1048576)
        throw new Error("Cannot capture this frame within the 20 MiB image limit.");
      const still = new File([blob], "frame.png", { type: "image/png" });
      const r = await analyze(still, true, () => {}, controller, "baseline");
      if (token.current !== my) return; // stale: a newer selection/file wins
      if (!r.explanation?.deltas?.length || !r.crop_box)
        throw new Error(r.crop_box ? "Heatmap unavailable. Try another frame."
          : "No usable face in this frame. Select a sample with a clear face and try again.");
      onSnapshot({ url: URL.createObjectURL(still), time, result: r });
      onStage("frame");
      tools?.parentElement?.scrollIntoView({block:"nearest"});
    } catch (e) {
      if (token.current === my)
        setFrameError(e instanceof Error ? e.message : "Cannot analyze this frame.");
    } finally {
      if (active.current === controller) active.current = null;
      if (token.current === my) setBusy(false);
    }
  }

  async function downloadPdf() {
    if (pdfBusy) return;
    setPdfBusy(true); setPdfError("");
    try {
      let image = null;
      if (includeMedia) {
        if (result.media_type === "image") {
          const bmp = await createImageBitmap(file);
          const rendered = await renderPreviewJpeg(bmp, bmp.width, bmp.height,
            result.explanation?.crop_box, result.explanation?.deltas);
          image = { ...rendered, caption: rendered.heatmap
            ? "Uploaded image with occlusion heatmap overlay. Red: masking reduced the fake score. Blue: masking increased it. The map shows model sensitivity and cannot locate confirmed edits."
            : "Uploaded image. No matching completed heatmap was available to include." };
        } else if (stage === "frame" && snapshot) {
          const img = new Image(); img.src = snapshot.url; await img.decode();
          const rendered = await renderPreviewJpeg(img, img.naturalWidth, img.naturalHeight,
            snapshot.result.explanation?.crop_box, snapshot.result.explanation?.deltas);
          image = { ...rendered, caption: `Captured frame at ${snapshot.time.toFixed(2)} s with occlusion heatmap overlay from its separate Standard image analysis. Red: masking reduced the fake score. Blue: masking increased it.` };
        } else if (video.current?.videoWidth) {
          const p = video.current;
          const rendered = await renderPreviewJpeg(p, p.videoWidth, p.videoHeight, null, null);
          image = { ...rendered, caption: `Current video frame at ${p.currentTime.toFixed(2)} s. No heatmap is included because no matching completed frame explanation is shown; generate one first if you want it included.` };
        } else throw new Error("No current preview is available to include. Untick the media option or load the preview first.");
      }
      const blob = buildPdf(result, engine, image);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const d = new Date(); const pad = (n: number) => String(n).padStart(2, "0");
      a.href = url;
      a.download = `TRACE-report-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}.pdf`;
      a.click(); setTimeout(() => URL.revokeObjectURL(url), 4000);
    } catch (e) {
      setPdfError(e instanceof Error ? e.message : "PDF export failed. Try again.");
    } finally { setPdfBusy(false); }
  }

  const q = result.quality;
  const timeline = result.media_type === "video" && samples.length > 0 ? <div className="frame-inspector">
      <Timeline time={videoTime} selected={selected} samples={samples} busy={busy}
        choose={index=>void select(index)} />
      <div className="tl-detail" aria-live="polite">
        {sel ? <p className="note">Sample {(selected ?? 0) + 1} of {samples.length} · source frame {sel.frame_index}
          {sel.timestamp_seconds !== null ? ` · ${sel.timestamp_seconds.toFixed(2)} s` : " · timestamp unavailable"}
          {` · track ${sel.track_id ?? "unavailable"}`}
          {sel.fake_score !== null ? ` · DeepfakeGuard score ${fmt(sel.fake_score)}`
            : ` · skipped${sel.skip_reason ? `: ${sel.skip_reason.replaceAll("_", " ")}` : ""} (no score, not zero)`}
          {seekNote && !detached ? ` · ${seekNote}` : ""}
          {detached ? ` · Player is now at ${videoTime.toFixed(2)} s, away from the selected sample.` : ""}
        </p> : <p className="note">Select a sample to seek. The bars show raw scores in sample order. A skipped frame has no score.</p>}
      </div>
      <div>
        <button type="button" className="heat-action" hidden={stage === "frame"} disabled={stage === "frame" || busy || seekState === "seeking"}
          onClick={() => void generateHeatmap()}>
          {busy ? "Generating frame heatmap…" : "Generate frame heatmap"}</button>
        <p className="note" hidden={stage === "frame"}>Runs a separate Standard check on the current frame. The video prediction stays unchanged.</p>
        {frameError && <p className="error" role="alert">{frameError}</p>}
      </div>
    </div> : null;
  const rows: { name: string; note?: string; score: unknown; time: unknown; timeLabel: string }[] = [
    { name: "DeepfakeGuard V2", score: comp.deepfakeguard ?? result.fake_score,
      time: result.timings_ms?.inference_ms, timeLabel: "DeepfakeGuard inference" },
    ...(engine === "ensemble" ? [
      { name: "GenConViT-ED", note: "Provisional output interpretation (score_0 treated as fake-side).",
        score: comp.genconvit_ed, time: result.timings_ms?.genconvit_ms, timeLabel: "GenConViT-ED" },
      { name: "SIFTA", note: typeof ens?.sifta_clips === "number" ? `${ens.sifta_clips} clips analysed.` : undefined,
        score: comp.sifta, time: result.timings_ms?.sifta_ms, timeLabel: "SIFTA" },
    ] : []),
  ];

  return <div className="report04">
    <p className="overline">Analysis report · {result.media_type} · Requested mode: {
      engine === "ensemble" ? "Advanced · Experimental" : "Standard"}</p>
    <section className="verdict-box" data-tone={decision.tone} aria-label="Analysis outcome" role="status" aria-atomic="true">
      <p className="decision-kind">{decision.experimental ? "Experimental prediction" : "Official verdict"}</p>
      <h2 tabIndex={-1}><Icon aria-hidden="true" size={28}/>{decision.title}</h2>
      <p>{decision.explanation}</p>
      {decision.experimental && <>
        <div className="decision-official"><strong>Official verdict: {decision.official}</strong>
          <p>The video decision threshold still needs validation.</p>
        </div>
        <p className="note">Signed margin {fmt(ens?.margin)} · Cutoff {fmt(ens?.cutoff)}</p>
      </>}
    </section>
    <div className="readouts">
      <div><span>Processing time</span><b>{secs(result.timings_ms?.total_ms)}</b></div>
      {result.media_type === "video" ? <div><span>Primary coverage</span>
        <b>{q?.status === "assessed" && q.primary_coverage != null ? (q.primary_coverage*100).toFixed(1)+"%" : "Unavailable"}</b>
      </div> : <div><span>Face boxes</span><b>{result.face_count ?? "Unavailable"}</b></div>}
    </div>
    <h3><Layers size={17} aria-hidden/> Model signals</h3>
    <table className="model-table">
      <thead><tr><th scope="col">Model</th><th scope="col" className="num">Raw score</th>
        <th scope="col" className="num">Time</th></tr></thead>
      <tbody>{rows.map(r => <tr key={r.name}>
        <td data-label="Model"><strong>{r.name}</strong>
          {r.note && <span className="model-note">{r.note}</span>}</td>
        <td data-label="Raw score" className="num">{fmt(r.score)}</td>
        <td data-label="Time" className="num" title={r.timeLabel}>{secs(r.time)}</td>
      </tr>)}</tbody>
    </table>
    <p className="note">Each model uses its own scale. Raw scores cannot be read as confidence percentages or counted as votes.</p>

    {tools && timeline ? createPortal(timeline, tools) : timeline}

    {result.media_type === "image" && result.explanation && <>
      <h3>Reading the heatmap</h3>
      <p className="note">Use Original / Heatmap / Overlay and the opacity slider on the
        media stage. This map shows how covering parts of the face changed
        DeepfakeGuard's score. It cannot identify which pixels were edited.</p>
    </>}

    <h3><Activity size={17} aria-hidden/> Detection quality</h3>
    {q ? <div>
      <p className="note">Status: {q.status.replaceAll("_", " ")}
        {q.primary_coverage != null ? ` · Primary coverage ${(q.primary_coverage * 100).toFixed(1)}%` : ""}
        {q.sampled_frames != null ? ` · Sampled ${q.sampled_frames}` : ""}
        {q.primary_scored_frames != null ? ` · Primary scored ${q.primary_scored_frames}` : ""}</p>
      {q.counts && Object.entries(q.counts).filter(([, v]) => v > 0).length > 0 &&
        <ul>{Object.entries(q.counts).filter(([, v]) => v > 0)
          .map(([k, v]) => <li key={k}>{k.replaceAll("_", " ")}: {v}</li>)}</ul>}
      {q.warnings?.length ? <ul>{q.warnings.map((w, i) =>
        <li key={i}>{w.message} ({w.count})</li>)}</ul>
        : q.status !== "assessed" ? <p className="note">The detector could not assess tracking quality.</p> : <p className="note">No quality warnings were reported. A clean warning list
            cannot guarantee correct tracking.</p>}
    </div> : <p className="note">Quality: not assessed for this media type.</p>}
    <p className="note">{result.media_type === "video" ? "Most face boxes in a sampled frame" : "Face boxes"} · {result.face_count ?? "Unavailable"}.
      A detector can return multiple boxes for one person.</p>
    {result.warnings.length > 0 && <ul>{result.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>}

    <details className="tech"><summary><Clock3 size={15} aria-hidden/> Processing details</summary>
    <dl className="kv">
      <div><dt>Total (as returned)</dt><dd>{secs(result.timings_ms?.total_ms)}</dd></div>
      <div><dt>Preprocessing</dt><dd>{secs(result.timings_ms?.preprocessing_ms)}</dd></div>
      <div><dt>DeepfakeGuard inference</dt><dd>{secs(result.timings_ms?.inference_ms)}</dd></div>
      {engine === "ensemble" && <>
        <div><dt>GenConViT-ED</dt><dd>{secs(result.timings_ms?.genconvit_ms)}</dd></div>
        <div><dt>SIFTA</dt><dd>{secs(result.timings_ms?.sifta_ms)}</dd></div>
      </>}
    </dl>
    </details>
    <details className="tech"><summary>Technical details</summary>
      <dl className="kv">
        <div><dt>Reason code</dt><dd>{result.reason ?? "Unavailable"}</dd></div>
        {engine === "ensemble" && <>
          <div><dt>Signed margin (full precision)</dt><dd>{full(ens?.margin)}</dd></div>
          <div><dt>Cutoff (full precision)</dt><dd>{full(ens?.cutoff)}</dd></div>
          <div><dt>Experimental label (as returned)</dt><dd>{label ?? "Unavailable"}</dd></div>
        </>}
        <div><dt>DeepfakeGuard fake score (full precision)</dt><dd>{full(result.fake_score)}</dd></div>
      </dl>
    </details>

    <div className="pdf-row">
      <h3><Download size={17} aria-hidden/> Export report</h3>
      <label><input type="checkbox" checked={includeMedia}
        onChange={e => setIncludeMedia(e.target.checked)} />
        <span>Include media preview and available heatmap
          <span className="model-note">Privacy reminder: the PDF will then contain an
            image of the face/media. Leave unticked to exclude all media, filenames
            and identifiers.</span></span></label>
      <div><button type="button" className="primary" disabled={pdfBusy}
        onClick={() => void downloadPdf()}>{pdfBusy ? "Preparing PDF…" : "Download PDF"}</button></div>
      {pdfError && <p className="error" role="alert">{pdfError}</p>}
    </div>
    <p className="note">PDF is generated locally. TRACE provides experimental evidence
      about possible facial manipulation. A result does not establish authenticity,
      identity or intent. Use the result as one clue; check the source and context.</p>
  </div>;
}
