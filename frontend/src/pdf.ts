import type { Analysis, Engine } from "./api/analysis";
import { validCrop, validDeltas } from "./Heatmap";
import { summarizeDecision } from "./decision";

export const fmt = (v: unknown, d = 4) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "Unavailable";
export const full = (v: unknown) =>
  typeof v === "number" && Number.isFinite(v) ? String(v) : "Unavailable";
export const secs = (ms: unknown) =>
  typeof ms === "number" && Number.isFinite(ms) ? `${(ms / 1000).toFixed(2)} s` : "Unavailable";

export interface PdfImage { jpeg: Uint8Array; w: number; h: number; caption: string; }

type Line = { text: string; size: number; bold?: boolean; gap?: number };
function wrap(text: string, width = 92): string[] {
  const out: string[] = [];
  for (const para of text.split("\n")) {
    let line = "";
    for (const word of para.split(" ")) {
      if ((line + " " + word).trim().length > width && line) { out.push(line); line = word; }
      else line = (line + " " + word).trim();
    }
    out.push(line);
  }
  return out;
}

export function buildPdf(result: Analysis, engine: Engine, image: PdfImage | null): Blob {
  const ens = result.ensemble ?? null;
  const comp = (ens?.components ?? {}) as Record<string, unknown>;
  const q = result.quality;
  const L: Line[] = [];
  const add = (text: string, size = 11, bold = false, gap = 4) =>
    wrap(text, size > 14 ? 46 : size > 11 ? 61 : 82).forEach((t, i) =>
      L.push({ text: t, size, bold, gap: i === 0 ? gap : 1 }));
  add("Analysis report", 22, true, 0);
  add(`Generated: ${new Date().toLocaleString()} (${Intl.DateTimeFormat().resolvedOptions().timeZone})`, 10);
  add(`Media type: ${result.media_type}   Requested mode: ${engine === "ensemble" ? "Advanced - Experimental (three-model)" : "Standard (DeepfakeGuard V2)"}`, 10);
  const decision = summarizeDecision(result, engine);
  add(decision.experimental ? "Experimental prediction" : "Official verdict", 14, true, 14);
  add(decision.title, 17, true, 2);
  add(decision.explanation);
  if (decision.experimental) {
    add("Official verdict: " + decision.official, 12, true);
    add("The video decision threshold still needs validation.");
    add("Signed margin: " + full(ens?.margin) + "   Cutoff: " + full(ens?.cutoff), 10);
  }
  add("Model signals", 14, true, 14);
  add("Each detector uses its own scale. The scores are uncalibrated and cannot be read as confidence percentages or counted as votes.", 10);
  add(`DeepfakeGuard V2            score ${fmt(comp.deepfakeguard ?? result.fake_score)}   time ${secs(result.timings_ms?.inference_ms)} (DeepfakeGuard inference)`);
  if (engine === "ensemble") {
    add(`GenConViT-ED                score ${fmt(comp.genconvit_ed)}   time ${secs(result.timings_ms?.genconvit_ms)}`);
    add("  Output interpretation is provisional (score_0 treated as fake-side).", 10);
    add(`SIFTA                       score ${fmt(comp.sifta)}   time ${secs(result.timings_ms?.sifta_ms)}${typeof ens?.sifta_clips === "number" ? `   clips ${ens.sifta_clips}` : ""}`);
  }
  add("Detection quality", 14, true, 14);
  if (q) {
    add(`Status: ${q.status.replaceAll("_", " ")}${q.primary_coverage != null ? `   Primary coverage: ${(q.primary_coverage * 100).toFixed(1)}%` : ""}` +
      `${q.sampled_frames != null ? `   Sampled frames: ${q.sampled_frames}` : ""}` +
      `${q.primary_scored_frames != null ? `   Primary scored: ${q.primary_scored_frames}` : ""}`);
    if (q.counts) for (const [k, v] of Object.entries(q.counts)) if (v) add(`  ${k.replaceAll("_", " ")}: ${v}`, 10);
    if (q.warnings?.length) q.warnings.forEach(w => add(`Warning: ${w.message} (${w.count})`, 10));
    else add("No quality warnings were reported. That cannot guarantee correct tracking.", 10);
  } else add("Quality: not assessed for this media type.");
  add(result.media_type === "video"
    ? `Detector boxes: ${result.face_count ?? "Unavailable"} (maximum in one sampled frame; not a count of people)`
    : `Detector boxes: ${result.face_count ?? "Unavailable"} (not a count of people)`);
  add("Processing", 14, true, 14);
  add(`Total: ${secs(result.timings_ms?.total_ms)}   Preprocessing: ${secs(result.timings_ms?.preprocessing_ms)}   DeepfakeGuard inference: ${secs(result.timings_ms?.inference_ms)}` +
    (engine === "ensemble" ? `   GenConViT-ED: ${secs(result.timings_ms?.genconvit_ms)}   SIFTA: ${secs(result.timings_ms?.sifta_ms)}` : ""));
  add("Total processing time includes other operations. Component times may overlap.", 10);
  if (result.warnings?.length) { add("Warnings", 14, true, 14); result.warnings.forEach(w => add(w, 10)); }
  add("Limitations", 14, true, 14);
  add("TRACE provides experimental evidence about possible facial manipulation. A result does not establish authenticity, identity or intent. Scores are uncalibrated and are not confidence percentages. Check the source and context before drawing conclusions about a person or a recording.");


  // paginate
  const pages: { lines: { l: Line; y: number }[]; imgY?: number }[] = [];
  let page: { lines: { l: Line; y: number }[]; imgY?: number } = { lines: [] };
  const top = 759;
  let y = top;
  for (const l of L) {
    const h = l.size + 4 + (l.gap ?? 0);
    // Leave room for text following a heading.
    if (y - h < 62 + (l.bold ? 46 : 0)) {
      pages.push(page); page = { lines: [] }; y = top;
    }
    y -= h; page.lines.push({ l, y });
  }
  pages.push(page);
  let imgH = 0, imgW = 0;
  if (image) {
    // Keep the exact caption next to its corresponding optional preview.
    page = { lines: [] };
    page.lines.push({l:{text:"Media preview",size:20,bold:true},y:730});
    y = 716;
    for (const text of wrap(image.caption, 82)) {
      y -= 15;
      page.lines.push({ l:{text,size:10},y });
    }
    const scale = Math.min(480 / image.w, (y - 110) / image.h);
    imgW = image.w * scale;
    imgH = image.h * scale;
    page.imgY = y - 23 - imgH;
    pages.push(page);
  }

  const esc = (s: string) => s.replace(/[^\x20-\x7E]/g, "-")
    .replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  const enc = new TextEncoder();
  const chunks: Uint8Array[] = []; let length = 0;
  const push = (d: string | Uint8Array) => {
    const b = typeof d === "string" ? enc.encode(d) : d; chunks.push(b); length += b.length;
  };
  const objects: (string | Uint8Array)[][] = [];
  const pageIds = pages.map((_, i) => 3 + i * 2);
  const imgId = image ? 3 + pages.length * 2 : 0;
  const fontId = imgId ? imgId + 1 : 3 + pages.length * 2;
  objects.push(["<< /Type /Catalog /Pages 2 0 R >>"]);
  objects.push([`<< /Type /Pages /Kids [${pageIds.map(i => i + " 0 R").join(" ")}] /Count ${pages.length} >>`]);
  pages.forEach((pg, i) => {
    const ink = "0.08 0.12 0.21";
    const blue = "0.16 0.26 0.59";
    let content = [
      ink+" rg 0 783 595 59 re f",
      "0.46 0.83 1 rg 0 780 595 3 re f",
      "1 1 1 rg BT /F2 16 Tf 55 806 Td (T R A C E) Tj ET",
      "0.75 0.86 1 rg BT /F1 9 Tf 361 808 Td (FACE SWAP ANALYSIS     /     RESEARCH) Tj ET",
      "0.80 0.85 0.91 rg 55 52 485 1 re f",
    ].join("\n") + "\n";
    for (const { l, y: ly } of pg.lines) {
      let x = 56;
      if (l.size === 14) {
        content += "0.38 0.55 0.94 rg 56 " + (ly-1) + " 3 13 re f\n";
        x += 10;
      }
      const color = l.size === 14 ? blue : l.text === decision.title ?
        (decision.tone === "fake" ? "0.68 0.13 0.17" :
          decision.tone === "real" ? "0.02 0.39 0.31" : "0.55 0.32 0.01") : ink;
      content += `${color} rg BT /${l.bold ? "F2" : "F1"} ${l.size} Tf ${x} ${ly.toFixed(1)} Td (${esc(l.text)}) Tj ET\n`;
    }
    content += `${blue} rg BT /F1 9 Tf 56 32 Td (TRACE   /   Local research report) Tj ET\n` +
      `BT /F1 9 Tf 480 32 Td (Page ${i + 1} of ${pages.length}) Tj ET\n`;
    if (image && pg.imgY !== undefined)
      content += `q ${imgW.toFixed(1)} 0 0 ${imgH.toFixed(1)} ${((595-imgW)/2).toFixed(1)} ${pg.imgY.toFixed(1)} cm /Im1 Do Q\n`;
    objects.push([`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents ${pageIds[i] + 1} 0 R ` +
      `/Resources << /Font << /F1 ${fontId} 0 R /F2 ${fontId + 1} 0 R >>` +
      (image && pg.imgY !== undefined ? ` /XObject << /Im1 ${imgId} 0 R >>` : "") + " >> >>"]);
    objects.push([`<< /Length ${enc.encode(content).length} >>\nstream\n`, content, "\nendstream"]);
  });
  if (image) objects.push([
    `<< /Type /XObject /Subtype /Image /Width ${image.w} /Height ${image.h} ` +
    `/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${image.jpeg.length} >>\nstream\n`,
    image.jpeg, "\nendstream"]);
  objects.push(["<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]);
  objects.push(["<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]);

  push("%PDF-1.4\n");
  const offsets: number[] = [];
  objects.forEach((parts, i) => {
    offsets.push(length); push(`${i + 1} 0 obj\n`);
    parts.forEach(push); push("\nendobj\n");
  });
  const xref = length;
  push(`xref\n0 ${objects.length + 1}\n0000000000 65535 f \n` +
    offsets.map(o => `${String(o).padStart(10, "0")} 00000 n \n`).join("") +
    `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`);
  return new Blob(chunks as BlobPart[], { type: "application/pdf" });
}

/** Render current preview (+ matching heatmap if supplied) to JPEG. No inference. */
export async function renderPreviewJpeg(
  source: CanvasImageSource, sw: number, sh: number,
  cropBox: unknown, deltas: unknown,
): Promise<{ jpeg: Uint8Array; w: number; h: number; heatmap: boolean }> {
  const scale = Math.min(1, 900 / Math.max(sw, sh));
  const w = Math.max(1, Math.round(sw * scale)), h = Math.max(1, Math.round(sh * scale));
  const canvas = document.createElement("canvas"); canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d"); if (!ctx) throw new Error("Canvas unavailable");
  ctx.drawImage(source, 0, 0, w, h);
  let heatmap = false;
  if (validDeltas(deltas) && validCrop(cropBox, sw, sh)) {
    const peak = Math.max(0, ...deltas.flat().map(Math.abs));
    const [x, y, cw, ch] = cropBox.map((v,i) => v * (i % 2 ? h/sh : w/sw));
    const rows = deltas.length, cols = deltas[0].length;
    deltas.forEach((row, r) => row.forEach((v, c) => {
      if (!peak || !v) return;
      ctx.fillStyle = v > 0 ? `rgba(255,64,40,${Math.abs(v) / peak * 0.65})`
        : `rgba(64,140,255,${Math.abs(v) / peak * 0.65})`;
      ctx.fillRect(x + c * cw / cols, y + r * ch / rows, cw / cols, ch / rows);
    }));
    ctx.strokeStyle = "#71edc5"; ctx.lineWidth = 2; ctx.strokeRect(x, y, cw, ch);
    heatmap = true;
  }
  const blob = await new Promise<Blob | null>(r => canvas.toBlob(r, "image/jpeg", 0.85));
  if (!blob) throw new Error("Could not render preview image");
  return { jpeg: new Uint8Array(await blob.arrayBuffer()), w, h, heatmap };
}
