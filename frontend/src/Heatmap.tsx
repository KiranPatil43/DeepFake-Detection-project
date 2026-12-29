import { useState } from "react";

export type CropBox = [number, number, number, number];

export function validDeltas(d: unknown): d is number[][] {
  return Array.isArray(d) && d.length > 0 && d.every(r => Array.isArray(r) && r.length > 0 &&
    r.length === (d[0] as unknown[]).length && r.every(v => typeof v === "number" && Number.isFinite(v)));
}
export function validCrop(c: unknown, w: number, h: number): c is CropBox {
  return Array.isArray(c) && c.length === 4 && c.every(v => typeof v === "number" && Number.isFinite(v)) &&
    c[2] > 0 && c[3] > 0 && c[0] >= 0 && c[1] >= 0 && c[0] + c[2] <= w + 1 && c[1] + c[3] <= h + 1;
}

/** Shared occlusion renderer. crop_box is [x,y,w,h] in source pixels;
 *  delta = original fake score - masked fake score (red positive, blue negative). */
export function Heatmap({ src, alt, cropBox, deltas }: {
  src: string; alt: string; cropBox: CropBox | null; deltas: number[][] | null;
}) {
  const [view, setView] = useState<"original" | "heatmap" | "overlay">("overlay");
  const [opacity, setOpacity] = useState(0.65);
  const [size, setSize] = useState<[number, number]>([0, 0]);
  const [failed, setFailed] = useState(false);
  const [cell, setCell] = useState<number | null>(null);
  const hasMap = validDeltas(deltas);
  const peak = hasMap ? Math.max(0, ...deltas.flat().map(Math.abs)) : 0;
  const cells = hasMap ? deltas.flat() : [];
  const cols = hasMap ? deltas[0].length : 1;
  const strongest = cells.findIndex(v => Math.abs(v) === peak);
  const index = cell != null && cell < cells.length ? cell : Math.max(0, strongest);
  const value = cells[index] ?? 0;
  const cropOk = size[0] > 0 && validCrop(cropBox, size[0], size[1]);
  const showGrid = hasMap && cropOk && view !== "original";
  if (failed) return <p className="note">Preview unavailable in this browser.</p>;
  return <div className="hm">
    <div className="hm-stage">
      <div className="hm-frame">
        <img data-hm-img src={src} alt={alt} onError={() => setFailed(true)}
          onLoad={e => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
          style={view === "heatmap" && showGrid ? { visibility: "hidden" } : undefined} />
        {cropOk && cropBox && (!hasMap || showGrid) && <div data-hm-overlay className={"hm-overlay" + (showGrid ? "" : " hm-outline")}
          style={{
            left: cropBox[0] / size[0] * 100 + "%", top: cropBox[1] / size[1] * 100 + "%",
            width: cropBox[2] / size[0] * 100 + "%", height: cropBox[3] / size[1] * 100 + "%",
            gridTemplateColumns: `repeat(${hasMap ? deltas[0].length : 1},1fr)`,
            pointerEvents: showGrid ? "auto" : "none",
          }}>
          {showGrid && deltas.flat().map((v, i) => <i key={i} title={v.toFixed(4)} aria-hidden="true"
            onClick={() => setCell(i)} onPointerEnter={e => { if (e.pointerType === "mouse") setCell(i); }}
            className={index === i && (opacity > 0 || view === "heatmap") ? "inspected" : ""}
            style={{
            background: peak === 0 ? "transparent" : v > 0
              ? `rgba(255,64,40,${Math.abs(v) / peak * (view === "heatmap" ? 1 : opacity)})` : v < 0
              ? `rgba(64,140,255,${Math.abs(v) / peak * (view === "heatmap" ? 1 : opacity)})` : "transparent",
          }} />)}
        </div>}
      </div>
    </div>
    {hasMap && cropOk ? <>
      <div className="hm-controls" role="group" aria-label="Heatmap view">
        {(["original", "heatmap", "overlay"] as const).map(v =>
          <button key={v} type="button" className="chip" aria-pressed={view === v}
            onClick={() => setView(v)}>{v[0].toUpperCase() + v.slice(1)}</button>)}
        {view === "overlay" && <label className="hm-opacity">Overlay opacity
          <input type="range" min={0} max={1} step={0.05} value={opacity}
            aria-label="Overlay opacity" onChange={e => setOpacity(Number(e.target.value))} />
          <span>{Math.round(opacity * 100)}%</span></label>}
      </div>
      {showGrid && <div className="inspector">
        <div className="tool-title"><strong>Inspect a region</strong>
          <button className="link" type="button" disabled={!peak} onClick={()=>setCell(strongest)}>Strongest change</button>
        </div>
        <div className="cell-info" aria-live="polite">
          Row {Math.floor(index / cols)+1} · Column {index % cols + 1}
          <b data-sign={Math.sign(value)}>Δ {value > 0 ? "+" : ""}{value.toFixed(4)}</b>
        </div>
        <p className="note">{value === 0 ? "Masking this region left the score unchanged." :
          "Masking this region " + (value > 0 ? "lowered" : "raised") + " the fake score by " + Math.abs(value).toFixed(4) + "."}</p>
        <input aria-label="Inspect heatmap cell" type="range" min="0" max={cells.length - 1} value={index}
          aria-valuetext={`Row ${Math.floor(index / cols)+1}, column ${index % cols + 1}, delta ${value.toFixed(4)}`}
          onChange={e=>setCell(Number(e.target.value))} />
        <p className="note">Tap a square or move the slider to inspect each row.</p>
      </div>}
      <p className="note hm-legend"><span className="sw red" /> Red means masking lowered the score.
        {" "}<span className="sw blue" /> Blue means it rose.
        {" "}Scale ±{peak.toFixed(4)}. Δ is the original score minus the masked score.
        The map shows sensitivity and cannot locate confirmed edits.</p>
    </> : hasMap ? <p className="note">Heatmap overlay omitted: the returned crop geometry
        does not fit this image, so drawing it could mislead.</p>
      : cropBox && size[0] > 0 && !cropOk ? <p className="note">Crop outline omitted: the
        returned geometry does not fit this image.</p> : null}
  </div>;
}
