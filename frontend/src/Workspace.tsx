import { useEffect, useRef, useState } from "react";
import { analyze, validateFile, type Analysis, type Engine, type Phase } from "./api/analysis";
import { Preview, type FrameSnapshot } from "./Preview";
import { Report04 } from "./Report04";
import { ArrowUpFromLine, CirclePlus, Film, Image as ImageIcon, Timer } from "lucide-react";
import "./studio.css";
import { Scanner } from "./Scanner";

export function Workspace({ online, refresh }: { online: boolean; refresh: () => void }) {
  const [tools, setTools] = useState<HTMLDivElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState("");
  const [phase, setPhase] = useState<Phase | null>(null);
  const [result, setResult] = useState<Analysis | null>(null);
  const [dragging, setDragging] = useState(false);
  const [explain, setExplain] = useState(false);
  const [engine, setEngine] = useState<Engine>("baseline");
  const [snapshot, setSnapshot] = useState<FrameSnapshot | null>(null);
  const [stage, setStage] = useState<"media" | "frame">("media");
  const [videoTime, setVideoTime] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [stopped, setStopped] = useState(false);
  useEffect(() => {
    if (snapshot) return () => URL.revokeObjectURL(snapshot.url);
  }, [snapshot]);
  const runToken = useRef(0);
  const input = useRef<HTMLInputElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  useEffect(() => {
    if (!phase) return;
    const start = Date.now(); setElapsed(0);
    const id = setInterval(() => setElapsed((Date.now() - start) / 1000), 500);
    return () => clearInterval(id);
  }, [phase !== null]);
  function clearSnapshot() {
    setSnapshot(null);
    setStage("media"); setVideoTime(0);
  }

  function select(files: FileList) {
    if (phase || !files.length) return;
    const message = files.length === 1 ? validateFile(files[0]) : "Choose one file at a time.";
    setResult(null); clearSnapshot(); setStopped(false);
    setError(message ?? "");
    setExplain(!message && !/\.mp4$/i.test(files[0].name));
    setEngine(!message && /\.mp4$/i.test(files[0].name) ? "ensemble" : "baseline");
    setFile(message ? null : files[0]);
  }

  async function run(withMap = explain) {
    if (!file || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    const my = ++runToken.current;
    setError(""); setStopped(false);
    setResult(null); clearSnapshot();
    try {
      const r = await analyze(file, withMap, setPhase, controller, engine);
      if (runToken.current === my) setResult(r);
    } catch (e) {
      if (runToken.current === my && !controller.signal.aborted)
        setError(e instanceof Error ? e.message : "Analysis failed. Please try again.");
    } finally {
      active.current = null;
      setPhase(null);
      refresh();
    }
  }

  const isVideo = file && /\.mp4$/i.test(file.name);
  return <section className="workspace" data-step={result ? "report" : phase ? "busy" : file ? "preview" : "upload"}
    onDragOver={e => { e.preventDefault(); if (!phase) setDragging(true); }}
    onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false); }}
    onDrop={e => { e.preventDefault(); setDragging(false); select(e.dataTransfer.files); }}>
    <input hidden ref={input} type="file" accept=".jpg,.jpeg,.png,.mp4"
      onChange={e => { if (e.target.files) select(e.target.files); e.target.value = ""; }} />
    {!file ? <div className={"drop " + (dragging ? "over" : "")}>
      <div className="drop-art" aria-hidden="true"><Scanner /></div>
      <div className="drop-info">
        <span className="studio-label">Single-file analysis</span>
        <h2>{dragging ? "Drop to preview" : "Drop an image or video here"}</h2>
        <p>Preview your file before analysis. No original required.</p>
        <button className="primary" onClick={() => input.current?.click()}>
          <ArrowUpFromLine aria-hidden size={18}/> Choose file
        </button>
        <div className="formats">
          <span><ImageIcon aria-hidden size={16}/> JPG or PNG · up to 20 MiB</span>
          <span><Film aria-hidden size={16}/> MP4 · up to 200 MiB · 10 min</span>
        </div>
      </div>
    </div> : <div className={"panel " + (dragging ? "over" : "")}>
      <div className="filebar">{isVideo ? <Film size={18} aria-hidden/> : <ImageIcon size={18} aria-hidden/>}<strong title={file.name}>{file.name}</strong>
        <span>{(file.size / 1048576).toFixed(2)} MiB</span>
        <button className="link" disabled={!!phase} onClick={() => {
          runToken.current++; setFile(null); setResult(null); setError("");
          setExplain(false); clearSnapshot();
        }}>{result ? <><CirclePlus size={16} aria-hidden/>New analysis</> : "Remove"}</button>
      </div>
      <div className="columns">
        <div className="media"><Preview file={file} video={video} result={result}
            snapshot={snapshot} stage={stage} onStage={setStage}
            onVideoTime={setVideoTime} />
          <div ref={setTools} className="frame-tools" /></div>
        <div className="output">
          {phase ? <div className="busy-state"><div className="scan-track" aria-hidden="true"/><div role="status"><h2>{phase}…</h2>
            <p>Requested mode: {engine === "ensemble" ? "Advanced · Experimental" : "Standard"}</p></div>
            <div className="elapsed" aria-hidden="true"><Timer size={17}/> {Math.floor(elapsed / 60)}:{String(Math.floor(elapsed % 60)).padStart(2, "0")} elapsed</div>
            <p>{phase === "Reconnecting" ? "Checking the same job again. Your file will not be sent twice." : explain ? "Checking the face and generating a heatmap. This takes a few extra seconds."
              : "Keep this tab open while the local model processes your file."}</p>
            <button className="chip" onClick={() => {
              runToken.current++; active.current?.abort(); setStopped(true);
            }}>Stop waiting</button>
            <p className="note">Stopping only stops this page waiting. It does not
              cancel the analysis on the local server.</p></div> :
            result ? <>
              <Report04 tools={tools} result={result} engine={engine} file={file} video={video}
                snapshot={snapshot} stage={stage} onStage={setStage}
                videoTime={videoTime}
                onSnapshot={setSnapshot} />
              {result.media_type === "image" && result.crop_box && !result.explanation && !explain &&
                <button className="heat-action" disabled={!online} onClick={() => {
                  setExplain(true); void run(true);
                }}>Generate heatmap</button>}
              {result.media_type === "image" && explain && !result.explanation &&
                <p className="note">{result.crop_box ? "Heatmap unavailable for this image."
                  : "A heatmap requires a detectable face."}</p>}
            </> :
            <div className="setup"><p className="overline">{isVideo ? "Video" : "Image"} preview</p>
              <h2>Ready to analyze</h2>
              <p>{isVideo ? "Checks for visual signs of a face swap. Audio is excluded."
                : "Checks the largest detected face for signs of a face swap."}</p>
              {isVideo ? <fieldset className="engine-select"><legend>Analysis mode</legend>
                <label><input type="radio" name="engine" checked={engine === "ensemble"}
                  onChange={() => setEngine("ensemble")} /> <strong>Advanced · Experimental</strong>
                  <span>DeepfakeGuard, GenConViT and SIFTA check the video together. Slower on CPU. The prediction can be wrong.</span></label>
                <label><input type="radio" name="engine" checked={engine === "baseline"}
                  onChange={() => setEngine("baseline")} /> <strong>Standard</strong>
                  <span>A faster check using DeepfakeGuard V2. Results may be inconclusive.</span></label>
              </fieldset> : <p className="note"><strong>Standard Analysis</strong> · DeepfakeGuard V2. One detector. Faster processing.</p>}
              {!isVideo && <label><input type="checkbox" checked={explain}
                onChange={e => setExplain(e.target.checked)} /> Generate face heatmap</label>}
              <button className="primary" disabled={!online} onClick={() => void run()}>
                Analyze {isVideo ? "video" : "image"} <span aria-hidden="true">→</span>
              </button>
              {!online && <p>Connect to the local service to analyze this file.</p>}
            </div>}
        </div>
      </div>
    </div>}
    {stopped && !phase && <p className="note" role="status">Stopped waiting. The local
      analysis may still finish on the server; no cancellation was sent. Run it again
      when ready.</p>}
    {error && <p className="error" role="alert">{error}</p>}
  </section>;
}
