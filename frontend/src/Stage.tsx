import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import "./phase16.css";
import Sculpture3D from "./Sculpture3D";

type Chapter = {
  id: string; label: string; word: string; dark: boolean;
  kicker: string; title: string; body: string; list: string[]; chips: string[];
};
const CHAPTERS: Chapter[] = [
  { id: "intro", label: "Intro", word: "TRACE", dark: true, kicker: "Deepfake detection",
    title: "Can you spot a face swap?",
    body: "One image or video. No original needed. TRACE looks for visual evidence of facial manipulation — locally, on this machine.",
    list: ["Single-file analysis", "Images and MP4 video", "Local processing only", "Experimental, honestly labelled"],
    chips: ["Haar", "YuNet", "ONNX"] },
  { id: "challenge", label: "Challenge", word: "SPOT IT", dark: false, kicker: "The challenge",
    title: "Which portrait was edited?",
    body: "Try the illustrated challenge below, then compare the two versions with the slider. TRACE itself needs just one file.",
    list: ["Pick the edited portrait", "Reveal and compare", "Replay with a new round", "Illustrated — not forensic evidence"],
    chips: ["Original", "Edited", "Compare"] },
  { id: "method", label: "Method", word: "METHOD", dark: true, kicker: "How it works",
    title: "Detect. Sample. Score. Explain.",
    body: "Face detection, frame sampling for video, preprocessing, model inference, fusion where applicable, then an explainable report.",
    list: ["Input validation", "Face detection + tracking", "Frame sampling (video)", "Heatmap + PDF report"],
    chips: ["Detect", "Sample", "Explain"] },
  { id: "models", label: "Models", word: "MODELS", dark: false, kicker: "Three signals",
    title: "Three models. One evaluated ensemble.",
    body: "Photos use Standard DeepfakeGuard. Videos offer Standard or Advanced — DeepfakeGuard, GenConViT-ED and SIFTA fused into one experimental margin.",
    list: ["DeepfakeGuard V2 — image + video", "GenConViT-ED — provisional labels", "SIFTA — faces-only video", "Raw scores, never confidence"],
    chips: ["DeepfakeGuard", "GenConViT", "SIFTA"] },
  { id: "research", label: "Research", word: "86%", dark: true, kicker: "Held-out evidence",
    title: "172 of 200 held-out videos correct.",
    body: "The earlier two-model ensemble scored 86% on sealed Group B (RTFS-10k), 99% coverage, AUC 0.939. The current three-model pilot: 27 of 36. Different datasets — not a before/after claim.",
    list: ["86% held-out (two-model)", "75% three-model pilot (n=36)", "No 97% claim", "Limitations published"],
    chips: ["Group B", "AUC 0.939", "n=200"] },
  { id: "limits", label: "Honest", word: "HONEST", dark: false, kicker: "Responsible use",
    title: "One clue. Never proof.",
    body: "Use the result as one clue. Check the source and context before drawing conclusions about a person or a recording. Audio is not analysed.",
    list: ["Verdict stays inconclusive", "Heatmaps show sensitivity", "Compression can mislead", "Not forensic certainty"],
    chips: ["Inconclusive", "Sensitivity", "Context"] },
  { id: "analyse", label: "Analyse", word: "ANALYSE", dark: true, kicker: "Your turn",
    title: "Analyse one file now.",
    body: "Drop a JPEG, PNG or MP4 into the workspace. Processing stays on this laptop; uploads are removed after analysis.",
    list: ["JPEG / PNG up to 20 MiB", "MP4 up to 200 MiB, 10 min", "Advanced default for video", "Local PDF report"],
    chips: ["JPEG", "PNG", "MP4"] },
];

function useScramble(text: string, active: boolean) {
  const [out, setOut] = useState(text);
  useEffect(() => {
    if (!active || window.matchMedia("(prefers-reduced-motion: reduce)").matches) { setOut(text); return; }
    const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#%&/—";
    let frame = 0;
    const id = setInterval(() => {
      frame++;
      setOut(text.split("").map((c, i) =>
        c === " " || i < frame * 1.6 ? c : chars[Math.floor(Math.random() * chars.length)]).join(""));
      if (frame * 1.6 > text.length) { setOut(text); clearInterval(id); }
    }, 34);
    return () => clearInterval(id);
  }, [text, active]);
  return out;
}

function Bust({ dark, progress, chips }: { dark: boolean; progress: number; chips: string[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const state = useRef({ dark, progress, chips, px: 0 });
  state.current = { dark, progress, chips, px: state.current.px };
  useEffect(() => {
    const canvas = ref.current; if (!canvas) return;
    const ctx = canvas.getContext("2d"); if (!ctx) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    // Particle bust: head ellipsoid front + shoulder rows, seeded jitter.
    let raf = 0, t = 0, visible = true;
    const io = new IntersectionObserver(e => { visible = e[0].isIntersecting; });
    io.observe(canvas);
    const onMove = (e: PointerEvent) => { state.current.px = e.clientX / window.innerWidth - 0.5; };
    window.addEventListener("pointermove", onMove);
    const draw = () => {
      raf = requestAnimationFrame(draw);
      if (!visible || document.hidden) return;
      const dpr = Math.min(1.75, window.devicePixelRatio || 1);
      const W = canvas.clientWidth, H = canvas.clientHeight;
      if (canvas.width !== W * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const { dark: dk } = state.current;
      const ink = dk ? "235,235,230" : "18,18,18";
      t += reduce ? 0 : 0.008;
      // Wireframe room
      ctx.strokeStyle = `rgba(${ink},0.16)`; ctx.lineWidth = 1;
      const bx = W * 0.16, by = H * 0.10, bw = W * 0.68, bh = H * 0.72;
      ctx.strokeRect(bx, by, bw, bh);
      for (let i = 0; i <= 6; i++) {
        const x = bx + bw * i / 6, y = by + bh * i / 6;
        ctx.beginPath(); ctx.moveTo(x, by); ctx.lineTo(W / 2 + (x - W / 2) * 2.6, -H * 0.25); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x, by + bh); ctx.lineTo(W / 2 + (x - W / 2) * 2.6, H * 1.2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(bx, y); ctx.lineTo(-W * 0.3, H / 2 + (y - H / 2) * 2.6); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(bx + bw, y); ctx.lineTo(W * 1.3, H / 2 + (y - H / 2) * 2.6); ctx.stroke();
      }
      // Pedestal
      const cx = W / 2, cy = H * 0.80, rx = Math.min(W * 0.36, 560), ry = rx * 0.20;
      ctx.fillStyle = dk ? "#161616" : "#e3e3de";
      ctx.beginPath(); ctx.ellipse(cx, cy + 26, rx, ry, 0, 0, Math.PI); ctx.fill();
      ctx.fillStyle = dk ? "#232323" : "#efefea";
      ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = `rgba(${ink},0.35)`; ctx.stroke();
      ctx.beginPath(); ctx.ellipse(cx, cy, rx * 0.62, ry * 0.62, 0, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${ink},0.18)`; ctx.stroke();
    };
    draw();
    return () => { cancelAnimationFrame(raf); io.disconnect(); window.removeEventListener("pointermove", onMove); };
  }, []);
  return <canvas ref={ref} className="p16-canvas" aria-hidden="true" />;
}

export default function Stage() {
  const wrap = useRef<HTMLDivElement>(null);
  const [idx, setIdx] = useState(0);
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    const onScroll = () => {
      const el = wrap.current; if (!el) return;
      const total = el.offsetHeight - window.innerHeight;
      const p = Math.min(1, Math.max(0, -el.getBoundingClientRect().top / Math.max(1, total)));
      setProgress(p);
      setIdx(Math.min(CHAPTERS.length - 1, Math.floor(p * CHAPTERS.length + 0.35)));
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);
  const ch = CHAPTERS[idx];
  const title = useScramble(ch.title, true);
  const go = (i: number) => {
    const el = wrap.current; if (!el) return;
    const top = el.offsetTop + (el.offsetHeight - window.innerHeight) * (i / (CHAPTERS.length - 1)) * 0.92;
    window.scrollTo({ top, behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  };
  return (
    <div ref={wrap} className="p16-journey" style={{ height: `${CHAPTERS.length * 115}vh` }}>
      <div className={`p16-stage ${ch.dark ? "dark" : "light"}`}>
        <div key={idx} className="p16-wipe" aria-hidden="true" />
        <header className="p16-top">
          <span className="p16-brand">TRACE</span>
          <nav aria-label="Primary">
            <button onClick={() => go(1)}>Challenge</button>
            <button onClick={() => go(2)}>Method</button>
            <button onClick={() => go(3)}>Models</button>
            <button onClick={() => go(4)}>Research</button>
            <Link to="/analyze" className="p16-top-cta">Analyse media ↗</Link>
          </nav>
        </header>
        <Bust dark={ch.dark} progress={progress} chips={ch.chips} />
        <Sculpture3D dark={ch.dark} progress={progress} />
        <div className="p16-chips" aria-hidden="true">{ch.chips.map(c => <span key={c}>{c}</span>)}</div>
        <div className="p16-chiprow" aria-hidden="true">{ch.chips.map(c => <span key={c}>{c}</span>)}</div>
        <div className="p16-word" aria-hidden="true">{ch.word}</div>
        <section className="p16-left" aria-live="polite">
          <p className="p16-kicker">{ch.kicker}</p>
          <h1>{title}</h1>
          <p className="p16-body">{ch.body}</p>
          {idx === 0 && <div className="p16-actions">
            <Link to="/analyze" className="p16-pill">Analyse media ↓</Link>
            <button className="p16-ghost" onClick={() => go(1)}>or scroll down</button>
          </div>}
          {idx === CHAPTERS.length - 1 && <div className="p16-actions">
            <Link to="/analyze" className="p16-pill">Open the workspace ↗</Link>
            <button className="p16-ghost" onClick={() => go(0)}>Back to start ↑</button>
          </div>}
          {idx > 0 && idx < CHAPTERS.length - 1 &&
            <button className="p16-next" onClick={() => go(idx + 1)}>Next: {CHAPTERS[idx + 1].label} ↓</button>}
        </section>
        <aside className="p16-right">
          <p>What it does</p>
          <ul>{ch.list.map(l => <li key={l}>{l}</li>)}</ul>
        </aside>
        <nav className="p16-timeline" aria-label="Chapters">
          <div className="p16-track"><span style={{ width: `${progress * 100}%` }} /></div>
          {CHAPTERS.map((c, i) => (
            <button key={c.id} onClick={() => go(i)} aria-current={i === idx ? "true" : undefined}
              className={i === idx ? "active" : ""}>
              <small>{String(i + 1).padStart(2, "0")}</small>{c.label}
            </button>
          ))}
        </nav>
      </div>
    </div>
  );
}
