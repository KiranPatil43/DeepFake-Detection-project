import { useEffect, useRef } from "react";

// Original 3D facial sculpture on Canvas 2D with genuine perspective
// projection. Geometry extends the analyser Scanner's face heightfield
// (same project, no external mesh/licence needed): forehead, brow ridge,
// eye sockets, nose bridge/tip, cheekbones, lips, chin and jaw are shaped
// as gaussian features over a head volume. Dense violet particles, fine
// wireframe, right-side dispersal, gentle rotation, pointer + scroll
// response, restrained scan sweep. Pauses offscreen / hidden tab, static
// complete frame under prefers-reduced-motion, DPR capped, adaptive density.

type Pt = { x: number; y: number; z: number; edge: number; shade?: number };

function buildFace(cols: number, rows: number): Pt[] {
  const pts: Pt[] = [];
  let js = 987654321;
  const jitter = () => ((js = (js * 16807) % 2147483647) - 1) / 2147483646 - 0.5;
  const sq = (x: number) => x * x;
  for (let r = 0; r <= rows; r++) {
    const v = r / rows; // 0 top .. 1 chin
    const y = (v - 0.5) * 2; // -1..1
    // Head width profile: forehead wide, cheekbones widest, jaw tapers.
    const width =
      0.78 * Math.sqrt(Math.max(0.02, 1 - sq((y + 0.08) / 1.12))) *
      (1 - 0.34 * Math.max(0, y - 0.25)) *
      (1 + 0.08 * Math.exp(-sq((y - 0.02) / 0.22)));
    for (let c = 0; c <= cols; c++) {
      const u = (c / cols) * 2 - 1; // -1..1 across face
      const x = u * width;
      const g = (a: number, b: number, w: number, h: number) =>
        Math.exp(-sq((Math.abs(x) - a) / w) - sq((y - b) / h));
      const gc = (b: number, w: number, h: number) =>
        Math.exp(-sq(x / w) - sq((y - b) / h));
      let z =
        0.62 * Math.sqrt(Math.max(0, 1 - u * u)) * Math.sqrt(Math.max(0, 1 - sq(y * 0.92))) +
        0.16 * gc(-0.52, 0.5, 0.3) + // forehead
        0.1 * g(0.3, -0.34, 0.24, 0.07) - // brow ridge
        0.17 * g(0.3, -0.2, 0.2, 0.1) + // eye sockets
        0.3 * gc(0.02, 0.1, 0.34) + // nose bridge
        0.24 * gc(0.24, 0.13, 0.1) - // nose tip
        0.05 * gc(0.36, 0.16, 0.05) + // philtrum dip
        0.13 * g(0.42, 0.08, 0.24, 0.2) + // cheekbones
        0.12 * gc(0.52, 0.24, 0.055) - // upper lip
        0.05 * gc(0.58, 0.26, 0.03) + // mouth line
        0.13 * gc(0.65, 0.22, 0.06) + // lower lip
        0.14 * gc(0.88, 0.3, 0.16); // chin
      const shade = Math.max(-1, Math.min(1,
        -2.1 * g(0.3, -0.2, 0.16, 0.065) + 0.9 * g(0.3, -0.27, 0.19, 0.03) +
        0.8 * g(0.3, -0.13, 0.18, 0.03) - 1.6 * gc(0.58, 0.21, 0.022) +
        1.1 * gc(0.14, 0.08, 0.22) + 1.0 * gc(0.3, 0.11, 0.07) -
        1.3 * g(0.09, 0.37, 0.05, 0.035) + 0.95 * gc(0.51, 0.19, 0.038) +
        0.95 * gc(0.66, 0.17, 0.042) + 0.8 * g(0.3, -0.36, 0.22, 0.045) +
        0.6 * g(0.46, 0.1, 0.16, 0.16) - 0.7 * g(0.4, 0.42, 0.2, 0.14)));
      pts.push({ x: x + jitter() * 0.022, y: y * 1.18 + jitter() * 0.02, z: z + jitter() * 0.012, edge: Math.abs(u), shade });
    }
  }
  return pts;
}

export default function FaceSculpture() {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const mobile = window.innerWidth < 768;
    const COLS = mobile ? 44 : 64;
    const ROWS = mobile ? 56 : 80;
    const face = buildFace(COLS, ROWS);
    // Dispersing particles seeded from the right edge of the face.
    let seed = 20261229;
    const rand = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
    const dust = Array.from({ length: mobile ? 140 : 300 }, () => {
      const src = face[Math.floor(rand() * face.length)];
      return {
        x: src.x + 0.25 + rand() * 1.15,
        y: src.y + (rand() - 0.5) * 0.7,
        z: src.z * (0.4 + rand() * 0.6),
        r: 0.7 + rand() * 2.1,
        o: 0.1 + rand() * 0.6,
        blue: rand() > 0.8,
        drift: rand() * Math.PI * 2,
      };
    });

    let raf = 0;
    let running = true;
    let visible = true;
    let pointerX = 0, pointerY = 0, targetPX = 0, targetPY = 0;
    const start = performance.now();

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.height * dpr));
    };
    resize();
    window.addEventListener("resize", resize);

    const onPointer = (e: PointerEvent) => {
      if (e.pointerType !== "mouse") return;
      targetPX = (e.clientX / window.innerWidth - 0.5) * 0.55;
      targetPY = (e.clientY / window.innerHeight - 0.5) * 0.3;
    };
    window.addEventListener("pointermove", onPointer);

    const io = new IntersectionObserver(([en]) => { visible = en.isIntersecting; }, { threshold: 0.02 });
    io.observe(canvas);
    const onVis = () => { running = !document.hidden; if (running && !reduce) raf = requestAnimationFrame(frame); };
    document.addEventListener("visibilitychange", onVis);

    function frame(now: number) {
      if (!running) return;
      if (!visible && !reduce) { raf = requestAnimationFrame(frame); return; }
      const t = (now - start) / 1000;
      pointerX += (targetPX - pointerX) * 0.045;
      pointerY += (targetPY - pointerY) * 0.045;
      const scroll = Math.min(1, window.scrollY / Math.max(1, window.innerHeight));
      // Three-quarter base orientation + gentle autonomous sway.
      const rotY = -0.27 + (reduce ? 0 : Math.sin(t * 0.32) * 0.14) + pointerX + scroll * 0.35;
      const rotX = 0.06 + pointerY - scroll * 0.08;
      const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
      const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
      const W = canvas!.width, H = canvas!.height;
      const scale = Math.min(W, H * 0.82) * 0.46;
      const cx = W * 0.5, cy = H * 0.5;
      const scanY = reduce ? 99 : ((t * 0.14) % 1.6) - 0.8; // slow sweep, restrained

      const project = (p: Pt) => {
        const x1 = p.x * cosY + p.z * sinY;
        const z1 = -p.x * sinY + p.z * cosY;
        const y2 = p.y * cosX - z1 * sinX;
        const z2 = p.y * sinX + z1 * cosX;
        const persp = 3.1 / (3.1 + z2);
        return { sx: cx + x1 * scale * persp, sy: cy + y2 * scale * persp, z: z2, persp };
      };

      ctx!.clearRect(0, 0, W, H);
      const proj = face.map(project);

      // Wireframe (subset of grid edges, depth-faded).
      ctx!.lineWidth = Math.max(0.5, W / 1600);
      for (let r = 0; r <= ROWS; r++) {
        for (let c = 0; c <= COLS; c++) {
          const i = r * (COLS + 1) + c;
          const a = proj[i];
          const depth = Math.max(0, Math.min(1, 0.75 - a.z * 0.55));
          if (c < COLS && (r % 2 === 0)) {
            const b = proj[i + 1];
            ctx!.strokeStyle = `rgba(114,81,212,${0.05 + depth * 0.16})`;
            ctx!.beginPath(); ctx!.moveTo(a.sx, a.sy); ctx!.lineTo(b.sx, b.sy); ctx!.stroke();
          }
          if (r < ROWS && (c % 2 === 0)) {
            const b = proj[i + COLS + 1];
            ctx!.strokeStyle = `rgba(114,81,212,${0.04 + depth * 0.13})`;
            ctx!.beginPath(); ctx!.moveTo(a.sx, a.sy); ctx!.lineTo(b.sx, b.sy); ctx!.stroke();
          }
        }
      }
      // Particles, painter-sorted far to near.
      const order = proj.map((p, i) => [p.z, i] as const).sort((a, b) => b[0] - a[0]);
      for (const [, i] of order) {
        const p = proj[i];
        const src = face[i];
        const depth = Math.max(0, Math.min(1, 0.8 - p.z * 0.6));
        const scan = Math.exp(-Math.pow((src.y - scanY) / 0.09, 2));
        const light = 0.82 - src.x * 0.34 - src.y * 0.16;
        const alpha = Math.max(0.04, (0.14 + depth * 0.72 + scan * 0.25 + (src.shade ?? 0) * 0.4) * light);
        const rad = (0.72 + depth * 1.9 + scan * 0.7 + Math.max(0, src.shade ?? 0) * 1.0) * (0.85 + ((i * 2654435761) % 100) / 320) * p.persp * (W / 900 + 0.45);
        ctx!.fillStyle = scan > 0.45
          ? `rgba(140,190,255,${Math.min(1, alpha)})`
          : `rgba(${Math.round(88 + depth * 46)},${Math.round(58 + depth * 40)},${Math.round(196 + depth * 44)},${alpha})`;
        ctx!.beginPath(); ctx!.arc(p.sx, p.sy, rad, 0, Math.PI * 2); ctx!.fill();
      }
      // Dispersing dust.
      for (const d of dust) {
        const wob = reduce ? 0 : Math.sin(t * 0.5 + d.drift) * 0.03;
        const p = project({ x: d.x + wob, y: d.y, z: d.z, edge: 1 });
        ctx!.fillStyle = d.blue ? `rgba(127,178,229,${d.o})` : `rgba(154,127,224,${d.o})`;
        ctx!.beginPath(); ctx!.arc(p.sx, p.sy, d.r * p.persp * (W / 900 + 0.4), 0, Math.PI * 2); ctx!.fill();
      }
      if (!reduce) raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      io.disconnect();
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", onPointer);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, []);

  return (
    <canvas
      ref={ref}
      role="img"
      aria-label="Decorative three-dimensional violet particle sculpture of a human face"
      className="h-full w-full"
    />
  );
}
