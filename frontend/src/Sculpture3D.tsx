import { useEffect, useRef } from "react";

/** Original procedural human head/bust mesh (no external asset), sampled
 *  on its triangles into GPU Points via Three.js (MIT). Licence: project code. */
export default function Sculpture3D({ dark, progress }: { dark: boolean; progress: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const state = useRef({ dark, progress, px: 0 });
  state.current = { dark, progress, px: state.current.px };
  useEffect(() => {
    let disposed = false; let cleanup = () => {};
    (async () => {
      const THREE = await import("three");
      const canvas = ref.current; if (!canvas || disposed) return;
      let renderer: InstanceType<typeof THREE.WebGLRenderer>;
      try {
        renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
      } catch { return; } // static fallback: room/pedestal canvas remains
      renderer.setPixelRatio(Math.min(1.75, window.devicePixelRatio || 1));
      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 50);
      camera.position.set(0, 0.05, window.innerWidth < 700 ? 8.6 : 6.4);
      // --- Head/bust mesh: profile rings + anatomical displacement ---
      const profile: [number, number, number][] = [
        [1.18, 0.03, 0.03], [1.08, 0.40, 0.44], [0.88, 0.60, 0.64], [0.62, 0.69, 0.71],
        [0.36, 0.71, 0.69], [0.10, 0.69, 0.65], [-0.16, 0.67, 0.61], [-0.42, 0.61, 0.55],
        [-0.66, 0.51, 0.47], [-0.86, 0.39, 0.39], [-1.00, 0.25, 0.30], [-1.12, 0.19, 0.23],
        [-1.30, 0.23, 0.25], [-1.46, 0.58, 0.34], [-1.62, 0.98, 0.44],
      ];
      const interp = (y: number) => {
        for (let i = 0; i < profile.length - 1; i++) {
          const [y1, x1, z1] = profile[i], [y2, x2, z2] = profile[i + 1];
          if (y <= y1 && y >= y2) { const t = (y - y1) / (y2 - y1); return [x1 + (x2 - x1) * t, z1 + (z2 - z1) * t]; }
        }
        return [0.03, 0.03];
      };
      const g = (x: number, y: number, cx: number, cy: number, sx: number, sy: number) =>
        Math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2));
      const ROWS = 130, COLS = 110, pos: number[] = [], idx: number[] = [];
      for (let r = 0; r <= ROWS; r++) {
        const y = 1.18 - (r / ROWS) * 2.80;
        const [rx, rz] = interp(y);
        for (let c = 0; c <= COLS; c++) {
          const th = (c / COLS) * Math.PI * 2;
          let x = rx * Math.sin(th), z = rz * Math.cos(th);
          const front = Math.max(0, Math.cos(th)) ** 1.5;
          if (front > 0.01 && y < 0.75 && y > -1.05) {
            let dz = 0;
            dz += g(x, y, 0, 0.34, 0.40, 0.09) * 0.045;              // brow ridge
            dz -= g(x, y, 0.24, 0.20, 0.13, 0.085) * 0.085;          // eye sockets
            dz -= g(x, y, -0.24, 0.20, 0.13, 0.085) * 0.085;
            dz += g(x, y, 0, 0.02, 0.05, 0.30) * 0.16;               // nose bridge
            dz += g(x, y, 0, -0.26, 0.095, 0.085) * 0.19;            // nose tip
            dz -= g(x, y, 0.07, -0.35, 0.04, 0.03) * 0.05;           // nostrils
            dz -= g(x, y, -0.07, -0.35, 0.04, 0.03) * 0.05;
            dz += g(x, y, 0.36, -0.10, 0.15, 0.13) * 0.05;           // cheekbones
            dz += g(x, y, -0.36, -0.10, 0.15, 0.13) * 0.05;
            dz += g(x, y, 0, -0.56, 0.16, 0.04) * 0.07;              // lips
            dz += g(x, y, 0, -0.66, 0.14, 0.045) * 0.075;
            dz -= g(x, y, 0, -0.61, 0.18, 0.016) * 0.06;             // mouth line
            dz += g(x, y, 0, -0.94, 0.15, 0.09) * 0.06;              // chin
            z += dz * front;
          }
          pos.push(x, y, z);
        }
      }
      for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
        const a = r * (COLS + 1) + c, b = a + COLS + 1;
        idx.push(a, b, a + 1, b, b + 1, a + 1);
      }
      // --- Area-weighted surface sampling ---
      let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
      const tris: number[] = [], areas: number[] = []; let total = 0;
      const v = (i: number) => [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
      for (let i = 0; i < idx.length; i += 3) {
        const [a, b, c] = [v(idx[i]), v(idx[i + 1]), v(idx[i + 2])];
        const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        const area = 0.5 * Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]);
        tris.push(i); areas.push(area); total += area;
      }
      const COUNT = window.innerWidth < 700 ? 9000 : 21000;
      const P = new Float32Array(COUNT * 3), C = new Float32Array(COUNT * 3), base = new Float32Array(COUNT);
      for (let n = 0; n < COUNT; n++) {
        let pick = rnd() * total, ti = 0;
        while (pick > areas[ti]) { pick -= areas[ti]; ti++; }
        const i = tris[ti], [a, b, c] = [v(idx[i]), v(idx[i + 1]), v(idx[i + 2])];
        let r1 = rnd(), r2 = rnd(); if (r1 + r2 > 1) { r1 = 1 - r1; r2 = 1 - r2; }
        const x = a[0] + (b[0] - a[0]) * r1 + (c[0] - a[0]) * r2;
        const y = a[1] + (b[1] - a[1]) * r1 + (c[1] - a[1]) * r2;
        const z = a[2] + (b[2] - a[2]) * r1 + (c[2] - a[2]) * r2;
        P.set([x, y, z], n * 3);
        const socket = Math.max(g(x, y, 0.24, 0.20, 0.12, 0.08), g(x, y, -0.24, 0.20, 0.12, 0.08));
        const mouth = g(x, y, 0, -0.61, 0.17, 0.02);
        base[n] = Math.min(1, Math.max(0.04, 0.16 + z * 0.95 - socket * 0.75 - mouth * 0.65 + (rnd() - 0.5) * 0.06));
        if (rnd() < 0.012) base[n] = -1; // orange accent marker
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(P, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(C, 3));
      const mat = new THREE.PointsMaterial({ size: 0.021, vertexColors: true, transparent: true, opacity: 0.96, depthWrite: true });
      const points = new THREE.Points(geo, mat);
      points.position.y = window.innerWidth < 700 ? 0.05 : 0.52; points.scale.setScalar(0.78);
      scene.add(points);
      const paint = (dark: boolean) => {
        for (let n = 0; n < COUNT; n++) {
          if (base[n] < 0) { C.set([1, 0.39, 0.17], n * 3); continue; }
          const s = dark ? base[n] : Math.pow(Math.max(0.02, (1 - base[n]) * 0.85), 2.2);
          C.set([s, s, s * 0.98], n * 3);
        }
        geo.attributes.color.needsUpdate = true;
      };
      let lastDark: boolean | null = null, raf = 0, t = 0, visible = true;
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const io = new IntersectionObserver(e => { visible = e[0].isIntersecting; });
      io.observe(canvas);
      const onMove = (e: PointerEvent) => { state.current.px = e.clientX / window.innerWidth - 0.5; };
      window.addEventListener("pointermove", onMove);
      const resize = () => {
        const w = canvas.clientWidth, h = canvas.clientHeight;
        renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
      };
      resize(); window.addEventListener("resize", resize);
      const draw = () => {
        raf = requestAnimationFrame(draw);
        if (!visible || document.hidden) return;
        const { dark: dk, progress: pr, px } = state.current;
        if (dk !== lastDark) { paint(dk); lastDark = dk; }
        t += reduce ? 0 : 0.006;
        points.rotation.y = Math.sin(pr * Math.PI * 2) * 0.5 + px * 0.45 + Math.sin(t) * 0.06 - 0.18;
        points.rotation.x = Math.sin(t * 0.7) * 0.03;
        renderer.render(scene, camera);
        if (reduce) cancelAnimationFrame(raf);
      };
      draw();
      cleanup = () => {
        cancelAnimationFrame(raf); io.disconnect();
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("resize", resize);
        geo.dispose(); mat.dispose(); renderer.dispose();
      };
    })();
    return () => { disposed = true; cleanup(); };
  }, []);
  return <canvas ref={ref} className="p16-gl" aria-hidden="true" />;
}
