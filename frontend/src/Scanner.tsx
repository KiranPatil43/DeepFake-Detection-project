import { useEffect, useRef } from "react";

// Decorative point cloud. No source photo or biometric data.
export function Scanner() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, 480, 396);
    const sq = (x: number) => x * x;
    for (let row = -31; row <= 32; row++) {
      const y = row / 33;
      for (let col = -30; col <= 30; col++) {
        const u = col / 31;
        const x = u * Math.sqrt(1 - y * y) * (1 - Math.max(y, 0) * .25);
        const g = (a: number, b: number, w: number, h: number) =>
          Math.exp(-sq((Math.abs(x) - a) / w) - sq((y - b) / h));
        const z = Math.sqrt(1 - u * u) * Math.sqrt(1 - y * y)
          + .29 * g(0, .16, .18, .11) + .15 * g(0, .02, .105, .29)
          - .14 * g(.38, -.09, .22, .12) + .09 * g(.39, -.23, .29, .075)
          + .08 * g(.45, .17, .25, .17) + .08 * g(0, .46, .28, .095)
          - .08 * g(0, .44, .26, .022);
        const light = Math.max(.08, .85 * z - .25 * x - .55 * g(.38, -.1, .19, .055));
        ctx.fillStyle = x < 0 ? "rgba(84,216,255," + light + ")" : "rgba(201,154,255," + light + ")";
        ctx.beginPath();
        ctx.arc(210 + x * 136 + z * 49, 200 + y * 178 - z * 13, 1.1 + light * 1.15, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, []);
  return <div className="scan" aria-hidden="true"><canvas width={480} height={396} ref={ref} /><i /></div>;
}