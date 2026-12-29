import type { Sample } from "./api/analysis";
import { ChevronLeft, ChevronRight, Film } from "lucide-react";

type Props = {
  samples: Sample[];
  time: number;
  selected: number | null;
  choose: (index: number) => void;
  busy: boolean;
};

export function Timeline({samples, time, selected, choose, busy}: Props) {
  const timed = samples.flatMap((s,i) => typeof s.timestamp_seconds === "number" &&
    Number.isFinite(s.timestamp_seconds) ? [{i, t:s.timestamp_seconds}] : []);
  const nearest = timed.reduce((best, next) =>
    Math.abs(next.t - time) < Math.abs(best.t - time) ? next : best, timed[0]);
  const scored = samples.filter(s => s.fake_score != null).length;
  return <section className="timeline" aria-label="Frame explorer">
    <div className="tool-title"><h3><Film size={16} aria-hidden/> Frame explorer</h3>
      <span>{time.toFixed(2)} s</span></div>
    <p className="note">DeepfakeGuard · {scored} of {samples.length} samples scored</p>
    <div className="chart-shell">
      <span className="axis" aria-hidden="true"><b>1</b><b>0</b></span>
      <div className="tl-chart" role="group" aria-label="Raw scores in sample order">
        {samples.map((s,i) => {
          const skipped = s.fake_score == null;
          const tip = ["Sample " + (i+1), "frame " + s.frame_index,
            s.timestamp_seconds == null ? "time unavailable" : s.timestamp_seconds.toFixed(2) + " seconds",
            skipped ? "skipped" : "score " + s.fake_score?.toFixed(4)].join(", ");
          return <button type="button" className="tl-point" key={i} title={tip}
            disabled={busy} aria-pressed={i===selected} aria-label={tip}
            aria-current={nearest?.i===i ? "time" : undefined}
            onClick={()=>choose(i)}
            onKeyDown={event=>{
              const index = ({ArrowLeft:i-1,ArrowRight:i+1,Home:0,End:samples.length-1} as Record<string,number>)[event.key];
              if (index === undefined) return;
              event.preventDefault();
              if (!samples[index]) return;
              (event.currentTarget.parentElement?.children[index] as HTMLButtonElement)?.focus();
              choose(index);
            }}>
            {skipped ? <i className="gap-marker"/> : <i className="sample-stem"
              style={{height: Math.max(0, Math.min(1,s.fake_score ?? 0))*100 + "%"}}/>}
          </button>;
        })}
      </div>
    </div>
    <div className="chart-legend">
      <span><i/> Score</span><span><i/> Skipped</span>
      {!!nearest && <span><i/> Nearest to playback · {nearest.i+1}</span>}
    </div>
    <div className="tl-nav">
      <button type="button" disabled={busy || selected === null || selected === 0}
        onClick={() => selected !== null && choose(selected-1)} aria-label="Previous sampled frame">
        <ChevronLeft size={16} aria-hidden/> Previous</button>
      <button type="button" disabled={busy || (selected !== null && selected >= samples.length-1)}
        onClick={() => choose(selected === null ? 0 : selected+1)} aria-label="Next sampled frame">
        Next <ChevronRight size={16} aria-hidden/></button>
    </div>
  </section>;
}