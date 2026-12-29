import { useEffect, useState, type RefObject } from "react";
import type { Analysis } from "./api/analysis";
import { Heatmap } from "./Heatmap";

export interface FrameSnapshot { url: string; time: number; result: Analysis; }

type Props = {
  file: File; result: Analysis | null; video: RefObject<HTMLVideoElement | null>;
  snapshot: FrameSnapshot | null; stage: "media" | "frame";
  onStage: (s: "media" | "frame") => void; onVideoTime: (t: number) => void;
};

/** Single media stage: video stays mounted (position preserved) while a
 *  captured frame is shown; images and frames share the Heatmap renderer. */
export function Preview({ file, result, video, snapshot, stage, onStage, onVideoTime }: Props) {
  const [url, setUrl] = useState("");
  const [unavailable, setUnavailable] = useState(false);
  const isVideo = /\.mp4$/i.test(file.name);
  useEffect(() => {
    const src = URL.createObjectURL(file);
    setUrl(src); setUnavailable(false);
    return () => URL.revokeObjectURL(src);
  }, [file]);
  if (unavailable) return <div className="preview"><p>Preview unavailable in this browser.
    You can still try analysis.</p></div>;
  if (!url) return <div className="preview" />;
  return <div>
    {isVideo && snapshot && <div className="stage-tabs" role="group" aria-label="Media stage">
      <button type="button" className="chip" aria-pressed={stage === "media"}
        onClick={() => onStage("media")}>Video</button>
      <button type="button" className="chip" aria-pressed={stage === "frame"}
        onClick={() => onStage("frame")}>Frame at {snapshot.time.toFixed(2)} s</button>
    </div>}
    {isVideo ? <>
      <div className="preview" style={stage === "frame" && snapshot ? { display: "none" } : undefined}>
        <video ref={video} src={url} controls playsInline preload="metadata"
          onError={() => setUnavailable(true)}
          onTimeUpdate={e => onVideoTime(e.currentTarget.currentTime)}
          onSeeked={e => onVideoTime(e.currentTarget.currentTime)} />
      </div>
      {stage === "frame" && snapshot && <>
        <Heatmap key={snapshot.url} src={snapshot.url} alt={`Captured frame at ${snapshot.time.toFixed(2)} seconds`}
          cropBox={snapshot.result.explanation?.crop_box ?? snapshot.result.crop_box}
          deltas={snapshot.result.explanation?.deltas ?? null} />
        <p className="note">Separate Standard image analysis of the frame at
          {" "}{snapshot.time.toFixed(2)} s. It may select a different face. The video
          result stays unchanged.</p>
        <button type="button" className="chip" onClick={() => onStage("media")}>Back to video</button>
      </>}
    </> : <Heatmap key={url} src={url} alt="Selected upload"
        cropBox={result?.explanation?.crop_box ?? result?.crop_box ?? null}
        deltas={result?.explanation?.deltas ?? null} />}
  </div>;
}
