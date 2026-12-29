import { useMemo, useState } from "react";
import { Link } from "react-router";
import { motion, useReducedMotion } from "motion/react";
import { ArrowUpRight, ChevronDown } from "lucide-react";

// The landing page uses original illustrations and aggregate research results.
// Keep the earlier two-model benchmark separate from the Advanced pilot.

const wrap = "mx-auto max-w-[1600px] px-[5%] md:px-[6%]";
const eyebrow = "text-[11px] font-medium tracking-[0.22em] text-[#555560] uppercase";
const h2 = "mt-4 text-[clamp(2rem,4.4vw,3.6rem)] leading-[1.02] font-medium tracking-[-0.035em]";
const body = "leading-relaxed text-[#555560]";
const focus = "focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#7251D4]";

function Portrait({ edited, label }: { edited: boolean; label: string }) {
  // Original fictional adult portrait illustration, shared viewBox/framing.
  // Edited variant: brows raised/thinned, nose contour narrowed.
  return (
    <svg viewBox="0 0 400 480" role="img" aria-label={label} className="h-full w-full">
      <rect width="400" height="480" fill="#EFEDF7" />
      <circle cx="200" cy="215" r="150" fill="#E2DCF5" />
      <path d="M70,480 Q90,380 200,372 Q310,380 330,480 Z" fill="#7251D4" opacity="0.85" />
      <path d="M168,330 h64 v58 q-32,20 -64,0 Z" fill="#E8B48F" />
      <ellipse cx="200" cy="215" rx="92" ry="118" fill="#F2C39B" />
      <path d="M108,205 Q100,80 200,72 Q300,80 292,205 Q288,120 200,112 Q112,120 108,205Z" fill="#2E2438" />
      <ellipse cx="106" cy="222" rx="13" ry="24" fill="#E8B48F" />
      <ellipse cx="294" cy="222" rx="13" ry="24" fill="#E8B48F" />
      {edited ? (
        <>
          <path d="M138,182 Q162,168 188,180" stroke="#2E2438" strokeWidth="4" fill="none" strokeLinecap="round" />
          <path d="M212,180 Q238,168 262,182" stroke="#2E2438" strokeWidth="4" fill="none" strokeLinecap="round" />
        </>
      ) : (
        <>
          <path d="M136,190 Q162,178 190,188" stroke="#2E2438" strokeWidth="7" fill="none" strokeLinecap="round" />
          <path d="M210,188 Q238,178 264,190" stroke="#2E2438" strokeWidth="7" fill="none" strokeLinecap="round" />
        </>
      )}
      <ellipse cx="163" cy="212" rx="17" ry="9" fill="#fff" />
      <ellipse cx="237" cy="212" rx="17" ry="9" fill="#fff" />
      <circle cx="163" cy="212" r="6.5" fill="#3A2B4F" />
      <circle cx="237" cy="212" r="6.5" fill="#3A2B4F" />
      {edited ? (
        <path d="M200,222 Q206,258 196,272 Q204,280 216,274" stroke="#C98A5E" strokeWidth="4" fill="none" strokeLinecap="round" />
      ) : (
        <path d="M200,220 Q212,258 192,274 Q200,284 218,276" stroke="#C98A5E" strokeWidth="5" fill="none" strokeLinecap="round" />
      )}
      <path d="M168,312 Q200,298 232,312 Q200,334 168,312Z" fill="#B45A6B" />
      <path d="M168,312 Q200,318 232,312" stroke="#8E3F4E" strokeWidth="3" fill="none" />
      <ellipse cx="138" cy="268" rx="20" ry="12" fill="#E89B7A" opacity="0.45" />
      <ellipse cx="262" cy="268" rx="20" ry="12" fill="#E89B7A" opacity="0.45" />
    </svg>
  );
}

function Challenge() {
  const [round, setRound] = useState(0);
  const [choice, setChoice] = useState<null | "A" | "B">(null);
  const [revealed, setRevealed] = useState(false);
  const [split, setSplit] = useState(50);
  // Assignment fixed per round (seeded), stable across re-renders/resizes.
  const editedSide = useMemo<"A" | "B">(() => ((round * 2654435761) % 2 === 0 ? "B" : "A"), [round]);
  const done = choice !== null || revealed;
  const pick = (s: "A" | "B") => { if (!done) setChoice(s); };
  const replay = () => { setRound((r) => r + 1); setChoice(null); setRevealed(false); setSplit(50); };
  return (
    <section id="challenge" className={`${wrap} scroll-mt-24 py-24 md:py-32`}>
      <div className="grid grid-cols-12 gap-8">
        <div className="col-span-12 md:col-span-5">
          <p className={eyebrow}>Interactive example · Illustrated example</p>
          <h2 className={h2}>Which portrait was edited?</h2>
          <p className={`${body} mt-5 max-w-[44ch]`}>Choose A or B. Then slide between the two frames to see what changed. This is an illustration of a visual edit, not a genuine deepfake or a model test.</p>
          <a href="#method" className={`mt-6 inline-flex min-h-11 items-center text-[15px] font-medium underline decoration-[#c9c9d1] underline-offset-8 hover:text-[#7251D4] ${focus}`}>Skip to how it works</a>
          <p aria-live="polite" className="mt-6 min-h-12 text-[17px] font-medium">
            {choice ? `${editedSide} was the edited illustration. You chose ${choice}. ${choice === editedSide ? "Well spotted." : "The brows and nose contour were changed."}` :
              revealed ? `${editedSide} was the edited illustration. The brows were raised and thinned, and the nose contour narrowed.` : ""}
          </p>
          {done && (
            <button type="button" onClick={replay} className={`mt-2 min-h-11 rounded-full border border-[#151519] px-6 font-medium transition hover:bg-[#151519] hover:text-white ${focus}`}>Try again</button>
          )}
          {!done && (
            <button type="button" onClick={() => setRevealed(true)} className={`mt-2 min-h-11 rounded-full border border-[#151519] px-6 font-medium transition hover:bg-[#151519] hover:text-white ${focus}`}>Reveal and compare</button>
          )}
        </div>
        <div className="col-span-12 md:col-span-7">
          {!done ? (
            <div className="grid grid-cols-2 gap-4 md:gap-6">
              {(["A", "B"] as const).map((s) => (
                <button key={s} type="button" onClick={() => pick(s)} aria-label={`Choose portrait ${s}`}
                  className={`group overflow-hidden rounded-[24px] border border-[#E4E4E8] text-left transition hover:border-[#7251D4] ${focus}`}>
                  <div className="aspect-[5/6]"><Portrait edited={editedSide === s} label={`Portrait ${s}`} /></div>
                  <span className="flex min-h-11 items-center justify-between px-5 py-3 text-lg font-medium">{s}<ArrowUpRight size={18} aria-hidden="true" className="transition group-hover:text-[#7251D4]" /></span>
                </button>
              ))}
            </div>
          ) : (
            <div>
              <div className="relative aspect-[5/4] overflow-hidden rounded-[24px] border border-[#E4E4E8] md:aspect-[16/10]">
                <div className="absolute inset-0"><Portrait edited={false} label="Original illustration" /></div>
                <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${split}%)` }}>
                  <Portrait edited label="Edited illustration" />
                </div>
                <span className="absolute top-4 left-4 rounded-full bg-white/85 px-3 py-1 text-xs font-medium">Original</span>
                <span className="absolute top-4 right-4 rounded-full bg-white/85 px-3 py-1 text-xs font-medium">Edited</span>
                <div aria-hidden="true" className="absolute inset-y-0 w-0.5 bg-[#151519]" style={{ left: `${split}%` }}>
                  <span className="absolute top-1/2 left-1/2 grid h-11 w-11 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-[#151519] text-white">↔</span>
                </div>
                <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(Number(e.target.value))}
                  aria-label="Comparison split between original and edited illustration"
                  aria-valuetext={`${split}% edited illustration visible`}
                  className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0 [touch-action:pan-y]" />
              </div>
              <div className="mt-4 flex flex-wrap gap-3">
                <button type="button" onClick={() => setSplit(0)} className={`min-h-11 rounded-full border border-[#E4E4E8] px-5 font-medium hover:border-[#151519] ${focus}`}>Show original</button>
                <button type="button" onClick={() => setSplit(100)} className={`min-h-11 rounded-full border border-[#E4E4E8] px-5 font-medium hover:border-[#151519] ${focus}`}>Show edited</button>
                <button type="button" onClick={() => setSplit(50)} className={`min-h-11 rounded-full border border-[#E4E4E8] px-5 font-medium hover:border-[#151519] ${focus}`}>Reset split</button>
              </div>
              <p className={`${body} mt-5`}>The edit raised and thinned both brows and narrowed the nose contour; lighting, framing and background stayed identical. This example uses two versions to show the difference. TRACE needs just one file to run an analysis.</p>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

const STEPS = [
  { n: "01", t: "Choose one file", d: "Start with a supported photo or video. You do not need an original to compare it with." },
  { n: "02", t: "Find the face", d: "TRACE looks for usable face regions. With video, it examines selected frames." },
  { n: "03", t: "Examine the details", d: "The active detector checks the selected regions for visual patterns associated with manipulation." },
  { n: "04", t: "Read the result", d: "Review the signal alongside any quality warnings. Limited usable footage can leave the result inconclusive." },
];
const NODES = ["Input", "Face selection", "Detector", "Result"];

function MethodVisual({ step, mode }: { step: number; mode: "image" | "video" }) {
  return (
    <svg viewBox="0 0 520 340" role="img" aria-label="Illustrative diagram of the analysis steps" className="h-full w-full">
      <rect width="520" height="340" rx="24" fill="#F2F2F4" />
      {mode === "video" && [0, 1, 2].map((i) => (
        <rect key={i} x={70 + i * 26} y={52 - i * 10} width="300" height="220" rx="16" fill="none" stroke="#C9C2E8" strokeWidth="2" />
      ))}
      <rect x="70" y="52" width="300" height="220" rx="16" fill="#EFEDF7" stroke="#D8D2F0" />
      <ellipse cx="220" cy="150" rx="62" ry="80" fill="#E2DCF5" />
      <circle cx="196" cy="138" r="6" fill="#7251D4" /><circle cx="244" cy="138" r="6" fill="#7251D4" />
      <path d="M196,196 Q220,210 244,196" stroke="#7251D4" strokeWidth="4" fill="none" strokeLinecap="round" />
      {step >= 1 && <rect x="148" y="58" width="144" height="184" fill="none" stroke="#7251D4" strokeWidth="3" strokeDasharray="8 6" rx="8" />}
      {step >= 2 && (
        <g stroke="#9A7FE0" strokeWidth="1.4">
          {Array.from({ length: 7 }, (_, i) => <line key={`v${i}`} x1={166 + i * 18} y1="66" x2={166 + i * 18} y2="234" />)}
          {Array.from({ length: 9 }, (_, i) => <line key={`h${i}`} x1="156" y1={76 + i * 19} x2="284" y2={76 + i * 19} />)}
        </g>
      )}
      {step >= 3 && (
        <g>
          <rect x="392" y="72" width="96" height="180" rx="12" fill="#fff" stroke="#E4E4E8" />
          <rect x="408" y="94" width="64" height="10" rx="5" fill="#151519" />
          <rect x="408" y="122" width="64" height="7" rx="3.5" fill="#C9C9D1" />
          <rect x="408" y="140" width="48" height="7" rx="3.5" fill="#C9C9D1" />
          <rect x="408" y="176" width="64" height="26" rx="13" fill="#7251D4" />
        </g>
      )}
      <text x="70" y="308" fontSize="13" fill="#555560">{mode === "video" ? "Illustrative · sampled video frames" : "Illustrative · single image"}</text>
    </svg>
  );
}

function Method() {
  const [step, setStep] = useState(0);
  const [mode, setMode] = useState<"image" | "video">("video");
  return (
    <section id="method" className={`${wrap} scroll-mt-24 border-t border-[#E4E4E8] py-24 md:py-32`}>
      <p className={eyebrow}>How TRACE works</p>
      <h2 className={h2}>One file in.<br />A careful signal out.</h2>
      <div className="mt-12 grid grid-cols-12 gap-8">
        <div className="col-span-12 md:col-span-5">
          <div role="tablist" aria-label="Method steps" className="flex flex-col">
            {STEPS.map((s, i) => (
              <button key={s.n} role="tab" aria-selected={step === i} type="button" onClick={() => setStep(i)}
                className={`border-t border-[#E4E4E8] py-5 text-left transition ${focus} ${step === i ? "" : "opacity-55 hover:opacity-90"}`}>
                <span className="text-sm font-medium text-[#7251D4]">{s.n}</span>
                <span className="ml-4 text-xl font-medium tracking-tight">{s.t}</span>
                {step === i && <span className={`${body} mt-2 block max-w-[46ch]`}>{s.d}</span>}
              </button>
            ))}
          </div>
          <div className="mt-6 inline-flex rounded-full border border-[#E4E4E8] p-1" role="group" aria-label="Image or video explanation">
            {(["image", "video"] as const).map((m) => (
              <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}
                className={`min-h-11 rounded-full px-5 font-medium capitalize transition ${focus} ${mode === m ? "bg-[#151519] text-white" : "hover:text-[#7251D4]"}`}>{m}</button>
            ))}
          </div>
          <p className={`${body} mt-4 max-w-[46ch]`}>{mode === "image"
            ? "An image is examined as a single face crop."
            : "A video is sampled across its duration; usable face frames are examined and combined, so one odd frame does not decide the result."}</p>
        </div>
        <div className="col-span-12 md:col-span-7">
          <div className="aspect-[52/34]"><MethodVisual step={step} mode={mode} /></div>
          <ol aria-label="System architecture" className="mt-8 flex flex-col gap-3 sm:flex-row sm:items-center">
            {NODES.map((n, i) => (
              <li key={n} className="flex items-center gap-3">
                <span className={`rounded-full px-4 py-2.5 text-sm font-medium transition ${step === i ? "bg-[#7251D4] text-white" : "bg-[#F2F2F4] text-[#555560]"}`}>{n}</span>
                {i < NODES.length - 1 && <span aria-hidden="true" className="text-[#C9C9D1]">→</span>}
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}

const MODELS = [
  { n: "01", name: "DeepfakeGuard V2", mode: "Active detector · image + video", short: "Examines an individual face crop for manipulation patterns; video frames are sampled and combined.",
    long: "DeepfakeGuard scores each usable face crop. Standard video analysis combines scores from the primary track. In Advanced mode, this model contributes one of three signals. A raw score alone cannot establish authenticity." },
  { n: "02", name: "GenConViT-ED", mode: "Ensemble component · video", short: "A second video model whose score feeds the backend ensemble classifier alongside DeepfakeGuard and SIFTA.",
    long: "Runtime-tested and integrated into the backend ensemble engine, where its score contributes to the fused margin. Its output-label interpretation is source-supported but still provisional, and it is one network of a two-network design, so published ensemble figures do not apply here." },
  { n: "03", name: "SIFTA", mode: "Ensemble component · video only", short: "Reads groups of face frames together, so movement over time informs the signal.",
    long: "SIFTA examines short sequences of face frames. Advanced video analysis combines its signal with DeepfakeGuard and GenConViT. Standard mode uses DeepfakeGuard alone." },
];

function Models() {
  return (
    <section id="models" className={`${wrap} scroll-mt-24 border-t border-[#E4E4E8] py-24 md:py-32`}>
      <p className={eyebrow}>Meet the models</p>
      <h2 className={h2}>Three models.<br />Two analysis modes.</h2>
      <p className={`${body} mt-5 max-w-[58ch]`}>Photos use Standard. Videos offer Standard or Advanced (experimental). The benchmark below evaluated an earlier two-model video system.</p>
      <div className="mt-14 grid gap-6 md:grid-cols-3">
        {MODELS.map((m) => (
          <article key={m.n} className="rounded-[28px] border border-[#E4E4E8] p-8 transition hover:border-[#C9C2E8]">
            <div className="flex items-start justify-between">
              <span className="text-[64px] leading-none font-medium tracking-[-0.04em] text-[#E2DCF5]">{m.n}</span>
              <ArrowUpRight size={20} aria-hidden="true" className="text-[#9A7FE0]" />
            </div>
            <h3 className="mt-6 text-2xl font-medium tracking-tight">{m.name}</h3>
            <p className="mt-1 text-sm font-medium text-[#7251D4]">{m.mode}</p>
            <p className={`${body} mt-4`}>{m.short}</p>
            <details className="group mt-5">
              <summary className={`flex min-h-11 cursor-pointer list-none items-center gap-2 font-medium ${focus}`}>
                More detail <ChevronDown size={16} aria-hidden="true" className="transition group-open:rotate-180" />
              </summary>
              <p className={`${body} mt-2`}>{m.long}</p>
            </details>
          </article>
        ))}
      </div>
    </section>
  );
}

function Research() {
  return (
    <section id="research" className={`${wrap} scroll-mt-24 py-24 md:py-32`}>
      <div className="rounded-[32px] bg-[#151519] p-8 text-white md:p-14">
        <p className="text-[11px] font-medium tracking-[0.22em] text-[#B9A8F0] uppercase">Earlier benchmark · two models</p>
        <h2 className="mt-4 max-w-[20ch] text-[clamp(2rem,4.4vw,3.6rem)] leading-[1.02] font-medium tracking-[-0.035em]">172 of 200 held-out videos classified correctly.</h2>
        <p className="mt-5 max-w-[62ch] leading-relaxed text-[#C9C9D1]">
          The Phase 07 benchmark evaluated the two-model ensemble (DeepfakeGuard + SIFTA)
          on 200 held-out RTFS-10k videos — 100 original, 100 face-swapped, never used for tuning.
          It scored 198 of 200 (99% coverage) and classified <strong className="text-white">172 correctly (86% overall accuracy)</strong>,
          with 87% recall and 85% specificity. Accuracy, coverage and AUC measure different things;
          none is a guarantee for an individual upload, and this benchmark does not establish an accuracy rate for the current three-model upload path.
        </p>
        <div className="mt-10 grid gap-8 sm:grid-cols-3">
          {[["86%", "overall accuracy · 172 of 200 correct"], ["99%", "coverage · 198 of 200 scored"], ["0.939", "ROC-AUC on scored videos"]].map(([v, l]) => (
            <div key={l} className="border-t border-white/15 pt-5">
              <span className="text-[44px] leading-none font-medium tracking-[-0.03em]">{v}</span>
              <span className="mt-2 block text-sm text-[#C9C9D1]">{l}</span>
            </div>
          ))}
        </div>
        <p className="mt-8 max-w-[68ch] leading-relaxed text-[#C9C9D1]">
          <strong className="text-white">Advanced mode today.</strong> In a separate pilot of 36 videos,
          the three-model system classified 27 correctly, flagged four originals, missed four face swaps
          and gave no prediction for one video. The two tests used different footage, so their percentages
          cannot tell us whether adding a model improved performance.
        </p>
        <details className="group mt-10">
          <summary className={`flex min-h-11 cursor-pointer list-none items-center gap-2 font-medium ${focus}`}>
            How we measured this <ChevronDown size={16} aria-hidden="true" className="transition group-open:rotate-180" />
          </summary>
          <p className="mt-3 max-w-[68ch] leading-relaxed text-[#C9C9D1]">
            100 source-disjoint pairs (50 InSwapper, 50 UniFace) from the public RTFS-10k dataset,
            screened before download and sealed until the run. Each video was classified once by the frozen
            two-model ensemble at a fixed margin cutoff; unscored videos count against accuracy.
            Recall 87% (87 of 100 manipulated flagged), specificity 85% (85 of 100 originals cleared),
            precision 86.1%, F1 86.6%, average precision 0.947. Balanced classes and two generators limit
            generalisation. Earlier development cohorts are reported separately: DeepfakeGuard alone ranked
            90 of 100 Group A pairs correctly but caught only 10 of 100 manipulated videos at about 5% false
            alarms; adding GenConViT raised Group A development accuracy from 181 to 185 of 200 (exploratory,
            not held-out). Results are video-only and do not transfer automatically to photos.
          </p>
        </details>
      </div>
    </section>
  );
}

const FAQS = [
  ["Why is one file enough?", "The detector looks for visual patterns inside the face itself, so no original is needed for comparison. An original can help a human judge context, but the analysis runs on the single file you provide."],
  ["Why can a prediction appear beside an inconclusive verdict?", "Advanced mode can suggest likely real or likely fake. Its decision threshold still needs broader validation, so the official verdict remains inconclusive. Standard mode shows raw scores. Too little usable footage can prevent a prediction altogether."],
  ["Is audio analysed?", "No. TRACE examines faces in images and sampled video frames only. It says nothing about voices, lip-sync or metadata."],
  ["What happens to my uploaded file?", "Analysis runs on the local backend on this machine, not in your browser and not on a remote service. Uploads are removed after analysis. Treat that as local processing, not an absolute privacy guarantee."],
];

function Limits() {
  return (
    <section id="limits" className={`${wrap} scroll-mt-24 border-t border-[#E4E4E8] py-24 md:py-32`}>
      <div className="grid grid-cols-12 gap-8">
        <div className="col-span-12 md:col-span-5">
          <p className={eyebrow}>Privacy and responsible use</p>
          <h2 className={h2}>A clue,<br />not a verdict.</h2>
          <p className="mt-6 max-w-[42ch] text-[17px] leading-relaxed font-medium">
            Use the result as one clue. Check the source and context before drawing conclusions about a person or a recording.
          </p>
        </div>
        <div className="col-span-12 md:col-span-7">
          {FAQS.map(([q, a]) => (
            <details key={q} className="group border-t border-[#E4E4E8] py-2 last:border-b">
              <summary className={`flex min-h-11 cursor-pointer list-none items-center justify-between gap-4 py-3 text-lg font-medium tracking-tight ${focus}`}>
                {q}<ChevronDown size={18} aria-hidden="true" className="shrink-0 transition group-open:rotate-180" />
              </summary>
              <p className={`${body} max-w-[62ch] pb-4`}>{a}</p>
            </details>
          ))}
        </div>
      </div>
    </section>
  );
}

function Closing() {
  const reduce = useReducedMotion();
  return (
    <section className={`${wrap} pb-10`}>
      <motion.div initial={reduce ? false : { opacity: 0, y: 24 }} whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-60px" }} transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
        className="relative overflow-hidden rounded-[36px] bg-[#EFEDF7] px-8 py-20 text-center md:py-28">
        <svg aria-hidden="true" viewBox="0 0 600 300" className="pointer-events-none absolute -right-24 -bottom-32 w-[520px] opacity-50">
          {Array.from({ length: 14 }, (_, i) => (
            <ellipse key={i} cx="300" cy="300" rx={60 + i * 26} ry={44 + i * 19} fill="none" stroke="#9A7FE0" strokeWidth="1.2" opacity={0.55 - i * 0.03} />
          ))}
        </svg>
        <h2 className="relative text-[clamp(2.4rem,5.4vw,4.6rem)] leading-[1.0] font-medium tracking-[-0.04em]">Have a file you<br />want to check?</h2>
        <p className={`${body} relative mt-5`}>Start with one photo or video.</p>
        <Link to="/analyze" className={`group relative mt-9 inline-flex min-h-12 items-center gap-2 rounded-full bg-[#151519] px-8 font-medium text-white transition duration-300 hover:-translate-y-0.5 hover:bg-[#7251D4] active:scale-[0.98] ${focus}`}>
          Analyse media <ArrowUpRight size={17} aria-hidden="true" className="transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
        </Link>
      </motion.div>
      <footer className="flex flex-wrap items-center gap-x-8 gap-y-3 py-10 text-sm text-[#555560]">
        <span className="font-semibold tracking-[0.18em] text-[#151519] uppercase">Trace</span>
        <a href="#challenge" className={`min-h-11 content-center hover:text-[#7251D4] ${focus}`}>Challenge</a>
        <a href="#method" className={`min-h-11 content-center hover:text-[#7251D4] ${focus}`}>How it works</a>
        <a href="#models" className={`min-h-11 content-center hover:text-[#7251D4] ${focus}`}>Models</a>
        <a href="#research" className={`min-h-11 content-center hover:text-[#7251D4] ${focus}`}>Research</a>
        <a href="#limits" className={`min-h-11 content-center hover:text-[#7251D4] ${focus}`}>Limits</a>
        <a href="#overview" className={`ml-auto min-h-11 content-center font-medium text-[#151519] hover:text-[#7251D4] ${focus}`}>Back to top ↑</a>
      </footer>
    </section>
  );
}

export default function Story() {
  return (
    <>
      <Challenge />
      <Method />
      <Models />
      <Research />
      <Limits />
      <Closing />
    </>
  );
}
