// Run from frontend with node --test tests/decision.test.mjs. Synthetic contract cases only.
import assert from "node:assert/strict";
import { test, after } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const vite = await createServer({
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true, include: [] },
  appType: "custom",
});
after(async () => { await vite.close(); });
const { summarizeDecision } = await vite.ssrLoadModule("/src/decision.ts");
const { Report04 } = await vite.ssrLoadModule("/src/Report04.tsx");
const { buildPdf } = await vite.ssrLoadModule("/src/pdf.ts");

const base = {
  processing_status: "completed", media_type: "video", verdict: "inconclusive",
  reason: "threshold_not_validated", fake_score: 0.98, real_score: 0.02,
  warnings: [], timings_ms: {}, frame_samples: [], track_summaries: [], face_count: 1,
  crop_box: null, quality: null, explanation: null,
};
const complete = { experimental_label: "FAKE", margin: 0.05, cutoff: 0.05, validated: false,
  sifta_clips: 4, components: {deepfakeguard: 0.98, genconvit_ed: 0, sifta: 0.52} };
const advanced = (changes) => ({ ...base, ensemble: { ...complete, ...changes } });

for (const [name, input, engine, title, experimental] of [
  ["equal cutoff", advanced({}), "ensemble", "Likely fake", true],
  ["near boundary", advanced({ experimental_label: "REAL", margin: 0.0499999 }), "ensemble", "Likely real", true],
  ["missing prediction", advanced({experimental_label:null}), "ensemble", "Inconclusive", false],
  ["missing margin", advanced({margin:null}), "ensemble", "Inconclusive", false],
  ["wrong side", advanced({margin:-0.1}), "ensemble", "Inconclusive", false],
  ["nonfinite", advanced({cutoff:NaN}), "ensemble", "Inconclusive", false],
  ["missing score", advanced({components:{}}), "ensemble", "Inconclusive", false],
  ["short sequence", advanced({sifta_clips:2}), "ensemble", "Inconclusive", false],
  ["unknown label", advanced({experimental_label:"PENDING"}), "ensemble", "Inconclusive", false],
  ["no engine block", base, "ensemble", "Inconclusive", false],
  ["insufficient frames", {...advanced({}),reason:"insufficient_coverage"}, "ensemble", "Inconclusive", false],
  ["partial track with score", {...base,reason:"insufficient_coverage"}, "baseline", "Inconclusive", false],
  ["ambiguous face with score", {...base,reason:"ambiguous_tracking"}, "baseline", "Inconclusive", false],
  ["unexpected threshold status", {...base,verdict:"likely_real"}, "baseline", "Inconclusive", false],
  ["standard video", base, "baseline", "Inconclusive", false],
  ["standard photo", {...base, media_type:"image"}, "baseline", "Inconclusive", false],
  ["no face", {...base,media_type:"image",reason:"no_usable_face",fake_score:null,real_score:null}, "baseline", "Inconclusive", false],
  ["returned real", {...base,verdict:"likely_real",reason:"real_score_above_configured_threshold",real_score:0.98,fake_score:0.02}, "baseline", "Likely real", false],
  ["returned fake", {...base,verdict:"likely_fake",reason:"fake_score_above_configured_threshold"}, "baseline", "Likely fake", false],
  ["unknown verdict", {...base,verdict:"unknown"}, "baseline", "Inconclusive", false],
]) {
  test(name + " on screen and in PDF", async () => {
    const decision = summarizeDecision(input, engine);
    assert.equal(decision.title, title);
    assert.equal(decision.experimental, experimental);
    const html = renderToStaticMarkup(createElement(Report04, {result:input, engine,
      video:{current:null}, file:{name:"private-fixture.mp4",size:100,lastModified:0},
      stage:"media", videoTime:0, snapshot:null }));
    const pdf = await buildPdf(input,engine,null).text();
    assert.ok(pdf.startsWith("%PDF-"));
    assert.ok(!pdf.includes("private-fixture"));
    for (const body of [html,pdf]) {
      assert.ok(body.includes(title));
      assert.equal(body.includes("Experimental prediction"), experimental);
      if (experimental) assert.match(body,/Official verdict: Inconclusive/);
      if (title === "Inconclusive") assert.doesNotMatch(body,/Likely (real|fake)/);
    }
  });
}
test("failure never defaults to real", () => {
  assert.equal(summarizeDecision({...base,processing_status:"failed"}, "baseline").tone, "error");
});