import assert from "node:assert/strict";
import { test, after } from "node:test";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false,
  cacheDir: "node_modules/.vite-analysis-test",
  server: { middlewareMode: true, hmr: false, ws: false, watch: null },
  optimizeDeps: { noDiscovery: true, include: [] }, appType: "custom",
});
after(async () => { await vite.close(); });
const { analyze } = await vite.ssrLoadModule("/src/api/analysis.ts");
const queued = { status: "queued", analysis_id: "unique" };
const done = { ...queued, status: "completed", result: {
  processing_status: "completed", media_type: "video", verdict: "inconclusive",
  real_score: null, fake_score: null, warnings: [], frame_samples: [], track_summaries: [], timings_ms: {},
} };
const offline = new TypeError("network");

function simulate(t, responses, mode = "normal") {
  const controller = new AbortController();
  const calls = [], phases = [], waits = [];
  const saved = { fetch: globalThis.fetch, window: globalThis.window };
  t.after(() => { Object.assign(globalThis, saved); });
  let expire;
  globalThis.window = {
    setTimeout(fn, ms) {
      waits.push(ms);
      if (ms >= 300000) expire = fn;
      else queueMicrotask(() => {
        if (mode === "timeout") expire();
        else if (mode === "stop") controller.abort();
        else fn();
      });
      return waits.length;
    },
    clearTimeout() {},
  };
  globalThis.fetch = async (url, init) => {
    calls.push([init.method, new URL(url).pathname, new URL(url).search]);
    const item = responses.shift();
    if (item instanceof Error) throw item;
    assert.ok(item, "extra network call");
    return Response.json(item);
  };
  const run = (engine = "ensemble") => analyze(new File(["x"], "example.MP4"), false,
    phase => phases.push(phase), controller, engine);
  return { run, calls, phases, waits, controller };
}

test("reconnect polls the original ID only and resets backoff", async t => {
  const {run,calls,phases,waits} = simulate(t, [queued, offline, offline,
    {...queued, status:"running"}, offline, done]);
  assert.deepEqual(await run(), done.result);
  assert.deepEqual(waits, [900000,450,1000,2000,450,1000]);
  assert.ok(phases.includes("Reconnecting") && phases.includes("Analyzing"));
  assert.equal(calls[0][0],"POST");
  assert.equal(calls[0][2],"?engine=ensemble");
  assert.ok(calls.slice(1).every(([method,path])=>method==="GET" && path.endsWith("/analyses/unique")));
});
test("bounded polling after disconnect", async t => {
  const {run,calls} = simulate(t,[queued, offline, offline, offline, offline]);
  await assert.rejects(run(), /Lost contact/);
  assert.equal(calls.length,5);
});
test("failed POST cannot duplicate an upload", async t => {
  const {run,calls} = simulate(t,[offline]);
  await assert.rejects(run(), /Could not reach/);
  assert.equal(calls.length,1);
});
test("job failure is terminal", async t => {
  const {run,calls} = simulate(t,[queued,{...queued,status:"failed",error:"sifta_timeout"}]);
  await assert.rejects(run(), /Advanced video model timed out/);
  assert.equal(calls.length,2);
});
test("deadline remains visible to the workspace", async t => {
  const {run,controller,waits} = simulate(t,[queued],"timeout");
  await assert.rejects(run("baseline"), /Timed out waiting/);
  assert.equal(controller.signal.aborted,false);
  assert.equal(waits[0],300000);
});
test("manual stop during polling", async t => {
  const {run,controller,calls} = simulate(t,[queued],"stop");
  await assert.rejects(run(), /Stopped waiting/);
  assert.equal(controller.signal.aborted,true);
  assert.equal(calls.length,1);
});
test("reject unrelated or wrong-media reports", async t => {
  const {run} = simulate(t,[queued,{...done,analysis_id:"other"},
    queued,{...done,result:{...done.result,media_type:"image"}}]);
  await assert.rejects(run(), /Unexpected response/);
  await assert.rejects(run(), /Unexpected response/);
});