// Browser integration test using a disposable Chromium profile on Windows.
// Run from the project root with both services running. No third-party packages.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import assert from 'node:assert/strict';

import { createHash } from 'node:crypto';
import { homedir } from 'node:os';

const base = 'http://127.0.0.1:5173';
const api = 'http://127.0.0.1:8000/api/v1';
const extended = process.argv.includes('--public');
const data = join(homedir(),'Deepfake-Evaluation','phase15_1_video');
function sha(buf) { return createHash('sha256').update(buf).digest('hex'); }
function clips() {
  const manifest = readFileSync(join(data, 'manifest.json'));
  assert.equal(sha(manifest), '44eb8cd18325272e638fcfdf3b4462d073c956bb2718a99f94140be8af1c1411');
  return JSON.parse(manifest).slice(0,2).map(item => {
    assert.match(item.file, /^[0-9a-f]+\.mp4$/);
    const video = resolve(data,item.file);
    assert.equal(sha(readFileSync(video)), item.sha);
    return video;
  });
}
const samples = extended ? clips() : [];
const chrome = ['C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(existsSync);
assert(chrome, 'Chrome or Edge required');


const profile = mkdtempSync(join(tmpdir(), 'trace-test-'));
const browser = spawn(chrome, ['--headless=new', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--disable-sync', '--user-data-dir=' + profile,
  '--remote-debugging-port=0', '--remote-debugging-address=127.0.0.1', 'about:blank'], {stdio: 'ignore'});
let ws;
async function until(fn, message, timeout = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    const value = await fn();
    if (value) return value;
    await wait(120);
  }
  throw Error('Timeout: ' + message);
}
try {
  const portFile = join(profile, 'DevToolsActivePort');
  await until(() => existsSync(portFile), 'Chrome startup', 12000);
  const port = Number(readFileSync(portFile, 'utf8').split('\n')[0]);
  const pages = await fetch('http://127.0.0.1:' + port + '/json/list').then(r => r.json());
  ws = new WebSocket(pages.find(p => p.type === 'page').webSocketDebuggerUrl);
  await until(() => ws.readyState === 1, 'Chrome connection');
  const calls = new Map();
  const posts = [], reads = [], exceptions = [];
  let id = 0;
  ws.onmessage = ({data}) => {
    const msg = JSON.parse(data);
    if (msg.method === 'Runtime.exceptionThrown') exceptions.push('browser exception');
    if (msg.method === 'Network.requestWillBeSent') {
      const {url,method} = msg.params.request;
      if (method==='POST') posts.push(url);
      if (method==='GET' && url.startsWith(api+'/analyses/')) reads.push(url);
    }
    const done = calls.get(msg.id);
    if (done) { calls.delete(msg.id); done(msg); }
  };
  function rpc(method, params = {}) {
    return new Promise((ok, fail) => {
      const key = ++id;
      const timer = setTimeout(() => fail(Error(method + ' timed out')), 12000);
      calls.set(key, msg => {
        clearTimeout(timer);
        if (msg.error) fail(Error(msg.error.message));
        else ok(msg.result);
      });
      ws.send(JSON.stringify({id:key,method,params}));
    });
  }
  async function js(expression) {
    const r = await rpc('Runtime.evaluate', {expression, returnByValue:true, awaitPromise:true, userGesture:true});
    if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description ?? 'Browser JS failed');
    return r.result.value;
  }
  const click = sel => js('document.querySelector(' + JSON.stringify(sel) + ').click()');
  const present = sel => js('!!document.querySelector(' + JSON.stringify(sel) + ')');
  await rpc('Network.enable');
  await rpc('Runtime.enable');
  await rpc('Page.enable');
  await rpc('Page.navigate', {url:base+'/'});
  await until(()=>present('a[href="/analyze"]'),'landing CTA');
  assert.equal(posts.length,0);
  await click('a[href="/analyze"]');
  await until(()=>present('.dot.online'), 'backend health');
  assert.equal(await js('location.pathname'),'/analyze');
  assert.equal(await present('.landing'),false);
  console.log('PASS landing and health');

  // Observe the real requests without replacing fetch or intercepting model outputs.
  const newFile = async () => {
    await click('.filebar .link');
    await until(()=>present('.drop'),'clear report');
  };
  const finished = async (timeout=30000) => {
    await until(()=>present('.verdict-box, .error'),'report',timeout);
    if (await present('.error')) throw Error(await js("document.querySelector('.error').innerText"));
  };
  const lastResult = async () => {
    const url = reads.at(-1);
    assert.ok(url?.startsWith(api+'/analyses/'));
    const response = await fetch(url);
    assert.equal(response.status,200);
    assert.match(response.headers.get('cache-control')||'',/no-store/);
    const job = await response.json();
    assert.equal(job.status,'completed', job.error);
    return job.result;
  };
  async function submit(engine, timeout) {
    const n=posts.length, m=reads.length;
    await until(()=>present('.setup .primary:enabled'),'file preview');
    await click('.setup .primary');
    await finished(timeout);
    assert.equal(posts.length,n+1,'one POST per analysis');
    assert.ok(reads.length>m);
    const url=new URL(posts.at(-1));
    assert.equal(url.origin+url.pathname,api+'/analyses');
    assert.equal(url.searchParams.get('engine'),engine);
    return lastResult();
  }
  async function checkMap() {
    await until(()=>js("document.querySelectorAll('.hm-overlay i').length===49"),'7 by 7 grid');
    await click('.hm-controls button:first-child');
    await until(async()=>!await present('.hm-overlay'),'original');
    await click('.hm-controls button:nth-child(3)');
    await until(()=>present('.hm-overlay .inspected'),'inspector');
  }
  async function verifyPdf(title) {
    // Chrome downloads into this test's temporary profile only.
    // Reports exported during the same minute can have identical filenames.
    const target = mkdtempSync(join(profile,'download-'));
    const {readdirSync} = await import('node:fs');
    await rpc('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:target});
    assert.equal(await present('.pdf-row input:checked'),false);
    await click('.pdf-row .primary');
    const name=await until(()=>readdirSync(target).find(n=>n.endsWith('.pdf')),'PDF for '+title);
    const pdf=readFileSync(join(target,name),'latin1');
    assert.ok(pdf.startsWith('%PDF-') && pdf.includes('%%EOF') && pdf.includes(title));
    assert.ok(!pdf.includes('/Subtype /Image'));
    for (const path of samples) assert.ok(!pdf.includes(path.split(/[\\/]/).at(-1)));
    assert.ok(!pdf.includes('still.png'));
    console.log('PASS text-only PDF',title);
  }
  async function video(path, advanced, expected) {
    const {root}=await rpc('DOM.getDocument');
    const {nodeId}=await rpc('DOM.querySelector',{nodeId:root.nodeId,selector:'input[type=file]'});
    await rpc('DOM.setFileInputFiles',{nodeId,files:[path]});
    await until(()=>present('.engine-select input:checked'),'mode');
    assert.equal(await js("document.querySelector('.engine-select input').checked"),true);
    if(!advanced) await click('.engine-select label:nth-of-type(2) input');
    const r=await submit(advanced?'ensemble':'baseline',180000);
    assert.equal(r.verdict,'inconclusive');
    assert.ok(Number.isFinite(r.fake_score));
    assert.equal(await js("document.querySelectorAll('.tl-point').length"),r.frame_samples.length);
    const title=await js("document.querySelector('.verdict-box h2').textContent");
    if(advanced){
      const e=r.ensemble;
      assert.equal(e.sifta_clips,4);
      assert.equal(e.cutoff,0.05);
      assert.equal(e.validated,false);
      for(const k of ['deepfakeguard','genconvit_ed','sifta']) assert.ok(Number.isFinite(e.components[k]), k);
      assert.equal(e.experimental_label,e.margin>=e.cutoff?'FAKE':'REAL');
      assert.equal(title,e.experimental_label==='FAKE'?'Likely fake':'Likely real');
      assert.ok(await js("document.querySelector('.decision-official').innerText.includes('Inconclusive')"));
      assert.ok(Math.abs(e.margin-expected)<1e-6,'Frozen fixture margin changed');
      console.log('PASS advanced',title,'margin',e.margin.toFixed(6),'seconds',(r.timings_ms.total_ms/1000).toFixed(2));
    } else {
      assert.equal(title,'Inconclusive');
      assert.ok(!r.ensemble);
      console.log('PASS standard video',r.frame_samples.length,'samples');
    }
    await verifyPdf(title);
    return r;
  }
  if(extended) {
    await video(samples[0],true,-0.22909573873599598);
    await newFile();
    await video(samples[1],true,0.05860454441963092);
    await newFile();
    const r=await video(samples[0],false);
    const i=r.frame_samples.findIndex(s=>s.fake_score!=null && s.timestamp_seconds>0);
    assert.ok(i>=0);
    const n=posts.length;
    await js("document.querySelectorAll('.tl-point')["+i+"].click()");
    await until(()=>js("document.querySelector('.tl-detail').textContent.includes('Showing the frame')"),'seek');
    assert.ok(Math.abs(await js("document.querySelector('video').currentTime")-r.frame_samples[i].timestamp_seconds)<.03);
    assert.equal(posts.length,n);
    await click('.media .heat-action');
    await until(()=>present('.inspector, .error'),'frame analysis');
    if(await present('.error'))throw Error(await js("document.querySelector('.error').textContent"));
    await checkMap();
    assert.equal(posts.length,n+1);
    assert.equal((await lastResult()).media_type,'image');
    assert.equal(await js("document.querySelector('.verdict-box h2').textContent"),'Inconclusive');
    await click('.stage-tabs button');
    await until(()=>present('.media video'),'return to video');
    // Capture the same decoded public frame in memory and submit it as a standalone image.
    await js(`(async()=>{
      const v=document.querySelector('video'), c=document.createElement('canvas');
      c.width=v.videoWidth; c.height=v.videoHeight;
      c.getContext('2d').drawImage(v,0,0);
      window.testStill=await new Promise(resolve=>c.toBlob(resolve,'image/png'));
    })()`);
    await newFile();
    await js(`(() => {
      const d=new DataTransfer();
      d.items.add(new File([window.testStill],'still.png',{type:'image/png'}));
      delete window.testStill;
      document.querySelector('.workspace').dispatchEvent(new DragEvent('drop',{dataTransfer:d,bubbles:true}));
    })()`);
    await until(()=>present('.setup .primary:enabled'),'photo');
    assert.ok(!await present('.engine-select'));
    const photo=await submit('baseline');
    assert.equal(photo.media_type,'image');
    assert.ok(Number.isFinite(photo.fake_score));
    await checkMap();
    await verifyPdf('Inconclusive');
    console.log('PASS timeline, frame explanation, PNG and text-only PDFs');
    await newFile();
  }
  for (const corrupt of [false,true]) {
    await js(`(async () => {
      const canvas = document.createElement('canvas');
      const blob = ${corrupt} ? new Blob(['bad']) : await new Promise(r => canvas.toBlob(r));
      const d = new DataTransfer();
      d.items.add(new File([blob], 'blank.png', {type:'image/png'}));
      document.querySelector('.workspace').dispatchEvent(new DragEvent('drop',{dataTransfer:d,bubbles:true}));
    })()`);
    await until(() => present('.setup .primary:enabled'), 'drop');
    await click('.output .primary');
    if (corrupt) {
      await until(() => present('.error'), 'invalid upload');
      assert.equal(await present('.report04'),false);
      console.log('PASS corrupt image shows error');
    } else {
      await finished();
      const blank=await lastResult();
      assert.equal(blank.reason,'no_usable_face');
      assert.equal(blank.fake_score,null);
      assert.equal(await js("document.querySelector('.verdict-box h2').textContent"),'Inconclusive');
      console.log('PASS no-face image returns no score');
      await click('.filebar .link');
    }
  }
  assert.deepEqual(exceptions,[]);
  console.log('PASS live browser checks, submissions:',posts.length);
} finally {
  if (ws?.readyState === 1) {
    ws.send(JSON.stringify({id:999999,method:'Browser.close'}));
    await wait(500);
    ws.close();
  }
  for (let i = 0; i < 20 && browser.exitCode === null; i++) await wait(100);
  if (browser.exitCode === null) { browser.kill(); await wait(800); }
  try {
    rmSync(profile,{recursive:true, force:true, maxRetries:8,retryDelay:250});
  } catch (err) {
    console.warn('Temporary test profile still locked:', err.code);
  }
}