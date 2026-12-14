import { DISHES, decodeEmbeddings, scoreDish } from './data.js';

const TEXT_EMBEDDINGS = decodeEmbeddings();

const $ = (id) => document.getElementById(id);

const CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
const MODEL = 'Xenova/mobileclip_s0';
const CACHE_KEY = 'ppcam:v1';

const state = {
  meal: 'lunch',
  screen: 'idle',
  photo: null,        // objectURL of the captured plate
  photoBlob: null,
  result: null,
  model: 'idle',      // idle | loading | ready | failed
  timing: null,
};

/* ---------- helpers ---------- */

const MEAL_LABEL = { breakfast: 'Breakfast', lunch: 'Lunch', dinner: 'Dinner' };
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function mealNow(d = new Date()) {
  const h = d.getHours() + d.getMinutes() / 60;
  if (h < 10.5) return 'breakfast';
  if (h < 16) return 'lunch';
  return 'dinner';
}

function candidates(meal = state.meal) {
  const key = meal === 'breakfast' ? 'breakfast' : 'main';
  return DISHES.filter((d) => d.meal === key);
}

function softmax(xs) {
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

function band(score) { return score >= 60 ? 'good' : score >= 35 ? 'mid' : 'low'; }

function show(name) {
  state.screen = name;
  for (const s of ['idle', 'cam', 'busy', 'result', 'pick', 'voice']) {
    const el = $('s-' + s);
    if (el) el.hidden = s !== name;
  }
  window.scrollTo({ top: 0 });
}

function setStatus(t) { $('modelStatus').textContent = t; }

/* ---------- the model ---------- */

let lib = null;
let processor = null;
let vision = null;
let loadPromise = null;

async function ensureModel() {
  if (loadPromise) return loadPromise;
  loadPromise = (async () => {
    state.model = 'loading';
    const t0 = performance.now();
    try {
      setStatus('Loading matcher…');
      lib = await import(`${CDN}/dist/transformers.min.js`);
      lib.env.allowLocalModels = false;
      lib.env.useBrowserCache = true;

      processor = await lib.AutoProcessor.from_pretrained(MODEL);

      const opts = (dtype) => ({
        dtype,
        device: 'wasm',
        progress_callback: (p) => {
          if (p.status === 'progress' && p.total > 100000) {
            const pct = Math.round((p.loaded / p.total) * 100);
            $('pbar').hidden = false;
            $('pbarFill').style.width = pct + '%';
            setStatus(`Getting the matcher ready · ${(p.loaded / 1e6).toFixed(1)} of ${(p.total / 1e6).toFixed(1)} MB (${pct}%)`);
          }
        },
      });
      try {
        vision = await lib.CLIPVisionModelWithProjection.from_pretrained(MODEL, opts('fp16'));
      } catch (e) {
        vision = await lib.CLIPVisionModelWithProjection.from_pretrained(MODEL, opts('fp32'));
      }
      state.model = 'ready';
      state.timing = { ...(state.timing || {}), modelMs: Math.round(performance.now() - t0) };
      $('pbar').hidden = true;
      setStatus('Matcher ready · scans on this phone, even offline');
      return true;
    } catch (e) {
      console.warn('matcher unavailable', e);
      state.model = 'failed';
      $('pbar').hidden = true;
      setStatus('Matching is off here. Pick your dish — it works the same.');
      return false;
    }
  })();
  return loadPromise;
}

async function classify(blob) {
  const t0 = performance.now();
  const img = await lib.RawImage.fromBlob(blob);
  const inputs = await processor(img);
  const out = await vision(inputs);

  const raw = Array.from(out.image_embeds.data);
  let n = 0;
  for (const x of raw) n += x * x;
  n = Math.sqrt(n) || 1;
  const iv = raw.map((x) => x / n);

  const cands = candidates();
  const logits = cands.map((d) => {
    const vecs = TEXT_EMBEDDINGS[d.id];
    let sum = 0;
    for (const e of vecs) {
      let dot = 0;
      for (let i = 0; i < e.length; i++) dot += iv[i] * e[i];
      sum += dot;
    }
    return (sum / vecs.length) * 100;
  });
  const probs = softmax(logits);
  const ranked = cands.map((d, i) => ({ dish: d, p: probs[i] })).sort((a, b) => b.p - a.p);
  return { ranked, ms: performance.now() - t0 };
}

/* ---------- camera ---------- */

let stream = null;
const video = $('video');

async function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    state.useFile = true; $('filePick').hidden = false; $('hint').textContent = 'No camera here — choose a photo instead.';
    return pickFile();
  }
  try {
    const p = navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 1280 } },
      audio: false,
    });
    const timeout = new Promise((_, rej) => setTimeout(() => rej(new Error('camera timeout')), 9000));
    stream = await Promise.race([p, timeout]);
    video.srcObject = stream;
    await video.play().catch(() => {});
    show('cam');
  } catch (e) {
    console.warn('camera unavailable', e);
    stopStream();
    state.useFile = true;
    $('hint').textContent = 'No camera here — choose a photo instead.';
    $('filePick').hidden = false;
    show('idle');
  }
}

function stopStream() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.srcObject = null;
}

function grabFrame() {
  const vw = video.videoWidth || 720;
  const vh = video.videoHeight || 720;
  const side = Math.min(vw, vh);
  const c = document.createElement('canvas');
  c.width = 640; c.height = 640;
  const ctx = c.getContext('2d');
  ctx.drawImage(video, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, 640, 640);
  return new Promise((res) => c.toBlob(res, 'image/jpeg', 0.9));
}

function pickFile() {
  $('fileIn').value = '';
  $('fileIn').click();
}

$('fileIn').addEventListener('change', async (e) => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  await handlePhoto(f);
});

async function shoot() {
  const tTap = performance.now();
  const blob = await grabFrame();
  stopStream();
  await handlePhoto(blob, tTap);
}

async function handlePhoto(blob, tTap = performance.now()) {
  state.photoBlob = blob;
  if (state.photo) URL.revokeObjectURL(state.photo);
  state.photo = URL.createObjectURL(blob);
  $('busyImg').src = state.photo;
  $('busyText').textContent = state.model === 'failed' ? 'Opening the menu…' : 'Reading your plate…';
  show('busy');

  const ok = state.model === 'ready' ? true : await ensureModel();
  if (!ok) { openPicker('Matching is off — which dish is this?'); return; }

  let res;
  try {
    res = await classify(blob);
  } catch (e) {
    console.warn('classify failed', e);
    openPicker('Could not read that photo — pick your dish.');
    return;
  }
  const total = performance.now() - tTap;
  state.timing = { ...(state.timing || {}), inferMs: Math.round(res.ms), totalMs: Math.round(total) };
  showResult(res.ranked[0].dish, res.ranked[0].p, { scanned: true });
}

/* ---------- result ---------- */

function showResult(dish, p, opts = {}) {
  state.result = { dish, p };
  $('resImg').src = state.photo || '';
  $('resShot').hidden = !state.photo;
  $('resMeal').textContent = MEAL_LABEL[state.meal].toUpperCase();

  const s = scoreDish(dish);
  const score = s.score;
  $('resName').textContent = dish.name;

  if (opts.scanned && typeof p === 'number') {
    const pct = Math.round(p * 100);
    $('resConf').textContent = p >= 0.6 ? `Matched from your photo · ${pct}%` :
      p >= 0.35 ? `Best guess · ${pct}% sure — check it` :
        `Not sure · ${pct}% — please pick`;
  } else {
    $('resConf').textContent = 'Picked by you';
  }

  $('resScore').textContent = score.toFixed(0);
  const arc = $('ringArc');
  const circ = 2 * Math.PI * 42;
  arc.style.strokeDasharray = `${(score / 100) * circ} ${circ}`;
  arc.setAttribute('class', 'arc ' + band(score));

  $('fProt').textContent = `${dish.protein.toFixed(1)} g`;
  $('fIron').textContent = `${dish.iron.toFixed(1)} mg`;
  $('fFibre').textContent = `${dish.fibre.toFixed(1)} g`;
  $('fCost').textContent = `₹${dish.cost}`;
  $('resFine').textContent = `Modelled from IFCT 2017 · not measured · range ${s.low.toFixed(0)}–${s.high.toFixed(0)}`;

  const t = state.timing || {};
  $('timing').textContent = t.totalMs ? `Photo to score: ${(t.totalMs / 1000).toFixed(1)} s` : '';
  window.__lastTiming = t;

  show('result');
}

/* ---------- manual picker ---------- */

function openPicker(sub) {
  $('pickSub').textContent = sub || `${MEAL_LABEL[state.meal]} menu · ${candidates().length} dishes`;
  const list = $('dishList');
  list.innerHTML = '';

  const groups = [['', candidates()]];
  const other = DISHES.filter((d) => !candidates().includes(d));
  if (other.length) groups.push(['Other meals', other]);

  for (const [label, dishes] of groups) {
    if (label) {
      const h = document.createElement('p');
      h.className = 'eyebrow';
      h.textContent = label;
      h.style.margin = '10px 0 0';
      list.appendChild(h);
    }
    for (const d of dishes) {
      const s = scoreDish(d);
      const b = document.createElement('button');
      b.className = 'dishrow';
      b.innerHTML = `<span class="nm">${d.name}<span class="nt">${d.protein.toFixed(1)} g protein · ₹${d.cost}</span></span>
        <span class="pill ${band(s.score)}">${s.score.toFixed(0)}</span>`;
      b.addEventListener('click', () => showResult(d, null));
      list.appendChild(b);
    }
  }
  show('pick');
}

/* ---------- wiring ---------- */

$('btnCam').addEventListener('click', () => {
  ensureModel();
  if (state.useFile) { pickFile(); return; }   // second tap keeps the user gesture, so the picker opens
  openCamera();
});
$('btnShoot').addEventListener('click', shoot);
$('btnCancelCam').addEventListener('click', () => { stopStream(); show('idle'); });
$('btnPick').addEventListener('click', () => openPicker());
$('btnBackFromPick').addEventListener('click', () => show(state.result ? 'result' : 'idle'));
$('btnWrong').addEventListener('click', () => openPicker('Which dish is it?'));
$('btnAgain').addEventListener('click', () => { state.photo = null; openCamera(); });
$('btnRetake').addEventListener('click', () => openCamera());

/* ---------- boot ---------- */

state.meal = mealNow();
const now = new Date();
$('mealPill').textContent = MEAL_LABEL[state.meal];
$('eyebrow').textContent = `${DAYS[now.getDay()].toUpperCase()} ${now.getDate()} ${MONTHS[now.getMonth()].toUpperCase()} · ${MEAL_LABEL[state.meal].toUpperCase()}`;

// Offline: register the service worker that caches the shell and the model.
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('./sw.js').catch((e) => console.warn('sw failed', e));
  });
}

function paintOnline() {
  const off = !navigator.onLine;
  document.body.classList.toggle('offline', off);
  if (off) setStatus('Offline · still scores from the cached matcher');
}
window.addEventListener('online', paintOnline);
window.addEventListener('offline', paintOnline);
paintOnline();

// Model loads after first paint, never blocking the manual path.
const startModel = () => { setTimeout(() => ensureModel(), 250); };
if (document.readyState === 'complete') startModel();
else window.addEventListener('load', startModel);

window.__ppcam = { state, showResult, openPicker, show, candidates, ensureModel, classify };
