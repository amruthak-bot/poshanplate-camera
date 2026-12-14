import { DISHES, decodeEmbeddings, decodeRefs, scoreDish } from './data.js';

const $ = (id) => document.getElementById(id);
const CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
const MODEL = 'Xenova/mobileclip_s0';
const STORE = 'ppcam-feedback-v1';

/* ------------------------------------------------------------------ messes
   Sample registry. Replace the coordinates and dish lists with your own messes;
   the app picks the nearest one inside its radius and falls back to the first. */
const MESSES = [
  { id: 'north', name: 'North Block mess', lat: 12.9716, lon: 77.5946, radius: 400,
    menu: { breakfast: ['dosa', 'puri', 'ragidosa', 'chapati'], main: ['sambar', 'curdrice', 'friedrice', 'ragimudde'] } },
  { id: 'south', name: 'South Block mess', lat: 12.9352, lon: 77.6245, radius: 400,
    menu: { breakfast: ['dosa', 'puri', 'chapati'], main: ['sambar', 'curdrice', 'friedrice'] } },
];
let mess = MESSES[0];
let messSource = 'default';

const TEXT = decodeEmbeddings();
const REFS = decodeRefs();

const state = {
  meal: 'lunch',
  screen: 'menu',
  claimed: null,       // dish the student says they were served
  actual: null,        // dish the photo suggested / the student corrected to
  photo: null,         // data URL (downscaled)
  quality: null,
  flag: null,          // 'mismatch' | null
  model: 'idle',
  timings: {},
};

const MEAL_LABEL = { breakfast: 'Breakfast', lunch: 'Lunch', dinner: 'Dinner' };
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

const mealNow = (d = new Date()) => {
  const h = d.getHours() + d.getMinutes() / 60;
  return h < 10.5 ? 'breakfast' : h < 16 ? 'lunch' : 'dinner';
};
const mealKey = (m) => (m === 'breakfast' ? 'breakfast' : 'main');
const menuDishes = () => mess.menu[mealKey(state.meal)].map((id) => DISHES.find((d) => d.id === id)).filter(Boolean);
const band = (s) => (s >= 60 ? 'good' : s >= 35 ? 'mid' : 'low');
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function show(name) {
  state.screen = name;
  for (const s of ['menu', 'dish', 'fb', 'got', 'photo', 'cam', 'busy', 'mismatch', 'rate', 'done', 'voice', 'manager', 'noplate']) {
    const el = $('s-' + s);
    if (el) el.hidden = s !== name;
  }
  window.scrollTo({ top: 0 });
}

/* ------------------------------------------------------------------ storage */
function readLog() {
  try { return JSON.parse(localStorage.getItem(STORE) || '[]'); } catch (e) { return []; }
}
function writeLog(rows) {
  try { localStorage.setItem(STORE, JSON.stringify(rows.slice(-200))); } catch (e) { /* full */ }
}
function addEntry(e) {
  const rows = readLog();
  rows.push({ ts: Date.now(), meal: state.meal, mess: mess.name, ...e });
  writeLog(rows);
}

/* ------------------------------------------------------------------ model */
let lib = null, processor = null, vision = null, loadPromise = null;

async function ensureModel() {
  if (loadPromise) return loadPromise;
  loadPromise = (async () => {
    state.model = 'loading';
    try {
      lib = await import(`${CDN}/dist/transformers.min.js`);
      lib.env.allowLocalModels = false;
      lib.env.useBrowserCache = true;
      processor = await lib.AutoProcessor.from_pretrained(MODEL);
      const opts = (dtype) => ({ dtype, device: 'wasm', progress_callback: (p) => {
        if (p.status === 'progress' && p.total > 100000) {
          const pct = Math.round((p.loaded / p.total) * 100);
          $('pbar') && ($('pbar').hidden = false);
          const el = $('photoStatus');
          if (el && state.screen === 'photo') el.textContent = `Photo check warming up · ${pct}%`;
        }
      } });
      try { vision = await lib.CLIPVisionModelWithProjection.from_pretrained(MODEL, opts('fp16')); }
      catch (e) { vision = await lib.CLIPVisionModelWithProjection.from_pretrained(MODEL, opts('fp32')); }
      state.model = 'ready';
      return true;
    } catch (e) {
      console.warn('matcher unavailable', e);
      state.model = 'failed';
      return false;
    }
  })();
  return loadPromise;
}

function softmax(xs) {
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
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
  const cands = menuDishes();
  let bestSim = -1;
  const logits = cands.map((d) => {
    const vecs = TEXT[d.id] || [];
    let t = 0;
    for (const e of vecs) { let dot = 0; for (let i = 0; i < e.length; i++) dot += iv[i] * e[i]; t += dot; }
    t = vecs.length ? t / vecs.length : 0;
    const refs = REFS[d.id] || [];
    if (!refs.length) return t * 100;
    let r = 0, mx = -1;
    for (const e of refs) { let dot = 0; for (let i = 0; i < e.length; i++) dot += iv[i] * e[i]; r += dot; if (dot > mx) mx = dot; }
    if (mx > bestSim) bestSim = mx;
    r /= refs.length;
    return (0.6 * r + 0.4 * t) * 100;
  });
  const p = softmax(logits);
  const ranked = cands.map((d, i) => ({ dish: d, p: p[i] })).sort((a, b) => b.p - a.p);
  return { ranked, ms: performance.now() - t0, bestSim };
}

/* ------------------------------------------------------------------ screens */
function renderMenu() {
  const list = $('menuList');
  list.innerHTML = '';
  for (const d of menuDishes()) {
    const s = scoreDish(d);
    const b = document.createElement('button');
    b.className = 'dishrow';
    b.innerHTML = `<span class="nm">${esc(d.name)}<span class="nt">${d.protein.toFixed(1)} g protein · ₹${d.cost}</span></span>
      <span class="pill ${band(s.score)}">${s.score.toFixed(0)}</span>`;
    b.addEventListener('click', () => openDish(d));
    list.appendChild(b);
  }
}

function openDish(d) {
  state.claimed = d;
  state.actual = null;
  state.photo = null;
  state.quality = null;
  state.flag = null;
  const s = scoreDish(d);
  $('dishName').textContent = d.name;
  $('dishMeal').textContent = MEAL_LABEL[state.meal].toUpperCase();
  $('dishConf').textContent = 'On today\'s menu';
  $('dishScore').textContent = s.score.toFixed(0);
  const circ = 2 * Math.PI * 42;
  $('ringArc').style.strokeDasharray = `${(s.score / 100) * circ} ${circ}`;
  $('ringArc').setAttribute('class', 'arc ' + band(s.score));
  $('fProt').textContent = `${d.protein.toFixed(1)} g`;
  $('fIron').textContent = `${d.iron.toFixed(1)} mg`;
  $('fFibre').textContent = `${d.fibre.toFixed(1)} g`;
  $('fCost').textContent = `₹${d.cost}`;
  $('dishFine').textContent = `Modelled from IFCT 2017 · not measured · range ${s.low.toFixed(0)}–${s.high.toFixed(0)}`;
  show('dish');
}

function openFeedback() {
  $('fbSub').textContent = `You picked ${state.claimed.name}.`;
  show('fb');
}

function openGotPicker() {
  const list = $('gotList');
  list.innerHTML = '';
  for (const d of menuDishes()) {
    if (d.id === state.claimed.id) continue;
    const b = document.createElement('button');
    b.className = 'dishrow';
    b.innerHTML = `<span class="nm">${esc(d.name)}</span><span class="pill mid">different</span>`;
    b.addEventListener('click', () => {
      state.actual = d;
      state.flag = 'mismatch';
      openPhotoStep(`Snap the plate?`);
    });
    list.appendChild(b);
  }
  const other = document.createElement('button');
  other.className = 'dishrow';
  other.innerHTML = `<span class="nm">Something not on the menu</span>`;
  other.addEventListener('click', () => {
    state.actual = null;
    state.flag = 'mismatch';
    openPhotoStep('Snap the plate?');
  });
  list.appendChild(other);
  show('got');
}

function openPhotoStep(title) {
  $('photoTitle').textContent = title || 'Snap your plate?';
  $('photoStatus').textContent = state.model === 'ready' ? 'The photo stays on this phone unless it looks different.' : '';
  show('photo');
  if (state.model !== 'ready') ensureModel();
}

/* ------------------------------------------------------------------ camera */
let stream = null;
const video = $('video');

async function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { $('fileIn').click(); return; }
  try {
    const p = navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 } }, audio: false });
    const t = new Promise((_, rej) => setTimeout(() => rej(new Error('camera timeout')), 9000));
    stream = await Promise.race([p, t]);
    video.srcObject = stream;
    await video.play().catch(() => {});
    show('cam');
  } catch (e) {
    stopStream();
    $('fileIn').click();
  }
}
function stopStream() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.srcObject = null;
}
function grabFrame() {
  const vw = video.videoWidth || 720, vh = video.videoHeight || 720;
  const side = Math.min(vw, vh);
  const c = document.createElement('canvas');
  c.width = c.height = 640;
  c.getContext('2d').drawImage(video, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, 640, 640);
  return new Promise((r) => c.toBlob(r, 'image/jpeg', 0.85));
}

/* ---- rejection gate: no dish name until the photo looks like a plate ---- */
/* Thresholds picked from the 33 held-out plate photos and 12 non-plate images
   (2 people, 2 chairs, 2 laptops, 2 cars, black, white, underexposed, blurred).
   Real plates: sd 32.4-67.6, mean brightness 69.5-213.5, Laplacian variance 127-7265,
   best reference similarity 0.512-0.864. Non-plates: similarity 0.18-0.36 (0.33 black,
   0.36 white); the underexposed and blurred plates keep high similarity (0.61, 0.59)
   and are caught by brightness and blur instead. */
const GATE = { simMin: 0.44, sdMin: 12, muMin: 40, muMax: 240, lapMin: 60 };

function statsFromBlob(blob) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      try {
        const c = document.createElement('canvas');
        c.width = c.height = 128;
        const g = c.getContext('2d', { willReadFrequently: true });
        g.drawImage(img, 0, 0, 128, 128);
        const d = g.getImageData(0, 0, 128, 128).data;
        const px = new Float64Array(128 * 128);
        for (let i = 0; i < px.length; i++) px[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
        let sum = 0;
        for (let i = 0; i < px.length; i++) sum += px[i];
        const mu = sum / px.length;
        let sq = 0;
        for (let i = 0; i < px.length; i++) { const v = px[i] - mu; sq += v * v; }
        const sd = Math.sqrt(sq / px.length);
        let lsum = 0, lsq = 0, n = 0;
        for (let y = 1; y < 127; y++) {
          for (let x = 1; x < 127; x++) {
            const i = y * 128 + x;
            const l = 4 * px[i] - px[i - 1] - px[i + 1] - px[i - 128] - px[i + 128];
            lsum += l; lsq += l * l; n++;
          }
        }
        const lmu = lsum / n;
        resolve({ mu, sd, lapVar: lsq / n - lmu * lmu });
      } catch (e) { resolve(null); }
    };
    img.onerror = () => resolve(null);
    img.src = URL.createObjectURL(blob);
  });
}

function gateReason(s) {
  if (!s) return null;
  if (s.sd < GATE.sdMin) return 'That photo is almost one flat colour.';
  if (s.mu < GATE.muMin) return 'That photo is too dark to see a plate.';
  if (s.mu > GATE.muMax) return 'That photo is washed out.';
  if (s.lapVar < GATE.lapMin) return 'That photo is too blurry to see a plate.';
  return null;
}

function rejectNoPlate(why) {
  $('npWhy').textContent = why || 'Nothing in that photo looks like a dish on today\'s menu.';
  show('noplate');
}

async function handlePhoto(blob) {
  state.photo = await shrink(blob);
  $('busyImg').src = URL.createObjectURL(blob);
  show('busy');
  const st = await statsFromBlob(blob);
  const why = gateReason(st);
  if (why) { state.timings = { gate: 'pixels' }; rejectNoPlate(why); return; }
  const ok = state.model === 'ready' ? true : await ensureModel();
  if (!ok) { openRate(); return; }

  let res;
  try { res = await classify(blob); } catch (e) { openRate(); return; }
  state.timings = { inferMs: Math.round(res.ms), bestSim: +res.bestSim.toFixed(3) };
  if (!(res.bestSim >= GATE.simMin)) { state.timings.gate = 'similarity'; rejectNoPlate(); return; }
  const top = res.ranked[0];
  const claimed = state.actual || state.claimed;

  if (top.dish.id !== claimed.id && top.p >= 0.6) {
    state.actual = top.dish;
    $('mmImg').src = URL.createObjectURL(blob);
    $('mmTitle').textContent = `This looks more like ${top.dish.name}`;
    $('mmSub').textContent = `You said ${claimed.name}. A photo check is a hint, not a verdict — you decide.`;
    show('mismatch');
    return;
  }
  openRate();
}

function shrink(blob) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement('canvas');
      const scale = 320 / Math.min(img.width, img.height);
      c.width = Math.round(img.width * scale);
      c.height = Math.round(img.height * scale);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      resolve(c.toDataURL('image/jpeg', 0.6));
    };
    img.onerror = () => resolve(null);
    img.src = URL.createObjectURL(blob);
  });
}

/* ------------------------------------------------------------------ rating + done */
function openRate() {
  $('rateSub').textContent = state.actual && state.actual.id !== state.claimed.id
    ? `${state.claimed.name} → ${state.actual.name}`
    : state.claimed.name;
  show('rate');
}

function finish(quality, left) {
  const note = $('note').value.trim();
  addEntry({
    left: typeof left === 'number' ? left : null,
    claimed: state.claimed.name,
    actual: state.actual ? state.actual.name : state.claimed.name,
    mismatch: !!(state.actual && state.actual.id !== state.claimed.id) || state.flag === 'mismatch',
    quality,
    note,
    photo: state.photo,
  });
  $('doneSub').textContent = 'Thanks. Your manager sees this without your name.';
  show('done');
}

/* ------------------------------------------------------------------ manager */
function renderManager() {
  const rows = readLog();
  const flags = rows.filter((r) => r.mismatch || (r.quality && r.quality <= 1));
  const leftOver = rows.filter((r) => typeof r.left === 'number' && r.left >= 2);
  const bits = [];
  if (flags.length) bits.push(`${flags.length} flag${flags.length === 1 ? '' : 's'}`);
  if (leftOver.length) bits.push(`${leftOver.length} plate${leftOver.length === 1 ? '' : 's'} with half or more left`);
  $('mgrSub').textContent = bits.length
    ? bits.join(' · ') + ' from student feedback on this phone.'
    : 'No flags yet from student feedback on this phone.';
  const box = $('mgrFlags');
  box.innerHTML = '';
  if (!flags.length) {
    box.innerHTML = '<p class="fine">When students report a plate that differed from the menu, or rate a dish badly, it appears here with the photo they took.</p>';
    return;
  }
  for (const f of flags.slice().reverse()) {
    const card = document.createElement('div');
    card.className = 'flagcard';
    const when = new Date(f.ts);
    card.innerHTML = `
      <div class="flagtop"><b>${esc(f.claimed)}${f.mismatch ? ' → ' + esc(f.actual) : ''}</b>
      <span>${DAYS[when.getDay()]} ${when.getDate()} ${MONTHS[when.getMonth()]}</span></div>
      <p class="flagmeta">${f.mismatch ? 'Student says the plate differed from the menu' : 'Rated badly'}${f.quality ? ' · ' + ['', 'bad', 'okay', 'good'][f.quality] : ''}${typeof f.left === 'number' && f.left >= 2 ? ' · ' + ['', 'a little left', 'about half left', 'most left'][f.left] : ''}${f.note ? ' · “' + esc(f.note) + '”' : ''}</p>
      ${f.photo ? `<img class="flagphoto" src="${f.photo}" alt="plate photo">` : ''}`;
    box.appendChild(card);
  }
}

/* ------------------------------------------------------------------ voice */
const SAY = {
  dosa: ['dosa', 'dose', 'dosey', 'plain dosa'],
  puri: ['puri', 'poori', 'puri bhaji'],
  ragidosa: ['ragi dosa', 'ragi dose', 'millet dosa'],
  chapati: ['chapati', 'chapathi', 'roti', 'usal'],
  sambar: ['sambar', 'sambhar', 'rice and sambar', 'sambar rice', 'meals'],
  curdrice: ['curd rice', 'curd', 'mosaranna', 'mosaru anna', 'thayir sadam'],
  friedrice: ['fried rice', 'veg fried rice'],
  ragimudde: ['mudde', 'ragi mudde', 'ragi ball'],
};
const norm = (s) => String(s).toLowerCase().replace(/[^a-z\s]/g, ' ').replace(/\s+/g, ' ').trim();
function matchDish(text) {
  const t = norm(text);
  if (!t) return null;
  let best = null;
  for (const d of menuDishes()) {
    for (const phrase of (SAY[d.id] || [norm(d.name)])) {
      const hit = t === phrase ? 3 : t.includes(phrase) ? 2 : (phrase.includes(t) && t.length >= 3 ? 1 : 0);
      if (hit && (!best || hit > best.hit || (hit === best.hit && phrase.length > best.len))) best = { d, hit, len: phrase.length };
    }
  }
  return best ? best.d : null;
}
const VOICE = { ok: false, reason: 'unknown', sentence: '' };
const voiceCtor = () => window.SpeechRecognition || window.webkitSpeechRecognition || null;

function micPolicyAllows() {
  try {
    const fp = document.featurePolicy || document.permissionsPolicy;
    if (fp && typeof fp.allowsFeature === 'function') return fp.allowsFeature('microphone');
  } catch (e) {}
  return true;
}

async function probeVoice() {
  if (!voiceCtor()) {
    Object.assign(VOICE, { ok: false, reason: 'unsupported', sentence: 'This browser does not support speech input.' });
  } else if (!micPolicyAllows()) {
    Object.assign(VOICE, { ok: false, reason: 'policy', sentence: 'Microphone access is blocked on this page, so speech input is off.' });
  } else {
    let perm = 'unknown';
    try {
      if (navigator.permissions && navigator.permissions.query) perm = (await navigator.permissions.query({ name: 'microphone' })).state;
    } catch (e) { perm = 'unknown'; }
    if (perm === 'denied') Object.assign(VOICE, { ok: false, reason: 'denied', sentence: 'Microphone permission was blocked for this site.' });
    else Object.assign(VOICE, { ok: true, reason: null, sentence: '' });
  }
  paintVoice();
  return VOICE;
}

function paintVoice() {
  const speech = VOICE.ok;
  $('btnListen').hidden = !speech;
  $('voiceH').textContent = speech ? 'Say your dish' : 'Type your dish';
  $('voiceSub').textContent = speech ? 'Try "dosa", "curd rice", "rice and sambar".' : VOICE.sentence;
  $('voiceStatus').textContent = speech
    ? 'Uses the browser\'s own speech input — no account, no key.'
    : 'Typing works the same as speaking: tap the dish on the menu, or type its name.';
  $('voiceBtnLabel').textContent = speech ? 'Say my dish' : 'Type my dish';
  $('s-voice').classList.toggle('typedfirst', !speech);
}

function openVoice() {
  $('heard').textContent = '';
  $('voiceInput').value = '';
  paintVoice();
  if (VOICE.reason === 'unknown') probeVoice();
  show('voice');
  setTimeout(() => $('voiceInput').focus(), 250);
}
function heard(text) {
  $('heard').textContent = `“${text}”`;
  const d = matchDish(text);
  if (d) setTimeout(() => openDish(d), 300);
  else setTimeout(() => { $('voiceStatus').textContent = 'Didn\'t catch that. Try the menu.'; }, 200);
}

const SPEECH_ERR = {
  'no-speech': 'No speech heard. Tap and speak again, or type it.',
  'audio-capture': 'No microphone was found on this device. Type the dish name below.',
  'network': 'Speech input needs a connection here and it is not available. Type the dish name below.',
  'language-not-supported': 'This browser has no speech support for Indian English. Type the dish name below.',
};
const micBlocked = 'Microphone permission was blocked for this site. Type the dish name below.';

function startListen() {
  const SR = voiceCtor();
  if (!SR) { probeVoice(); return; }
  if (!VOICE.ok) { paintVoice(); return; }
  let r;
  try { r = new SR(); } catch (e) { $('voiceStatus').textContent = 'Speech did not start. Type the dish name below.'; return; }
  let heardSomething = false;
  const reset = () => { $('listenLabel').textContent = 'Tap and speak'; };
  r.lang = 'en-IN';
  r.interimResults = false;
  r.maxAlternatives = 3;
  $('listenLabel').textContent = 'Listening…';
  $('voiceStatus').textContent = 'Say the dish name.';
  r.onresult = (e) => {
    heardSomething = true;
    reset();
    const alts = Array.from(e.results[0]).map((x) => x.transcript);
    const hit = alts.find((a) => matchDish(a));
    heard(hit || alts[0]);
  };
  r.onerror = (e) => {
    reset();
    const code = (e && e.error) || '';
    if (code === 'aborted') return;
    if (code === 'not-allowed' || code === 'service-not-allowed') {
      Object.assign(VOICE, { ok: false, reason: 'denied', sentence: 'Microphone permission was blocked for this site.' });
      paintVoice();
      return;
    }
    $('voiceStatus').textContent = SPEECH_ERR[code] || 'Speech input did not work here. Type the dish name below.';
  };
  r.onend = () => {
    reset();
    if (!heardSomething && $('voiceStatus').textContent === 'Say the dish name.') $('voiceStatus').textContent = SPEECH_ERR['no-speech'];
  };
  try { r.start(); } catch (e) { reset(); $('voiceStatus').textContent = 'Speech did not start. Type the dish name below.'; return; }
  setTimeout(() => {
    if ($('listenLabel').textContent === 'Listening…') {
      try { r.abort(); } catch (e) {}
      reset();
      if (!heardSomething) $('voiceStatus').textContent = SPEECH_ERR['no-speech'];
    }
  }, 9000);
}

/* ------------------------------------------------------------------ location */
function locate() {
  if (!navigator.geolocation) return;
  const done = (pos) => {
    const { latitude: la, longitude: lo } = pos.coords;
    let best = null, bestD = Infinity;
    for (const m of MESSES) {
      const d = Math.hypot((m.lat - la) * 111320, (m.lon - lo) * 111320 * Math.cos(la * Math.PI / 180));
      if (d < m.radius && d < bestD) { best = m; bestD = d; }
    }
    if (best) { mess = best; messSource = 'gps'; }
    paintMess();
  };
  navigator.geolocation.getCurrentPosition(done, () => paintMess(), { timeout: 6000, maximumAge: 300000 });
}

function paintMess() {
  $('messStatus').textContent = messSource === 'gps'
    ? `You are at ${mess.name} · menu for today`
    : `${mess.name} · set from location when you allow it`;
  renderMenu();
}

/* ------------------------------------------------------------------ wiring */
$('btnNpPick').addEventListener('click', () => openGotPicker());
$('btnNpSkip').addEventListener('click', () => openRate());
$('btnVoice').addEventListener('click', openVoice);
$('btnBackVoice').addEventListener('click', () => show('menu'));
$('btnListen').addEventListener('click', startListen);
$('btnVoiceGo').addEventListener('click', () => { const v = $('voiceInput').value.trim(); if (v) heard(v); });
$('voiceInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('btnVoiceGo').click(); });

$('btnBackMenu').addEventListener('click', () => show('menu'));
$('btnBackDish').addEventListener('click', () => show('dish'));
$('btnFeedback').addEventListener('click', openFeedback);
$('btnGot').addEventListener('click', () => { state.actual = state.claimed; state.flag = null; openPhotoStep('Snap your plate?'); });
$('btnNot').addEventListener('click', openGotPicker);
$('btnBackFb').addEventListener('click', () => show('fb'));
$('btnSkipPhoto').addEventListener('click', openRate);
$('btnShootPhoto').addEventListener('click', openCamera);
$('btnShoot').addEventListener('click', async () => { const b = await grabFrame(); stopStream(); await handlePhoto(b); });
$('btnCancelCam').addEventListener('click', () => { stopStream(); show('photo'); });
$('fileIn').addEventListener('change', async (e) => { const f = e.target.files && e.target.files[0]; if (f) await handlePhoto(f); });
$('btnWasOther').addEventListener('click', () => { state.flag = 'mismatch'; openRate(); });
$('btnWasRight').addEventListener('click', () => { state.actual = state.claimed; state.flag = null; openRate(); });
document.querySelectorAll('.rate').forEach((b) => b.addEventListener('click', () => {
  state.quality = +b.dataset.r;
  $('ratePanel').hidden = true;
  $('leftPanel').hidden = false;
  $('rateH1').hidden = true;
  $('rateSub').hidden = true;
  $('rateEyebrow').hidden = true;
  window.scrollTo({ top: 0 });
}));
document.querySelectorAll('.left').forEach((b) => b.addEventListener('click', () => finish(state.quality, +b.dataset.l)));
$('btnSkipLeft').addEventListener('click', () => finish(state.quality, null));
$('btnDone').addEventListener('click', () => { $('note').value = ''; renderMenu(); show('menu'); });
$('linkManager').addEventListener('click', (e) => { e.preventDefault(); renderManager(); show('manager'); });
$('btnBackFromManager').addEventListener('click', () => show('menu'));

/* ------------------------------------------------------------------ boot */
state.meal = mealNow();
const now = new Date();
$('mealPill').textContent = MEAL_LABEL[state.meal];
$('eyebrow').textContent = `${DAYS[now.getDay()].toUpperCase()} ${now.getDate()} ${MONTHS[now.getMonth()].toUpperCase()} · ${MEAL_LABEL[state.meal].toUpperCase()}`;
$('menuSub').textContent = 'Tap the dish you are eating. The score is already worked out.';
renderMenu();
paintMess();
locate();
probeVoice();

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => navigator.serviceWorker.register('./sw.js').catch(() => {}));
}
if (location.hash === '#manager') { renderManager(); show('manager'); }

window.addEventListener('load', () => setTimeout(() => ensureModel(), 300));
window.__ppcam = { state, show, openDish, classify, matchDish, menuDishes, locate, mess: () => mess, paintMess, probeVoice, paintVoice, startListen, VOICE, GATE, statsFromBlob, gateReason };
