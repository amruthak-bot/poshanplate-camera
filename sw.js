/* PoshanPlate camera — offline service worker.
   Caches the app shell, the transformers.js module and the MobileCLIP vision encoder, so a
   second visit (and any visit after the first scan) opens and scores with no network. */

const VERSION = 'ppcam-v4';
const MODEL_CACHE = 'ppcam-model';
const SHELL = [
  './',
  './index.html',
  './camera.css?v=7',
  './camera.js?v=6',
  './data.js',
  './manifest.webmanifest',
];

// Third-party assets the scanner needs: the model and the runtime that runs it.
const RUNTIME = [
  'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js',
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(VERSION);
    await Promise.all(SHELL.map((u) => cache.add(u).catch(() => {})));
    await Promise.all(RUNTIME.map((u) => cache.add(u).catch(() => {})));
    self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== VERSION && k !== MODEL_CACHE).map((k) => caches.delete(k)));
    await self.clients.claim();
  })());
});

const isModel = (url) =>
  /huggingface\.co|hf\.co|cdn-lfs/.test(url.hostname) && /mobileclip|\.onnx|config\.json/.test(url.pathname);

// Offline proof hook: with NETBLOCK on, every uncached request fails, so the page runs with no
// network at all. Driven from the console for the verification run.
let NETBLOCK = false;
self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'netblock') {
    NETBLOCK = !!event.data.on;
    if (event.source) event.source.postMessage({ type: 'netblock', on: NETBLOCK });
  }
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);

  // Page loads: network first so a new build lands, cache when offline.
  if (req.mode === 'navigate') {
    event.respondWith((async () => {
      if (NETBLOCK) {
        const cache = await caches.open(VERSION);
        return (await cache.match('./index.html')) || (await cache.match('./')) || Response.error();
      }
      try {
        const fresh = await fetch(req);
        const cache = await caches.open(VERSION);
        cache.put('./index.html', fresh.clone());
        return fresh;
      } catch (e) {
        const cache = await caches.open(VERSION);
        return (await cache.match('./index.html')) || (await cache.match('./')) || Response.error();
      }
    })());
    return;
  }

  // Model weights and runtime: cache first, they never change for a pinned version.
  if (isModel(url) || RUNTIME.some((r) => req.url.startsWith(r))) {
    event.respondWith((async () => {
      const cache = await caches.open(MODEL_CACHE);
      const hit = await cache.match(req, { ignoreSearch: true });
      if (hit) return hit;
      if (NETBLOCK) return Response.error();
      const res = await fetch(req);
      if (res && (res.ok || res.type === 'opaque')) cache.put(req, res.clone());
      return res;
    })());
    return;
  }

  // Same-origin assets: cache first, refresh in the background.
  if (url.origin === self.location.origin) {
    event.respondWith((async () => {
      const cache = await caches.open(VERSION);
      const hit = await cache.match(req);
      if (hit && NETBLOCK) return hit;
      const network = fetch(req).then((res) => {
        if (res && res.ok) cache.put(req, res.clone());
        return res;
      }).catch(() => null);
      return hit || (await network) || Response.error();
    })());
  }
});
