// ModelDive headset page: the app shell offline-capable so it installs as a PWA. Network first
// (the app is the source of truth); never caches pairing, the socket or the scene file.
'use strict';
const SHELL = ['/', '/xr.js', '/manifest.webmanifest', '/icon.svg', '/strings.json', '/models/hand-left.glb', '/models/hand-right.glb', '/models/touch-plus-left.glb', '/models/touch-plus-right.glb'];
const NAME = 'modeldive-xr-v22';
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(NAME).then((c) => c.addAll(SHELL)).catch(() => {}));
  self.skipWaiting();
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== NAME).map((k) => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || !SHELL.includes(u.pathname)) return;
  e.respondWith(
    fetch(e.request)
      .then((r) => {
        const copy = r.clone();
        caches.open(NAME).then((c) => c.put(e.request, copy)).catch(() => {});
        return r;
      })
      .catch(() => caches.match(e.request))
  );
});
