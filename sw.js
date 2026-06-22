const CACHE = 'voicetext-v1';
const OFFLINE_URL = '/offline';

// При установке — кешируем офлайн-страницу
self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE).then(c => c.addAll([OFFLINE_URL]))
  );
  self.skipWaiting();
});

// Активация — чистим старые кеши
self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

// Fetch — сетевой запрос с fallback на офлайн-страницу
self.addEventListener('fetch', e => {
  // POST /transcribe — всегда через сеть, не кешировать
  if (e.request.method === 'POST') return;

  e.respondWith(
    fetch(e.request)
      .then(res => {
        // Кешируем GET-ответы (UI)
        if (e.request.method === 'GET' && res.status === 200) {
          const clone = res.clone();
          caches.open(CACHE).then(c => c.put(e.request, clone));
        }
        return res;
      })
      .catch(() =>
        caches.match(e.request).then(cached =>
          cached || caches.match(OFFLINE_URL)
        )
      )
  );
});
