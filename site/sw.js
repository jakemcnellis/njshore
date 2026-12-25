// NJ Shore Live without a signal. This program is only switched on when a visitor taps "Keep it on this device" (About). From then on it answers
// with the kept copy whenever the network does not, or takes too long. With a signal everything comes from the network, as always.
const KEPT = 'njshore-kept', SLOW = 7000, LIST = () => self.registration.scope + 'data/manifest.json';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
// ---- what the page asks for, one small job at a time
const DO = {
  async state() { const r = await (await caches.open(KEPT)).match(LIST()); return { built: r ? (await r.json()).built : null }; },
  async put({ url, size, keep }) {                   // keep: the kept one will do, whatever the server has
    const C = await caches.open(KEPT), h = await C.match(url); if (h && (keep || size && +h.headers.get('Content-Length') === size)) return { got: 0 };
    const r = await fetch(url, { cache: 'no-cache' }); if (!r.ok) throw new Error(url + ' ' + r.status); const b = await r.blob(); if (size && b.size !== size) throw new Error(url + ' was cut'); await C.put(url, new Response(b, { headers: { 'Content-Type': r.headers.get('Content-Type') || '', 'Content-Length': String(b.size) } })); return { got: b.size };
  },
  async end({ want, list }) { const C = await caches.open(KEPT); await C.put(LIST(), new Response(list, { headers: { 'Content-Type': 'application/json' } })); const W = new Set([...want, LIST()]); for (const q of await C.keys()) if (!W.has(q.url)) await C.delete(q); return {}; },
  async drop() { await caches.delete(KEPT); await self.registration.unregister(); return {}; }
};
self.addEventListener('message', e => { const p = e.ports[0], d = e.data || {}; if (!p || !DO[d.do]) return; e.waitUntil(DO[d.do](d).then(r => p.postMessage({ ok: true, ...r }), x => p.postMessage({ ok: false, why: `${x && x.name} ${x && x.message}` }))); });
// ---- answers
async function part(r, range) {                      // the page reads big files in parts
  const m = /bytes=(\d+)-(\d+)?/.exec(range || ''); if (!m) return r; const b = await r.blob(), a = +m[1], z = Math.min(b.size - 1, m[2] ? +m[2] : b.size - 1);
  return new Response(b.slice(a, z + 1), { status: 206, headers: { 'Content-Type': r.headers.get('Content-Type') || 'application/octet-stream', 'Content-Length': String(z - a + 1), 'Content-Range': `bytes ${a}-${z}/${b.size}` } });
}
async function answer(q, u) {
  const C = await caches.open(KEPT), own = await C.match(u.href.split('#')[0]), r = own || await C.match(u.origin + u.pathname.replace(/\/index\.html$/, '/')), range = q.headers.get('range'); if (!r) return fetch(q);
  if (own && /(-[0-9a-f]{8}\.png|\.png\?v=[0-9a-f]{8}\.png)$/.test(u.pathname + u.search)) return part(own, range);      // its address is its content: the device is quicker
  let t; const late = new Promise((_, no) => { t = setTimeout(() => no(new Error('slow')), SLOW); });
  try { const n = await Promise.race([fetch(q), late]); if (n.status >= 500) throw new Error('answer ' + n.status); return n; } catch (_) { return part(r, range); } finally { clearTimeout(t); }
}
self.addEventListener('fetch', e => { const q = e.request, u = new URL(q.url); if (q.method === 'GET' && u.origin === self.location.origin && !u.pathname.endsWith('/sw.js')) e.respondWith(answer(q, u)); });
