// Compiled programs kept in the browser: in the site's database (storage.mjs), or in memory
// where it cannot be opened. The least recently used programs go first once the total exceeds
// `maxBytes` (the site's settings: [browser] compiled-programs-mib).

import { completion, request } from "./storage.mjs";

/**
 * Open the cache in `database` (an IDBDatabase, or null for memory): `get(key)` returns a
 * Uint8Array or undefined, `put(key, bytes)` stores one and makes room for it.
 */
export function openCache({ database, maxBytes }) {
  const store = database ? indexedDbStore(database) : memoryStore();
  return {
    get: (key) => store.read(key),
    async put(key, bytes) {
      if (bytes.byteLength > maxBytes) return;
      await store.write(key, bytes);
      const entries = (await store.list()).sort((a, b) => a.used - b.used);
      let total = entries.reduce((sum, entry) => sum + entry.size, 0);
      for (const entry of entries) {
        if (total <= maxBytes) break;
        if (entry.key === key) continue;
        await store.remove(entry.key);
        total -= entry.size;
      }
    },
  };
}

function memoryStore() {
  const builds = new Map();
  return {
    list: async () => [...builds].map(([key, { bytes, used }]) => ({ key, size: bytes.byteLength, used })),
    async read(key) {
      const build = builds.get(key);
      if (build) build.used = Date.now();
      return build?.bytes;
    },
    write: async (key, bytes) => { builds.set(key, { bytes, used: Date.now() }); },
    remove: async (key) => { builds.delete(key); },
  };
}

// "builds" holds the modules, "entries" their sizes and times of use, so that listing never
// reads a module. Each operation is one transaction: another tab sees a build with its entry.
function indexedDbStore(db) {
  const change = async (update) => {
    const transaction = db.transaction(["builds", "entries"], "readwrite");
    const result = update(transaction.objectStore("builds"), transaction.objectStore("entries"));
    await completion(transaction);
    return result;
  };
  return {
    list: () => request(db.transaction("entries").objectStore("entries").getAll()),
    // A read also notes the use, in the same transaction.
    read: (key) => change((builds, entries) => new Promise((resolve) => {
      builds.get(key).onsuccess = ({ target }) => {
        const bytes = target.result ?? undefined;
        if (bytes) entries.put({ key, size: bytes.byteLength, used: Date.now() });
        resolve(bytes);
      };
    })),
    // slice(): store exactly these bytes, not the whole buffer a view may belong to.
    write: (key, bytes) => change((builds, entries) => {
      builds.put(bytes.slice(), key);
      entries.put({ key, size: bytes.byteLength, used: Date.now() });
    }),
    remove: (key) => change((builds, entries) => {
      builds.delete(key);
      entries.delete(key);
    }),
  };
}
