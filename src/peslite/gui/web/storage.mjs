// Everything the web edition keeps in the browser is in one IndexedDB database, named in the
// site's settings ([browser] database): the workspace's files, the compiled programs and the
// page's settings. Downloaded files stay in the browser's own HTTP cache. Clearing this site's
// data in the browser removes all of it.

import * as config from "./config.mjs";

const VERSION = 1;
// "files": the workspace, by path. "builds" and "entries": compiled programs and their sizes
// and times of use (cache.mjs). "settings": the page's choices, such as the engine.
const STORES = [["files", "path"], ["builds", null], ["entries", "key"], ["settings", null]];

export const request = (operation) => new Promise((resolve, reject) => {
  operation.onsuccess = () => resolve(operation.result);
  operation.onerror = () => reject(operation.error);
});

export const completion = (transaction) => new Promise((resolve, reject) => {
  transaction.oncomplete = () => resolve();
  transaction.onerror = transaction.onabort = () => reject(transaction.error);
});

let opened = null;
/** The site's database, opened once per worker. Rejects where IndexedDB is unavailable. */
export function database() {
  opened ??= new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") throw new Error("this browser has no IndexedDB");
    const opening = indexedDB.open(config.database, VERSION);
    opening.onupgradeneeded = () => {
      for (const [name, keyPath] of STORES) {
        if (!opening.result.objectStoreNames.contains(name)) {
          opening.result.createObjectStore(name, keyPath ? { keyPath } : undefined);
        }
      }
    };
    opening.onsuccess = () => {
      // A later version of the site in another tab may need to upgrade the database.
      opening.result.onversionchange = () => opening.result.close();
      resolve(opening.result);
    };
    opening.onerror = () => reject(opening.error);
  });
  return opened;
}

// ------------------------------------------------------------------------------ workspace
const join = (root, path) => `${root}/${path}`;

/** What is in the workspace now: path → "dir" or "modified:size" for each file. */
function scan(FS, root) {
  const found = new Map();
  const walk = (relative) => {
    for (const name of FS.readdir(relative ? join(root, relative) : root)) {
      if (name === "." || name === "..") continue;
      const path = relative ? `${relative}/${name}` : name;
      const stat = FS.stat(join(root, path));
      if (FS.isDir(stat.mode)) {
        found.set(path, "dir");
        walk(path);
      } else {
        found.set(path, `${Number(stat.mtime)}:${stat.size}`);
      }
    }
  };
  walk("");
  return found;
}

/**
 * Write the stored workspace into `root` of a Pyodide file system. Returns what was stored,
 * for `saveWorkspace` to compare with.
 */
export async function loadWorkspace(FS, root) {
  const db = await database();
  // One record at a time: the workspace may hold large results.
  await new Promise((resolve, reject) => {
    const walking = db.transaction("files").objectStore("files").openCursor();
    walking.onerror = () => reject(walking.error);
    walking.onsuccess = () => {
      const cursor = walking.result;
      if (!cursor) return resolve();
      const { path, data, modified } = cursor.value;
      const target = join(root, path);
      if (data === undefined) {
        FS.mkdirTree(target);
      } else {
        FS.mkdirTree(target.slice(0, target.lastIndexOf("/")));
        FS.writeFile(target, data);
        FS.utime(target, modified, modified);
      }
      cursor.continue();
    };
  });
  return scan(FS, root);
}

/**
 * Store what changed in the workspace since `stored` (what `loadWorkspace` or the last save
 * returned) and remove what is gone. Returns the new state.
 */
export async function saveWorkspace(FS, root, stored) {
  const current = scan(FS, root);
  const changed = [];
  for (const [path, state] of current) {
    if (stored.get(path) === state) continue;
    changed.push(state === "dir" ? { path }
      : { path, data: FS.readFile(join(root, path)), modified: Number(state.split(":")[0]) });
  }
  const removed = [...stored.keys()].filter((path) => !current.has(path));
  if (!changed.length && !removed.length) return current;
  const db = await database();
  const transaction = db.transaction("files", "readwrite");
  const files = transaction.objectStore("files");
  for (const record of changed) files.put(record);
  for (const path of removed) files.delete(path);
  await completion(transaction);
  return current;
}

// ------------------------------------------------------------------------------ settings
/** The page's settings as an object. */
export async function readSettings() {
  const db = await database();
  const store = db.transaction("settings").objectStore("settings");
  const [keys, values] = await Promise.all([request(store.getAllKeys()), request(store.getAll())]);
  return Object.fromEntries(keys.map((key, index) => [key, values[index]]));
}

/** Store the given settings. */
export async function writeSettings(values) {
  const db = await database();
  const transaction = db.transaction("settings", "readwrite");
  const store = transaction.objectStore("settings");
  for (const [key, value] of Object.entries(values)) store.put(value, key);
  await completion(transaction);
}
