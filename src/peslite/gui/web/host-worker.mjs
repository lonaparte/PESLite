// The workspace host of the web edition: answers the frontend's requests with PESLite's
// BrowserHost in Pyodide and keeps the workspace and the page's choices in the site's
// database (storage.mjs).
//
// Messages from the page: { id, method, params }. Replies: { id, ok, result | error, status }.
// While starting: { type: "progress", stage, detail }, then { type: "ready", logCharacters }.
// A later { type: "progress", stage: "error", detail } says that this browser keeps nothing.

import * as config from "./config.mjs";
import { ROOT, bootPython, completePython, errorText, progress, walk, writeFile } from "./python.mjs";
import { loadWorkspace, readSettings, saveWorkspace, writeSettings } from "./storage.mjs";

const MARKER = `${ROOT}/.peslite-web.json`;
let pyodide = null;
let host = null;
let browser = null;

// What the database holds of the workspace, or null where this page does not keep it: then
// the workspace lasts as long as the page.
let stored = null;

/** Whether this page is the one that keeps the workspace: one page at a time writes it. */
function exclusive() {
  if (!navigator.locks) return Promise.resolve(true);
  return new Promise((resolve) => navigator.locks.request(
    `peslite:${config.database}`, { ifAvailable: true },
    // Held until this worker ends.
    (lock) => { resolve(lock !== null); return lock && new Promise(() => {}); }));
}

function unkept(reason) {
  stored = null;
  progress("error", `${reason}: what changes here lasts until this page closes. `
    + "Download what you want to keep.");
}

/** Store the workspace's changes; the page is told when that fails. */
async function persist() {
  if (!stored) return;
  try {
    stored = await saveWorkspace(pyodide.FS, ROOT, stored);
  } catch (error) {
    unkept(`This browser could not store the workspace (${errorText(error)})`);
  }
}

const exists = (path) => pyodide.FS.analyzePath(`${ROOT}/${path}`).exists;

/** Refresh the read-only examples when this site changes. */
async function seed() {
  progress("workspace", "Copying the examples into your workspace");
  const examples = (path) => new URL(path, new URL(config.examples, import.meta.url)).href;
  const manifest = await (await fetch(examples("manifest.json"), { cache: "no-cache" })).json();
  const wanted = manifest.files;
  // All at once: on a distant host one request after another costs a round trip each.
  const contents = await Promise.all(wanted.map(async (path) => {
    const response = await fetch(examples(path));
    if (!response.ok) throw new Error(`example ${path}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  }));
  const { FS } = pyodide;
  const keep = new Set(wanted);
  // Outside the results directory, simulation files and debug plans are read-only examples.
  for (const [file] of walk(FS, ROOT)) {
    const path = file.slice(ROOT.length + 1);
    if (!path.startsWith(`${config.results}/`) && /\.(pes|cir|pesdbg)$/.test(path) && !keep.has(path))
      FS.unlink(file);
  }
  wanted.forEach((path, index) => writeFile(pyodide, `${ROOT}/${path}`, contents[index]));
  writeFile(pyodide, MARKER, JSON.stringify({ seeded: config.version }));
  await persist();
}

async function start() {
  const [python, kept] = await Promise.all([
    bootPython({ onOutput: (text) => console.log(text.trimEnd()) }), exclusive()]);
  pyodide = python;
  progress("workspace", "Opening your workspace");
  try {
    stored = await loadWorkspace(pyodide.FS, ROOT);
  } catch (error) {
    unkept(`This browser does not keep the workspace (${errorText(error)})`);
  }
  if (stored && !kept) unkept("PESLite is open in another tab, which keeps the workspace");
  const marker = exists(MARKER.slice(ROOT.length + 1))
    ? JSON.parse(pyodide.FS.readFile(MARKER, { encoding: "utf8" })) : {};
  if (marker.seeded !== config.version) await seed();
  browser = pyodide.pyimport("peslite.gui.browser");
  host = browser.BrowserHost(ROOT);
}


/** A result's path in the file system; results are all a run may write. */
function result(path) {
  if (!path.startsWith(`${config.results}/`)
      || path.split("/").some((part) => !part || part === ".." || part.startsWith(".")))
    throw new Error(`refusing to write ${path}`);
  return `${ROOT}/${path}`;
}

/** Requests answered here rather than by Python: what this browser keeps, and run results. */
async function local(method, params) {
  if (method === "workspace.active") {
    // The file open last, or the example a first visit starts with, if it is still there.
    const { file, engine } = await readSettings().catch(() => ({}));
    return { path: [file, config.openFirst].find((name) => name && exists(name)) ?? "", engine };
  }
  if (method === "workspace.remember") {
    const values = {};
    if (typeof params.path === "string") values.file = params.path;
    if (typeof params.engine === "string") values.engine = params.engine;
    if (stored) await writeSettings(values).catch(() => {});
    return {};
  }
  if (method === "output.write") {
    // Results of a run as they grow, from the run worker: `appends` by workspace path as
    // { offset, data }, where offset 0 starts a file over, and the results the run `deleted`.
    // They are stored with the workspace once, when the run ends (workspace.keep).
    const { FS } = pyodide;
    for (const path of params.deleted) {
      if (exists(path)) FS.unlink(result(path));
    }
    for (const [path, { offset, data }] of Object.entries(params.appends)) {
      if (offset === 0) {
        writeFile(pyodide, result(path), data);
      } else if (exists(path)) {  // not a result deleted from the page meanwhile
        const stream = FS.open(result(path), "r+");
        try { FS.write(stream, data, 0, data.length, offset); } finally { FS.close(stream); }
      }
    }
    return {};
  }
  if (method === "workspace.keep") {
    await persist();
    return {};
  }
  return undefined;
}

async function dispatch(method, params) {
  const answer = await local(method, params);
  if (answer !== undefined) return { ok: true, result: answer };
  // What executes a project's addons finds the packages of a standard installation.
  if (params.trustAddons === true) await completePython(pyodide);
  return JSON.parse(browser.answer_json(host, method, JSON.stringify(params)));
}

const ready = start().then(
  () => self.postMessage({ type: "ready", logCharacters: config.logCharacters }),
  (error) => {
    self.postMessage({ type: "failed", error: errorText(error) });
    throw error;
  });

// Python answers one request at a time: requests wait for the previous one.
let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  const { id, method, params = {} } = data;
  queue = queue.then(async () => {
    let reply;
    try {
      await ready;
      reply = { id, ...(await dispatch(method, params)) };
    } catch (error) {
      reply = { id, ok: false, error: errorText(error) };
    }
    (data.port ?? self).postMessage(reply);
    data.port?.close();
  });
};
