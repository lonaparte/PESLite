// Simulation runs of the web edition, in a Web Worker of their own.
//
// The desktop GUI starts the command line in a new process. Here a run starts from an empty
// workspace in an interpreter that has run nothing, or only earlier runs of a project without
// Python addons, which leave nothing behind that a run reads; the page keeps a worker ready.
// Stop terminates the worker.
//
// The page sends { type: "run", argv, path, files, outputs, engine, exportable }. The worker
// answers with { type: "log", text } lines, { type: "output", appends, deleted } as the
// results grow (stream.mjs), and finally { type: "done", exitCode }, or { type: "done", finish }
// for a WebAssembly run, whose summary the workspace host reports as the command line would.
// { type: "failed", error } says that Python did not start: the worker serves no run.
//
// Engines. "python" runs the command line in Pyodide. "wasm" exports the case to C++ with
// the same code as `peslite export CASE common`, compiles it with Clang built as WebAssembly
// unless this browser already holds the program, and runs it. Parameter values are not part
// of the program, so changing them reuses the build, and a case whose sources are as they
// were for an earlier run starts at once, without Python. "auto" uses WebAssembly for a plain
// simulation file and falls back to Python when the case cannot be exported or compiled.

import { openCache } from "./cache.mjs";
import { compileProgram } from "./compile.mjs";
import * as config from "./config.mjs";
import { ROOT, bootPython, completePython, errorText, progress, walk, writeFile } from "./python.mjs";
import { programFiles, runProgram } from "./run.mjs";
import { database } from "./storage.mjs";
import { ResultStream } from "./stream.mjs";

// Part of every build key: a different compiler, flag or program interface is a new build.
// -O1: the compiler runs in the browser, where a visitor waits for it; against -O3 it takes a
// fifth less time and the program a tenth more, with the same results.
const FLAGS = ["-O1", "-DNDEBUG", "-std=c++17", "-fno-exceptions",
               "-Wl,--threads=1,--strip-all,-z,stack-size=8388608"];
const RUNTIME_ABI = "peslite-run-1";
// Part of every export memo's key: what a memo holds.
const MEMO_FORMAT = 3;

const log = (text) => self.postMessage({ type: "log", text });

// Only a Python run needs its own interpreter.
let runtime;
function python() {
  return runtime ??= bootPython({ onOutput: log }).then((pyodide) => {
    self.postMessage({ type: "ready" });
    return pyodide;
  }, (error) => { throw Object.assign(error, { boot: true }); });
}

const cache = database().catch(() => null).then((db) =>
  openCache({ database: db, maxBytes: config.compiledProgramsBytes }));
// The module of the program this worker ran last.
let loaded = { key: null, module: null };
let shim = null;
let clang = null;
let stream = null;

const encoder = new TextEncoder();
async function sha256(text) {
  const digest = await crypto.subtle.digest("SHA-256", encoder.encode(text));
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

// ------------------------------------------------------------------------------ Python
// What a run finds in its workspace, by path, as a stamp: the sources, and an empty
// placeholder for each result the workspace holds, so that a run replaces or deletes those as
// the command line does on disk. Only what a run changes is sent back.
const placed = new Map();
const stamp = ({ ino, size, mtime }) => `${ino}:${size}:${+mtime}`;

/** Start a run's workspace over, as a new process finds it, and show warnings again. */
function place(pyodide, files, outputs) {
  const { FS } = pyodide;
  const remove = (path) => {
    if (FS.isDir(FS.stat(path).mode)) {
      for (const name of FS.readdir(path)) {
        if (name !== "." && name !== "..") remove(`${path}/${name}`);
      }
      if (path !== ROOT) FS.rmdir(path);
    } else {
      FS.unlink(path);
    }
  };
  remove(ROOT);
  placed.clear();
  for (const [path, text] of Object.entries(files)) writeFile(pyodide, `${ROOT}/${path}`, text);
  for (const path of outputs) {
    writeFile(pyodide, `${ROOT}/${path}`, new Uint8Array());
    placed.set(path, stamp(FS.stat(`${ROOT}/${path}`)));
  }
  pyodide.runPython('import warnings; warnings.resetwarnings(); warnings.simplefilter("once")');
}

/** Bytes `start` to `end` of a file in Pyodide's file system. */
function readRange(FS, path, start, end) {
  const data = new Uint8Array(Math.max(0, end - start));
  const file = FS.open(path, "r");
  try {
    FS.read(file, data, 0, data.length, start);
  } finally {
    FS.close(file);
  }
  return data;
}

/** A Python run's results for the stream: those it changed, and those it removed. */
function workspaceResults({ FS }) {
  const files = [];
  for (const [path, stat] of walk(FS, `${ROOT}/${config.results}`)) {
    const relative = path.slice(ROOT.length + 1);
    if (placed.get(relative) !== stamp(stat))
      files.push([relative, stat.ino, stamp(stat), stat.size,
                  (start) => readRange(FS, path, start, stat.size)]);
  }
  return [files, [...placed.keys()].filter((path) => !FS.analyzePath(`${ROOT}/${path}`).exists)];
}

async function runPython(argv, files, outputs) {
  const pyodide = await python();
  await completePython(pyodide);
  place(pyodide, files, outputs);
  const browser = pyodide.pyimport("peslite.gui.browser");
  // Python writes its files through the file system's write: after one, send what changed
  // when a batch is due.
  const { FS } = pyodide;
  const write = FS.write;
  FS.write = function (...call) {
    const written = write.apply(this, call);
    if (stream.due()) stream.send(...workspaceResults(pyodide));
    return written;
  };
  try {
    return browser.run_cli(argv);
  } finally {
    FS.write = write;
    browser.destroy();
    stream.send(...workspaceResults(pyodide));
  }
}

// ------------------------------------------------------------------------------ WebAssembly
async function compile(source) {
  if (!clang) {
    log("Loading the C++ compiler (Clang built as WebAssembly; about 100 MB the first time, then from the browser cache)...");
    const module = await import(config.clang);
    // Fetch the compiler's files now, so that the page can show the download.
    await module.runLLVM(null, {}, {
      fetchProgress: ({ totalLength, doneLength }) =>
        progress("download", "the C++ compiler", { done: doneLength, total: totalLength }),
    });
    clang = module;
  }
  progress("compile", "Compiling this case's C++ to WebAssembly in your browser");
  try {
    return await compileProgram(clang, source, FLAGS);
  } finally {
    progress("", "");
  }
}

/** Request C++ from the workspace interpreter without starting a second one. */
async function exportCase(path) {
  log(`Exporting ${path.split("/").pop()} to C++ (peslite export … common)...`);
  const { port1, port2 } = new MessageChannel();
  const prepared = await new Promise((resolve, reject) => {
    port1.onmessage = ({ data }) => {
      port1.close();
      if (data.ok) resolve(data.result);
      else reject(new Error(data.error));
    };
    self.postMessage({ type: "export", path, port: port2 }, [port2]);
  });
  prepared.printed.forEach(log);
  log(`Exported in ${prepared.seconds.toFixed(1)} s.`);
  const key = await sha256([RUNTIME_ABI, config.toolchain, ...FLAGS, prepared.structure].join("\0"));
  return { ...prepared, key };
}

/** Reuse the export for unchanged sources and the compiled program for unchanged structure. */
async function runWasm(path, files) {
  const store = await cache;
  const sources = Object.keys(files).sort().map((name) => [name, files[name]]);
  const memo = `export:${await sha256(JSON.stringify([config.version, MEMO_FORMAT, path, sources]))}`;
  const remember = (value) => store.put(memo, encoder.encode(JSON.stringify(value))).catch(() => {});
  const kept = await store.get(memo);
  let prepared = kept && JSON.parse(new TextDecoder().decode(kept));
  // The program as this worker's module, or its bytes from the browser.
  const held = async () => loaded.key === prepared.key || await store.get(prepared.key);
  let program = prepared && await held();
  let detail = "cached build";
  if (program) {
    prepared.printed.forEach(log);
    log("Nothing changed since this case was last exported here: reusing that export.");
  } else {
    prepared = await exportCase(path);
    program = await held();
    if (!program) {
      log("Compiling C++ to WebAssembly in your browser; this case structure has not been built here before...");
      const started = performance.now();
      program = await compile(prepared.source);
      detail = `compiled in ${((performance.now() - started) / 1000).toFixed(1)} s`;
      log(`${detail[0].toUpperCase()}${detail.slice(1)} (${(program.byteLength / 1024).toFixed(0)} KiB); kept in this browser for later runs.`);
      // A full quota costs a compile next time, not this run.
      await store.put(prepared.key, program).catch((error) => log(`(could not keep the build: ${errorText(error)})`));
    }
    const { source, ...memoized } = prepared;
    await remember(memoized);
  }
  if (program !== true) loaded = { key: prepared.key, module: await WebAssembly.compile(program) };
  shim ??= await import(config.wasiShim);
  const out = new Map();
  const results = () => [...programFiles(out, prepared.out)].map(([name, file]) =>
    [name, file, file.data.byteLength, file.data.byteLength, (start) => file.data.slice(start)]);
  // As the command line does, a run first removes the results it replaces.
  stream.send([], prepared.cleared.map((name) => `${prepared.out}/${name}`));
  const { exitCode, seconds } = runProgram(shim, loaded.module, out, {
    args: ["--set", "-", "--out", "/out"],
    stdin: prepared.assignments,
    onOutput: log,
    onWrite: () => { if (stream.due()) stream.send(results()); },
  });
  stream.send(results());
  if (!out.has("summary.json")) {
    log(`error: the WebAssembly program exited with code ${exitCode} and wrote no summary`);
    return { exitCode: exitCode || 1 };
  }
  return { finish: { path, seconds, detail: `WebAssembly, ${detail}` } };
}

async function run({ argv, path, files, outputs, engine, exportable }) {
  stream = new ResultStream((batch, transfer) =>
    self.postMessage({ type: "output", ...batch }, transfer), config.resultsIntervalMs);
  log(`$ peslite ${argv.map((word) => (word.startsWith(`${ROOT}/`) ? word.slice(ROOT.length + 1) : word)).join(" ")}`);
  if (engine === "wasm" && !exportable) {
    log("WebAssembly runs a plain simulation file without project addons; this run uses Python.");
  } else if (engine !== "python" && exportable) {
    try {
      return await runWasm(path, files);
    } catch (error) {
      if (engine === "wasm") {
        log(`error: ${errorText(error)}`);
        return { exitCode: 1 };
      }
      log(`WebAssembly is not available for this case (${errorText(error)}); running in Python.`);
    }
  }
  return { exitCode: await runPython(argv, files, outputs) };
}

self.onmessage = async ({ data }) => {
  if (data.type !== "run") return;
  let outcome;
  try {
    outcome = await run(data);
  } catch (error) {
    if (error.boot) return self.postMessage({ type: "failed", error: errorText(error) });
    log(`error: ${errorText(error)}`);
    outcome = { exitCode: 1 };
  }
  self.postMessage({ type: "done", ...outcome });
};
