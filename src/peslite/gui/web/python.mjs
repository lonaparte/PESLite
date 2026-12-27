// Start PESLite in Pyodide inside a Web Worker of the static web edition.
//
// Where everything comes from is in the site's settings, which the site builder writes into
// config.mjs. The worker reports each step to the page, so a first visit shows what it is
// downloading.

import * as config from "./config.mjs";

/** The workspace's directory in every worker's file system. */
export const ROOT = "/workspace";

/** Post a progress message to the page; `stage` names the step, `detail` says more. */
export function progress(stage, detail = "", extra = {}) {
  self.postMessage({ type: "progress", stage, detail, ...extra });
}

const quiet = { messageCallback: () => {}, errorCallback: (text) => progress("python", text) };

/**
 * Load Python and PESLite and change to the workspace. `config.packages` names the packages
 * Pyodide has built that PESLite needs to start (numpy, scipy, ...) and `config.requirements`
 * PESLite's own wheels; both load together, without a package index. `onOutput(text)` receives
 * everything Python prints, line by line.
 */
export async function bootPython({ onOutput } = {}) {
  progress("python", "Loading Python (Pyodide)");
  const indexURL = config.pyodide;
  const { loadPyodide } = await import(/* @vite-ignore */ `${indexURL}pyodide.mjs`);
  const write = (text) => onOutput?.(text);
  const pyodide = await loadPyodide({ indexURL, stdout: write, stderr: write });
  progress("python", "Loading PESLite and its dependencies");
  const wheels = config.requirements.map((wheel) => new URL(wheel, import.meta.url).href);
  await pyodide.loadPackage([...config.packages, ...wheels], quiet);
  pyodide.FS.mkdirTree(ROOT);
  pyodide.runPython(`
import os, warnings
os.chdir(${JSON.stringify(ROOT)})
# Show each warning once, without the interpreter's own paths.
warnings.simplefilter("once")
warnings.formatwarning = lambda message, category, *_: f"{category.__name__}: {message}\\n"
`);
  return pyodide;
}

const complete = new WeakMap();
/**
 * The packages of a standard installation that starting does not need (`config.onDemand`,
 * such as matplotlib for plots). Whatever executes a project's addons or the command line in
 * Python waits for them, so that it finds what a desktop installation has.
 */
export function completePython(pyodide) {
  if (!complete.has(pyodide)) complete.set(pyodide, pyodide.loadPackage(config.onDemand, quiet));
  return complete.get(pyodide);
}

/** Write bytes or text, creating parent directories. */
export function writeFile(pyodide, path, data) {
  const parent = path.slice(0, path.lastIndexOf("/"));
  if (parent) pyodide.FS.mkdirTree(parent);
  pyodide.FS.writeFile(path, data);
}

/** The files under `directory` as [path, stat], depth first; none if it does not exist. */
export function* walk(FS, directory) {
  if (!FS.analyzePath(directory).exists) return;
  for (const name of FS.readdir(directory)) {
    if (name === "." || name === "..") continue;
    const path = `${directory}/${name}`;
    const stat = FS.stat(path);
    if (FS.isDir(stat.mode)) yield* walk(FS, path);
    else if (FS.isFile(stat.mode)) yield [path, stat];
  }
}

export const errorText = (error) => {
  const lines = String(error?.message ?? error).trim().split("\n");
  return lines[lines.length - 1] || "unknown error";
};
