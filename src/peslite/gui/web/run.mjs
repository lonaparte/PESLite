// Run a WASI program against an in-memory file system.

const encoder = new TextEncoder();

/**
 * Run `module` (a WebAssembly.Module) synchronously and return its exit code and run time.
 *
 * The program sees `args` after its own name and reads `stdin`. `out` is its directory
 * `/out`: a Map from name to the shim's file (with `data`) or directory (with `contents`),
 * which `onWrite()` may look at after each write of the program. `shim` is
 * @bjorn3/browser_wasi_shim.
 */
export function runProgram(shim, module, out, { args = [], stdin = "", onOutput, onWrite } = {}) {
  const { WASI, File, OpenFile, ConsoleStdout, PreopenDirectory } = shim;
  const wasi = new WASI(["peslite", ...args], [], [
    new OpenFile(new File(encoder.encode(stdin), { readonly: true })),
    ConsoleStdout.lineBuffered(onOutput),
    ConsoleStdout.lineBuffered(onOutput),
    new PreopenDirectory("/out", out),
  ], { debug: false });
  const write = wasi.wasiImport.fd_write;
  wasi.wasiImport.fd_write = (...call) => {
    const result = write(...call);
    onWrite();
    return result;
  };
  const instance = new WebAssembly.Instance(module, { wasi_snapshot_preview1: wasi.wasiImport });
  const started = performance.now();
  const exitCode = wasi.start(instance);
  return { exitCode, seconds: (performance.now() - started) / 1000 };
}

/** The files under a directory of the shim as [path, file], with paths under `prefix`. */
export function* programFiles(directory, prefix) {
  for (const [name, entry] of directory) {
    if (entry.contents instanceof Map) yield* programFiles(entry.contents, `${prefix}/${name}`);
    else yield [`${prefix}/${name}`, entry];
  }
}
