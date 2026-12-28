// The page's side of the kernel: a worker that is started with the page, so that the kernel is
// compiled, instantiated and warmed before the first model is ready.
//
//   const simulator = new Simulator();                       // as early as the page can
//   const result = await simulator.run(modelBytes, { onRows });   // { tables, cache, timings, generated } or undefined
//
// run() may be called as soon as a model exists, before anyone asks for its result: the rows are
// then there when they are wanted. A newer run() replaces an older one, whose promise gives undefined.
export class Simulator {
  /**
   * `kernel`: the URL of pesk.wasm, or the kernel compiled already (a WebAssembly.Module or a
   * promise of one). A page does best to start that itself, in its HTML, so that the kernel is
   * on its way while this script and the worker's are still being fetched one after the other:
   *   <script>window.kernel = WebAssembly.compileStreaming(fetch("pesk.wasm"));</script>
   */
  constructor({ kernel = new URL("./peslite-kernel.wasm", import.meta.url), warm = new URL("./warm.bin", import.meta.url),
                worker = new URL("./worker.mjs", import.meta.url) } = {}) {
    const url = String(new URL("./peslite-kernel.wasm", import.meta.url));
    // (a kernel that could not be compiled ahead is fetched by the worker, which says what is wrong with it)
    this.kernel = typeof kernel === "string" || kernel instanceof URL ? String(kernel) : Promise.resolve(kernel).catch(() => url);
    this.urls = { warm: warm ? String(warm) : undefined, worker };
    this.id = 0;
    this.job = undefined;
    this.start();
  }

  start() {
    /** What starting the kernel took, once known: { kernel_compile_ms, kernel_instantiate_ms, warm_ms, warm_interrupted }. */
    this.started = {};
    this.worker = new Worker(this.urls.worker, { type: "module" });
    this.worker.onmessage = ({ data }) => this.receive(data);
    this.worker.onerror = (event) => this.fail(new Error(event.message ?? "the kernel's worker stopped"));
    const worker = this.worker;
    Promise.resolve(this.kernel).then((kernel) => worker.postMessage({ type: "open", kernel, warm: this.urls.warm }));
  }

  /**
   * Give up the run in progress, whatever the worker is doing: a model can contain a computation
   * that does not end, and only ending the worker ends that. A new worker takes its place; the
   * browser still has the kernel's compiled code.
   */
  stop() {
    this.worker.terminate();
    this.job?.resolve(undefined);
    this.job = undefined;
    this.start();
  }

  /**
   * Run a model (its bytes; they are handed to the worker and are gone from the caller's array).
   * `onRows(tables, done)` is called with each batch of new rows while the run goes on.
   * The result: { tables, cache, timings, generated: { modules, bytes, functions } }.
   * `stress` (a seed) tests the exits of generated code: slower, the same rows.
   */
  run(bytes, { onRows, vectorize = true, cache = true, stress = 0 } = {}) {
    this.job?.resolve(undefined);
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.job = { id, resolve, reject, onRows, parts: {}, columns: {}, widths: {} };
      this.worker.postMessage({ type: "model", id, bytes, vectorize, cache, stress }, [bytes.buffer]);
    });
  }

  receive(data) {
    if (data.type === "opened") Object.assign(this.started, data.timings);
    else if (data.type === "warm") Object.assign(this.started, { warm_ms: data.ms, warm_interrupted: data.interrupted });
    const job = this.job;
    if (!job || data.id !== job.id) return;
    if (data.type === "error") this.fail(new Error(data.message));
    else if (data.type === "ready") job.cache = data.cache;
    else if (data.type === "rows") {
      for (const [name, table] of Object.entries(data.tables)) {
        (job.parts[name] ??= []).push(table.data);
        job.columns[name] = table.columns;
        job.widths[name] = table.width;
      }
      job.onRows?.(data.tables, data.done);
      if (!data.done) return;
      const tables = {};
      for (const [name, parts] of Object.entries(job.parts)) {
        const data = new Float64Array(parts.reduce((sum, part) => sum + part.length, 0));
        let at = 0;
        for (const part of parts) { data.set(part, at); at += part.length; }
        const width = job.widths[name];
        tables[name] = { columns: job.columns[name], width, rows: width ? data.length / width : 0, data };
      }
      this.job = undefined;
      job.resolve({ tables, cache: job.cache, timings: { ...data.timings, run_ms: data.run_ms }, generated: data.generated });
    }
  }

  fail(error) {
    const job = this.job;
    this.job = undefined;
    job?.reject(error);
  }

  close() { this.worker.terminate(); }
}
