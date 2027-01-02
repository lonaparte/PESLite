// The page's side of the kernel: a worker that is started with the page, so that the kernel is
// compiled, instantiated and warmed before the first model is ready.
//
//   const simulator = new Simulator();                       // as early as the page can
//   const result = await simulator.run(modelBytes, { onRows });   // { tables, cache, timings, generated } or undefined
//
// run() may be called as soon as a model exists, before anyone asks for its result and before the
// kernel is there: the rows are then there when they are wanted. A newer run() replaces an older
// one, whose promise gives undefined.
export class Simulator {
  /**
   * `kernel`: the URL of peslite-kernel.wasm, or the kernel compiled already (a WebAssembly.Module or a
   * promise of one). `worker`: the URL of worker.mjs, or the worker itself. A page does best to
   * start both itself, in its HTML, so that they are on their way while this script is still
   * being fetched:
   *   <script>
   *     window.kernel = WebAssembly.compileStreaming(fetch("peslite-kernel.wasm"));
   *     window.kernelWorker = new Worker("worker.mjs", { type: "module" });
   *     navigator.storage?.getDirectory?.().catch(() => {});   // where the worker keeps prepared models
   *   </script>
   */
  constructor({ kernel = new URL("./peslite-kernel.wasm", import.meta.url), warm = new URL("./warm.bin", import.meta.url),
                worker = new URL("./worker.mjs", import.meta.url) } = {}) {
    const url = String(new URL("./peslite-kernel.wasm", import.meta.url));
    // (a kernel that could not be compiled ahead is fetched by the worker, which says what is wrong with it)
    this.kernel = typeof kernel === "string" || kernel instanceof URL ? String(kernel) : Promise.resolve(kernel).catch(() => url);
    // (a worker made ahead serves once: if it has to be replaced, the replacement is made from this module's neighbour)
    this.urls = { warm: warm ? String(warm) : undefined, worker: worker instanceof Worker ? new URL("./worker.mjs", import.meta.url) : worker };
    this.id = 0;
    this.job = undefined;
    /**
     * The rows to show: those of the newest run that has delivered any, as they have come so far:
     * { name: { columns, width, rows, data: Float64Array } }. The rows of a run that was replaced
     * stay here until the first rows of its successor arrive, so a display never has to go empty
     * between two runs.
     */
    this.shown = undefined;
    this.start(worker instanceof Worker ? worker : undefined);
  }

  start(worker = new Worker(this.urls.worker, { type: "module" })) {
    /**
     * What starting the kernel took, once known: { kernel_compile_ms, kernel_instantiate_ms, warm_ms, warm_interrupted },
     * and `at`: when things happened, in ms on the page's clock (which starts with the navigation).
     */
    this.started = { at: { simulator_started: performance.now() } };
    this.worker = worker;
    worker.onmessage = ({ data }) => this.receive(data);
    worker.onerror = (event) => this.fail(new Error(event.message ?? "the kernel's worker stopped"));
    const started = this.started;
    Promise.resolve(this.kernel).then((kernel) => {
      started.at.kernel_compiled = performance.now();
      worker.postMessage({ type: "open", kernel, warm: this.urls.warm });
    });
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
   * `onRows(tables, done)` is called with each batch of new rows while the run goes on; the next
   * batch is not sent before it has returned (or what it returns has settled), so rows that come
   * faster than they are dealt with arrive as fewer, larger batches.
   * The result: { tables, cache, timings, generated: { modules, bytes, functions } }.
   * `points`, for a caller that draws the rows as they come: the number of points its drawing has
   * for the whole run. Where several rows fall into one point, `onRows` and `shown` get them
   * reduced: the first row, then two rows per point, with each column's lowest and highest value
   * there in the order they came, so that a waveform that switches between two points shows as
   * the band it covers and not as whatever it was at the point. The result's tables are the
   * recorded rows all the same.
   * `stress` (a seed) tests the exits of generated code: slower, the same rows.
   */
  run(bytes, { onRows, vectorize = true, cache = true, stress = 0, timeline = false, points = 0 } = {}) {
    this.job?.resolve(undefined);
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.job = { id, resolve, reject, onRows, tables: {} };
      this.worker.postMessage({ type: "model", id, bytes, vectorize, cache, stress, timeline, points }, [bytes.buffer]);
    });
  }

  receive(data) {
    // (the worker's clock started when the worker did: `origin` says when that was)
    const at = (marks, origin) => { for (const [mark, t] of Object.entries(marks)) this.started.at[mark] = t + origin - performance.timeOrigin; };
    if (data.type === "opened") {
      Object.assign(this.started, data.timings);
      at(data.at, data.origin);
      this.started.at.kernel_ready = performance.now();
    } else if (data.type === "warm") {
      Object.assign(this.started, { warm_ms: data.ms, warm_interrupted: data.interrupted });
      this.started.at.warm_ended = performance.now();
    }
    const job = this.job;
    if (!job || data.id !== job.id) return;
    if (data.type === "error") this.fail(new Error(data.message));
    else if (data.type === "ready") {
      job.cache = data.cache;
      at(data.at, data.origin);
    }
    else if (data.type === "rows") {
      // Each table is put together as its rows come, in room made once for as many rows as the
      // worker expects (and for as much again whenever that was not enough): the result is then
      // there with the last rows, where copying all of them at the end took as long as the worker
      // had taken to copy them out.
      for (const [name, table] of Object.entries(data.tables)) {
        const mine = job.tables[name] ??= { columns: table.columns, width: table.width, rows: 0, room: new Float64Array(Math.max(table.data.length, (data.expected ?? 0) * table.width)) };
        const from = mine.rows * mine.width, to = from + table.data.length;
        if (to > mine.room.length) {
          const larger = new Float64Array(Math.max(to, 2 * mine.room.length));
          larger.set(mine.room.subarray(0, from));
          mine.room = larger;
        }
        mine.room.set(table.data, from);
        mine.rows += table.rows;
        mine.data = mine.room.subarray(0, to);
      }
      // from its first rows on, this run is the one to show
      this.shown = job.tables;
      const worker = this.worker, taken = () => worker.postMessage({ type: "taken", id: job.id });
      try { Promise.resolve(job.onRows?.(data.tables, data.done)).then(taken, taken); } catch (error) { taken(); throw error; }
      if (!data.done) return;
      // the recorded rows: as the worker sends them at the end of a run that was drawn, else what the batches have come to
      const tables = data.exact ?? Object.fromEntries(Object.entries(job.tables).map(([name, { columns, width, rows, data }]) => [name, { columns, width, rows, data }]));
      this.job = undefined;
      job.resolve({ tables, cache: job.cache, timings: { ...data.timings, run_ms: data.run_ms }, generated: data.generated, timeline: data.timeline });
    }
  }

  fail(error) {
    const job = this.job;
    this.job = undefined;
    job?.reject(error);
  }

  close() { this.worker.terminate(); }
}

/**
 * Several simulators side by side, for runs that are wanted together (the points of a parameter
 * sweep): each has a worker of its own, and all share the kernel's compiled code. The first is
 * warmed, which warms the code for all of them.
 *
 *   const pool = new Pool(4, { kernel: window.kernel });
 *   const results = await Promise.all(models.map((bytes) => pool.run(bytes)));
 */
export class Pool {
  constructor(count = Math.max(1, (globalThis.navigator?.hardwareConcurrency ?? 2) - 1), { kernel, warm, worker } = {}) {
    // (a worker made ahead can serve one of them)
    this.free = Array.from({ length: count }, (_, at) => new Simulator({ kernel, ...(at ? { warm: null } : { warm, worker }) }));
    this.all = [...this.free];
    this.waiting = [];
  }

  /** As Simulator.run, except that a run waits for a simulator to be free where that one would replace the run before. */
  async run(bytes, options) {
    const simulator = this.free.pop() ?? await new Promise((resolve) => this.waiting.push(resolve));
    try { return await simulator.run(bytes, options); } finally {
      const next = this.waiting.shift();
      if (next) next(simulator); else this.free.push(simulator);
    }
  }

  close() { for (const simulator of this.all) simulator.close(); }
}
