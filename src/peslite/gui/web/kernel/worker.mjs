// The kernel in a worker: one kernel for the life of the page, warmed while there is nothing to do,
// one model at a time. The page side is simulator.mjs.
//
//   in   { type: "open", kernel: URL, warm: URL or undefined }
//        { type: "model", id, bytes: Uint8Array, vectorize, cache, stress }   the newest model replaces any other
//   out  { type: "opened", timings }                                   the kernel is compiled and instantiated
//        { type: "warm", ms, interrupted }                             the warm-up ended, or made way for a model
//        { type: "ready", id, cache }                                  the model is loaded and prepared
//        { type: "rows", id, tables, done, run_ms }                    the rows recorded since the last message;
//                                                                      with the last ones: timings, generated
//        { type: "error", id, message }
import { open, browserStore } from "./kernel.mjs";

const now = () => performance.now();
const store = browserStore();
let opened;        // a promise of the kernel
let newest = 0;    // the id of the newest model; work for an older one stops at its next pause
let busy = Promise.resolve();   // the kernel does one thing at a time: work is chained here

// One turn of the event loop, so that a message that came in the meantime is seen. (A zero timer would
// do the same, but browsers stretch repeated zero timers to 4 ms.)
const channel = new MessageChannel();
const turn = () => new Promise((resolve) => { channel.port1.onmessage = resolve; channel.port2.postMessage(0); });

// A piece of a run takes about this long (a frame of the page, more or less) once the run is under way.
const PIECE_MS = 12;

async function start({ kernel, warm }) {
  const [k, model] = await Promise.all([open(kernel), warm ? fetch(warm).then((r) => (r.ok ? r.arrayBuffer() : undefined), () => undefined) : undefined]);
  postMessage({ type: "opened", timings: k.opened });
  if (model) {
    // warming makes way for a model at once: the model's own run warms what is left
    const interrupted = async () => {
      await turn();
      return newest !== 0;
    };
    const ms = await k.warm(new Uint8Array(model), { interrupted });
    postMessage({ type: "warm", ms, interrupted: newest !== 0 });
  }
  return k;
}

async function simulate({ id, bytes, vectorize = true, cache = true, stress = 0 }) {
  const k = await opened;
  if (newest !== id) return;
  await k.prepare(bytes, { vectorize, store: cache ? store : undefined });
  if (stress) k.stress(stress);
  postMessage({ type: "ready", id, cache: k.cache });
  const began = now(), taken = {};
  // hand on the rows recorded since the last time
  const send = (done) => {
    const tables = k.tables(taken), buffers = [];
    for (const [name, table] of Object.entries(tables)) {
      taken[name] = (taken[name] ?? 0) + table.rows;
      buffers.push(table.data.buffer);
    }
    const end = done ? { timings: k.timings, generated: { modules: k.modules, bytes: k.moduleBytes, functions: k.tiers() } } : {};
    postMessage({ type: "rows", id, tables, done, run_ms: now() - began, ...end }, buffers);
  };
  k.start();
  // The first row alone, so that the first stretch of the result leaves at once: it needs no generated
  // code. No function has any at the start; the kernel ends a piece early when it wants functions
  // generated, so the run goes over to generated code as it shows what it uses. The rows are handed
  // on, and a newer model is looked for, every PIECE_MS or so: a piece is as many rows as should
  // take what is left of that time, at the pace of the last one.
  let rows = 1, done = false, handed = now();
  while (!done) {
    const before = k.rows, t0 = now();
    done = await k.advance(rows);
    const t1 = now(), pace = (k.rows - before) / Math.max(t1 - t0, 0.05);
    if (done || before === 0 || t1 - handed >= PIECE_MS) {
      send(done);
      await turn();
      if (newest !== id) return;
      handed = now();
    }
    rows = Math.max(1, Math.round(pace * (PIECE_MS - (now() - handed))));
  }
  await k.keep();
}

self.onmessage = ({ data }) => {
  const fail = (error) => postMessage({ type: "error", id: data.id, message: String(error?.message ?? error) });
  if (data.type === "open") {
    opened = start(data);
    opened.catch(fail);
  } else if (data.type === "model") {
    newest = data.id;
    busy = busy.then(() => simulate(data)).catch(async (error) => {
      fail(error);
      // A model that stops (its own check, an index outside a table) leaves the instance where it
      // stopped: the next model gets a fresh one, which shares the compiled code.
      const k = await opened.catch(() => undefined);
      if (k) opened = open(k.module);
    });
  }
};
