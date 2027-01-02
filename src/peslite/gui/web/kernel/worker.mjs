// The kernel in a worker: one kernel for the life of the page, warmed while there is nothing to do,
// one model at a time. The page side is simulator.mjs.
//
//   in   { type: "open", kernel: URL or WebAssembly.Module, warm: URL or undefined }
//        { type: "model", id, bytes: Uint8Array, vectorize, cache, stress, timeline, points }   the newest model replaces any other
//        { type: "taken", id }                                         the page has dealt with the last rows of this model
//   out  { type: "opened", timings, at, origin }                       the kernel is compiled and instantiated
//        { type: "warm", ms, interrupted }                             the warm-up ended, or made way for a model
//        { type: "ready", id, cache, at, origin }                      the model is prepared (its first row has gone out before)
//        { type: "rows", id, tables, done, run_ms, expected }          the rows recorded since the last message (with
//                                                                      `points`: reduced for a drawing, see Kernel.stream);
//                                                                      with the last ones: timings, generated, timeline,
//                                                                      and with `points` all recorded rows as `exact`
//        { type: "error", id, message }
// A model may come before "open": it waits for the kernel.
import { open, fileStore, browserStore } from "./kernel.mjs";

const now = () => performance.now();
// when things happened, on this worker's clock, for a page that wants to know where its start went
const at = { worker_running: now() };
// (a promise: the file of prepared models is opened while the kernel is on its way)
const store = fileStore().then((files) => { at.store_opened = now(); return files ?? browserStore(); });
const fetched = (url) => fetch(url).then((response) => (response.ok ? response.arrayBuffer() : undefined), () => undefined);
// The model the kernel is warmed with is asked for at once, not when the kernel has come: this worker may
// have been started before anything else of the page.
const ahead = { url: String(new URL("./warm.bin", import.meta.url)) };
ahead.model = fetched(ahead.url);
let arrived;
let opened = new Promise((resolve) => { arrived = resolve; });   // a promise of the kernel
let newest = 0;    // the id of the newest model; work for an older one stops at its next pause
let busy = Promise.resolve();   // the kernel does one thing at a time: work is chained here
// rows messages of the newest model: how many went out, and how many of those the page has dealt with
let sent = 0, taken = 0;

// One turn of the event loop, so that a message that came in the meantime is seen. (A zero timer would
// do the same, but browsers stretch repeated zero timers to 4 ms.)
const channel = new MessageChannel();
const turn = () => new Promise((resolve) => { channel.port1.onmessage = resolve; channel.port2.postMessage(0); });

async function start({ kernel, warm }) {
  at.kernel_received = now();
  const k = await open(kernel);
  at.kernel_instantiated = now();
  postMessage({ type: "opened", timings: k.opened, at, origin: performance.timeOrigin });
  // Warmed when there is nothing else to do, and not at all once a model has come: its own run warms the
  // kernel, and it should not wait for the warm-up's model to arrive.
  busy = busy.then(async () => {
    const model = warm && newest === 0 ? await (warm === ahead.url ? ahead.model : fetched(warm)) : undefined;
    if (!model || newest !== 0) return;
    const interrupted = async () => {
      await turn();
      return newest !== 0;
    };
    const ms = await k.warm(new Uint8Array(model), { interrupted });
    postMessage({ type: "warm", ms, interrupted: newest !== 0 });
  });
  return k;
}

async function simulate({ id, bytes, vectorize = true, cache = true, stress = 0, timeline = false, points = 0 }) {
  const k = await opened;
  if (newest !== id) return;
  k.timeline = timeline ? [] : undefined;
  const prepared = () => {
    if (stress) k.stress(stress);
    postMessage({ type: "ready", id, cache: k.cache, at, origin: performance.timeOrigin });
  };
  // The page says when it has dealt with rows (taken): while it has not, the rows that come stay here and
  // go with the next message, so a page that is slow to take them gets fewer, larger messages and never a
  // queue of them. A newer model is looked for at every pause.
  for await (const rows of k.stream(bytes, { vectorize, store: cache ? await store : undefined, taking: () => sent === taken, prepared, points })) {
    if (rows) {
      const end = rows.done ? { timings: k.timings, generated: { modules: k.modules, bytes: k.moduleBytes, functions: k.tiers() }, timeline: k.timeline } : {};
      postMessage({ type: "rows", id, ...rows, ...end }, [...Object.values(rows.tables), ...Object.values(rows.exact ?? {})].map((table) => table.data.buffer));
      sent++;
    }
    // (a run that has ended keeps its copy even when the next model is here already: it is that model
    // or the one after that finds it)
    if (rows?.done) break;
    await turn();
    if (newest !== id) return;
  }
  await k.keep();
}

self.onmessage = ({ data }) => {
  const fail = (error) => postMessage({ type: "error", id: data.id, message: String(error?.message ?? error) });
  if (data.type === "open") {
    const kernel = start(data);
    kernel.catch(fail);
    arrived(kernel);
  } else if (data.type === "taken") {
    if (data.id === newest) taken++;
  } else if (data.type === "model") {
    newest = data.id;
    sent = taken = 0;
    busy = busy.then(() => simulate(data)).catch(async (error) => {
      fail(error);
      // A model that stops (its own check, an index outside a table) leaves the instance where it
      // stopped: the next model gets a fresh one, which shares the compiled code.
      const k = await opened.catch(() => undefined);
      if (k) opened = open(k.module);
    });
  }
};
