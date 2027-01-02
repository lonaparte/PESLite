// The kernel from the host's side. Uses only WebAssembly and performance, so it runs unchanged in Node
// and in a browser page or worker.

const now = () => performance.now();

/**
 * Where prepared models stay between visits, in a worker of a browser whose private file system
 * has files that are read in place: one file, opened once, so that a lookup asks nobody and
 * waits for nothing. (A database takes 2 ms per megabyte to hand a model over and needs the
 * thread free while it does: 17 ms for one of 8 MB, which this reads in 4, where the kernel
 * wants it.) A promise of the store, or of undefined where there is no such file system or the
 * file is in use: it serves one worker of the site at a time, and the others do with the database.
 *
 * A store is any object with get(key, into) -> bytes or undefined (or a promise of that),
 * put(key, bytes) and sweep(keep), which removes every entry whose key `keep` rejects. `into`, if
 * given and the store reads at once, is asked for the array to read into: into(length).
 *
 * The file: eight bytes that say how much of it counts, then entries one after the other: the
 * lengths of key and value (four bytes each), the key, the value. A newer entry of a key stands
 * for the older ones. An entry counts once the first eight bytes include it, which is the last
 * thing written: a page that is closed while writing leaves the file as it was.
 */
export async function fileStore(name = "pesk-kept") {
  let file;
  try {
    const root = await navigator.storage.getDirectory();
    file = await (await root.getFileHandle(name, { create: true })).createSyncAccessHandle();
  } catch (error) { return undefined; }
  const eight = new DataView(new ArrayBuffer(8)), text = new TextEncoder();
  const pair = (at) => (file.read(eight, { at }) === 8 ? [eight.getUint32(0, true), eight.getUint32(4, true)] : [0, 0]);
  const write = (at, first, second) => { eight.setUint32(0, first, true); eight.setUint32(4, second, true); file.write(eight, { at }); };
  const count = (end) => { write(0, end % 2 ** 32, Math.floor(end / 2 ** 32)); file.flush(); };
  // where every key's newest value is, and where the entries end
  const entries = new Map();
  const [low, high] = pair(0);
  // (no further than the file goes: an entry that is not all there ends the list)
  let end = Math.max(8, Math.min(low + high * 2 ** 32, file.getSize())), wasted = false;
  for (let at = 8; at + 8 <= end;) {
    const [keyLength, length] = pair(at), key = new Uint8Array(keyLength);
    if (at + 8 + keyLength + length > end) { end = at; break; }
    file.read(key, { at: at + 8 });
    const name = new TextDecoder().decode(key);
    wasted ||= entries.has(name);
    entries.set(name, { at: at + 8 + keyLength, length });
    at += 8 + keyLength + length;
  }
  const append = (key, bytes) => {
    const name = text.encode(key);
    write(end, name.length, bytes.length);
    file.write(name, { at: end + 8 });
    file.write(bytes, { at: end + 8 + name.length });
    wasted ||= entries.has(key);
    entries.set(key, { at: end + 8 + name.length, length: bytes.length });
    end += 8 + name.length + bytes.length;
  };
  return {
    get(key, into) {
      const entry = entries.get(key);
      if (!entry) return undefined;
      const bytes = into?.(entry.length) ?? new Uint8Array(entry.length);
      return file.read(bytes, { at: entry.at }) === entry.length ? bytes : undefined;
    },
    put(key, bytes) {
      append(key, bytes);
      count(end);
    },
    // The entries that stay are written again from the start, in the order they are in: each goes
    // to where it was or before, so none is written over before it has been moved. Nothing
    // counts while that goes on: a page closed in the middle of it leaves an empty store.
    sweep(keep) {
      if (!wasted && [...entries.keys()].every(keep)) return;
      const staying = [...entries].filter(([key]) => keep(key)).sort((a, b) => a[1].at - b[1].at);
      count(8);
      entries.clear();
      end = 8;
      wasted = false;
      for (const [key, { at, length }] of staying) {
        const bytes = new Uint8Array(length);
        file.read(bytes, { at });
        append(key, bytes);
      }
      file.truncate(end);
      count(end);
    },
  };
}

/**
 * Where prepared models stay between visits where fileStore() is not to be had: an IndexedDB
 * database. A store as fileStore() describes it. Undefined where there is no IndexedDB.
 */
export function browserStore(name = "pesk") {
  if (typeof indexedDB === "undefined") return undefined;
  const settled = (request) => new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  // a write has happened when its transaction completes, not when its request succeeds
  const finished = (transaction) => new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = transaction.onabort = () => reject(transaction.error);
  });
  // opened now, not at the first lookup: a model should not wait for it
  const opening = indexedDB.open(name, 1);
  opening.onupgradeneeded = () => opening.result.createObjectStore("prepared");
  const database = settled(opening);
  database.catch(() => {}); // a failure shows at the first use
  const table = async (mode) => {
    const transaction = (await database).transaction("prepared", mode);
    return [transaction.objectStore("prepared"), transaction];
  };
  return {
    async get(key) { return settled((await table("readonly"))[0].get(key)); },
    async put(key, bytes) {
      const [entries, transaction] = await table("readwrite");
      entries.put(bytes, key);
      return finished(transaction);
    },
    async sweep(keep) {
      const [entries, transaction] = await table("readwrite");
      for (const key of await settled(entries.getAllKeys())) if (!keep(key)) entries.delete(key);
      return finished(transaction);
    },
  };
}

// Compile and instantiate on this thread when the engine allows it for this size: the asynchronous
// way waits its turn behind the engine's background work, which costs more than a module this small.
async function compile(bytes) {
  try { return new WebAssembly.Module(bytes); } catch (error) {
    if (error instanceof WebAssembly.CompileError) throw error;
    return WebAssembly.compile(bytes);
  }
}
async function instantiate(module, imports) {
  try { return new WebAssembly.Instance(module, imports); } catch (error) {
    if (error instanceof WebAssembly.LinkError) throw error;
    return WebAssembly.instantiate(module, imports);
  }
}

/**
 * One kernel instance. `kernel` is the URL of peslite-kernel.wasm (or a Response, or a promise of one), a compiled
 * WebAssembly.Module, or the bytes. Give a page the URL: a kernel compiled while it streams in is one the
 * browser keeps with its optimized code (when the response may be cached), so on a later visit it is
 * fast from the first call. Bytes compiled here never get that.
 */
export async function open(kernel) {
  const t0 = now();
  let module = kernel;
  if (typeof kernel === "string" || kernel instanceof URL) kernel = fetch(kernel);
  if (!(kernel instanceof WebAssembly.Module)) {
    if (kernel instanceof Uint8Array || kernel instanceof ArrayBuffer) module = await compile(kernel);
    else {
      const response = await kernel;
      // streaming needs the wasm content type; without it, the bytes still work
      module = await WebAssembly.compileStreaming(response.clone()).catch(async () => compile(await response.arrayBuffer()));
    }
  }
  const t1 = now();
  const instance = await instantiate(module, {});
  const t2 = now();
  return new Kernel(module, instance, { kernel_compile_ms: t1 - t0, kernel_instantiate_ms: t2 - t1 });
}

export class Kernel {
  constructor(module, instance, timings) {
    // open(kernel.module) gives a fresh instance that shares the compiled (and by then optimized) code
    this.module = module;
    this.e = instance.exports;
    this.opened = timings;
    this.timings = { ...timings };
    this.session = 0;
    // the entries of the function table set aside for the functions of the current model
    this.tableFirst = 0;
    this.tableCount = 0;
    // What has been measured, for the kernel's decisions (see generate). Of the interpreter: the
    // instructions it ran and the time that took, over the pieces of the current model's run that
    // had no generated code. Of generating: the instructions given to the generator and the time
    // generating, compiling and putting in place took, over all models so far (but see warm()),
    // and the most instructions one function had among them: as far as that time says anything.
    this.interpreted = { instructions: 0, ms: 0 };
    this.made = { instructions: 0, ms: 0, longest: 0 };
    this.forget();
  }

  // nothing is generated for the current model (any more)
  forget() {
    this.bound = false;
    this.moduleBytes = 0;
    this.modules = 0;
    this.report = [];
  }

  // a view is only good until the next call into the kernel (its memory may grow)
  bytes(pointer, length) { return new Uint8Array(this.e.memory.buffer, pointer, length); }
  text(pointer, length) { return new TextDecoder().decode(this.bytes(pointer, length)); }
  message() { return this.text(this.e.pesk_message_ptr(), this.e.pesk_message_len()); }

  // a trap inside the kernel or the model's code: add the kernel's own message
  guard(call) {
    try { return call(); } catch (error) {
      if (error instanceof WebAssembly.RuntimeError) {
        const message = this.message();
        if (message) error.message += ": " + message;
      }
      throw error;
    }
  }

  /** The mark of this kernel build: a prepared model is only good for the build that made it. */
  get build() {
    this.e.pesk_build();
    return this.message();
  }

  close() {
    if (this.session) this.e.pesk_close(this.session);
    this.session = 0;
    // the model's generated functions are held by the function table only: let them go
    if (this.bound) for (let i = 0; i < this.tableCount; i++) this.e.__indirect_function_table.set(this.tableFirst + i, null);
    this.forget();
  }

  /** The model as it is now, in the binary format; after optimize() that is the prepared model. */
  save() {
    const length = this.guard(() => this.e.pesk_save(this.session));
    return this.bytes(this.e.pesk_saved_ptr(this.session), length).slice();
  }

  /**
   * Load a model and make it ready to run, with the optimizer's passes left to generate() (ready()).
   * With a `store`, a prepared copy of the model is kept there under the kernel's name for the
   * model (a sum over its header; the native kernel names its copies the same way), this kernel's
   * build mark and `vectorize`: what a run made of the model's functions, not the
   * model again. Loading the same bytes later takes the copy and the bytes
   * together: the functions that were worth it are there with the passes run, the stiffness
   * engine's derivation is there, and nothing is left to prepare. The kernel checks
   * whatever it loads, and a copy against the bytes it is loaded beside, so an entry that is
   * damaged, from another build or of another model is only ever a miss. `this.cache` tells which:
   * "hit" or "none"; keep() writes the copy when a run has something to add to it, which is work
   * for after the run. With `values` ({ name: number }), the model with those values of its open
   * parameters (with()): a copy kept of it is of it with them.
   */
  async prepare(model, options) {
    await this.find(model, options);
    this.finish();
  }

  /**
   * The bytes of `model` with `values` ({ name: number }) for its open parameters: the model as made
   * with them, which is what is loaded to run with them. A parameter the model has as a number, or
   * a value the parameter does not take, is refused with why.
   */
  with(model, values) {
    // (what `Model::with_values` does natively; the kernel holds every value against its parameter as it loads)
    const binary = model.length >= 16 && new TextDecoder().decode(model.subarray(0, 8)) === "PESKMDL1";
    const length = binary ? Number(new DataView(model.buffer, model.byteOffset + 8, 8).getBigUint64(0, true)) : model.length;
    const start = binary ? 16 : 0;
    const header = JSON.parse(new TextDecoder().decode(model.subarray(start, start + length)));
    if (header.prepared || header.of) throw new Error("a prepared model has the values it was prepared with in its code: set them on the model it was prepared from");
    for (const [name, value] of Object.entries(values)) {
      const parameter = (header.parameters ?? []).find((p) => p.name === name);
      if (!parameter) {
        const closed = (header.closed ?? []).find((p) => p.name === name);
        throw new Error(closed ? `${closed.message}; changing it needs a new model` : `the model has no parameter ${name}`);
      }
      parameter.value = String(value);
      if (parameter.given !== undefined) parameter.set = true;
      const key = parameter.setting;
      if (["atol", "rtol", "max_step"].includes(key)) {
        if (key === "max_step" && !Number.isFinite(value)) delete header.run.adaptive.max_step; else header.run.adaptive[key] = value;
      } else if (key) header.run[key] = value;
    }
    const text = new TextEncoder().encode(JSON.stringify(header));
    if (!binary) return text;
    const rest = model.subarray(start + length + (-(start + length) & 7));
    const out = new Uint8Array(16 + text.length + (-(16 + text.length) & 7) + rest.length);
    out.set(model.subarray(0, 8));
    new DataView(out.buffer).setBigUint64(8, BigInt(text.length), true);
    out.set(text, 16);
    out.set(rest, out.length - rest.length);
    return out;
  }

  /** The first step of prepare(): the model loaded, from its copy in the store if that is there. */
  async find(model, { vectorize = true, store, values } = {}) {
    const t0 = now(), e = this.e;
    if (values && Object.keys(values).length) model = this.with(model, values);
    // What generating costs in this browser, as an earlier visit left it (keep): asked for now,
    // and taken if by the time it is there this kernel has not found out for itself. A model's
    // functions are then decided on with the price known from the first, as after a warm-up.
    this.store = store;
    if (store && !this.made.instructions) {
      (async () => store.get("price-" + this.build))().then((kept) => {
        // (two numbers, as bytes: a store keeps bytes)
        if (this.made.instructions || kept?.byteLength !== 24) return;
        const [instructions, ms, longest] = new Float64Array(new Uint8Array(kept).slice().buffer);
        if (instructions > 0 && ms > 0) this.made = { instructions, ms, longest };
      }, () => {});
    }
    // the bytes go into the kernel's memory once: to be named, and to be loaded from
    const placed = this.place(model);
    let kept;
    if (store) {
      e.pesk_key(placed, model.length);
      const name = this.message(), build = this.build;
      kept = { store, build, key: name + "-" + build + (vectorize ? "-v" : "-s"), key_ms: now() - t0, size: 0 };
      // a store that reads at once reads into the kernel's memory
      const into = (length) => { kept.size = length; kept.copy = e.pesk_alloc(length); return this.bytes(kept.copy, length); };
      const saved = await (async () => store.get(kept.key, into))().catch(() => undefined);
      kept.lookup_ms = now() - t0 - kept.key_ms;
      const inPlace = saved && kept.copy !== undefined && saved.buffer === e.memory.buffer && saved.byteOffset === kept.copy;
      if (kept.copy !== undefined && !inPlace) { e.pesk_free(kept.copy, kept.size); kept.copy = undefined; kept.size = 0; }
      if (saved && !inPlace) { kept.size = saved.length; kept.copy = this.place(saved); }
    }
    this.load(model, t0, placed, kept);
    this.cache = kept && e.pesk_prepared(this.session) ? "hit" : "none";
    if (kept) Object.assign(this.timings, { key_ms: kept.key_ms, lookup_ms: kept.lookup_ms });
    this.kept = kept;
    this.finding = { vectorize };
  }

  /**
   * The second step of prepare(): a model that came without a copy is made ready (ready()), and
   * the stiffness engine attached (stiff()) unless `later` leaves that to the caller, who can run
   * the first row before it.
   */
  finish({ later = false } = {}) {
    const { vectorize } = this.finding;
    this.finding = undefined;
    if (this.cache !== "hit") this.ready(vectorize);
    if (!later) this.stiff();
  }

  /**
   * Attach stiffness detection and the exponential stepper, as the native kernel has them: a
   * model that needs them runs differently without. Once per loaded model, after it is ready and
   * before anything is generated; a run that has recorded its first row and no more goes on from
   * there. With a prepared copy this takes what the copy kept; without, the derivation is the
   * one thing done to a model before its second row that takes time.
   */
  stiff() {
    if (this.stiffened) return;
    this.stiffened = true;
    const t0 = now();
    this.guard(() => this.e.pesk_stiff(this.session));
    this.forget();
    this.instructions = this.e.pesk_instruction_count(this.session);
    this.timings.stiff_ms = now() - t0;
  }

  /**
   * Write the prepared copy of the model when the run has something to add to what find() found:
   * `this.cache` becomes "stored" when the store took the first copy of a model. And what
   * generating has cost so far, for the next visit to start with.
   */
  async keep() {
    if (this.store && this.measured().instructions) {
      const price = new Uint8Array(new Float64Array([this.made.instructions, this.made.ms, this.made.longest]).buffer);
      await (async () => this.store.put("price-" + this.build, price))().catch(() => {});
    }
    if (!this.kept || !this.session) return;
    const { store, key, build } = this.kept;
    const length = this.guard(() => this.e.pesk_save_kept(this.session));
    if (!length) return;
    try {
      await store.put(key, this.bytes(this.e.pesk_saved_ptr(this.session), length).slice());
      // entries of other kernel builds will never be read again
      await store.sweep((k) => k.split("-")[1] === build);
      if (this.cache !== "hit") this.cache = "stored";
    } catch (error) { /* the store is full or gone: nothing is kept */ }
  }

  /**
   * Run a small model through everything a few times, so that the engine has optimized the kernel's
   * own code before the first real model arrives: a browser starts every function in a quick,
   * slow-running form and optimizes the ones in use in the background, and the functions that
   * prepare a model would otherwise still hold the background compilers when the first run needs
   * them. Call it when there is nothing else to do; `interrupted` is asked before every step.
   * The engine replaces code some time after it has run enough, so a round that is no faster than
   * the best so far does not mean it has finished: the rounds go on until as many have passed
   * without a new best as it took to reach the last one.
   * A round runs the model three times. In the interpreter alone: a real model starts there, with
   * functions far larger than any here, and nothing else would make the engine optimize it. As a
   * real model runs. And, for as long as that took, with the exits of the generated code under test
   * (stress), which makes a small model use all of that: functions generated again and again, calls
   * that leave their code.
   * What generating costs is known from its modules (measured()): the price the first real model
   * starts with.
   */
  async warm(model, { interrupted = () => false } = {}) {
    const t0 = now();
    let best = Infinity, bestRound = 0, round = 0, plain;
    const stressed = async () => {
      this.stress(round);
      this.start();
      for (const began = now(); now() - began < plain && !(await this.advance(1)););
    };
    const steps = [() => this.load(model), () => this.ready(true), () => this.stiff(),
                   () => { this.engine = 0; return this.run(); }, async () => { this.engine = 1; plain = await this.run(); }, stressed];
    rounds: do {
      round++;
      const began = now();
      for (const step of steps) {
        if (await interrupted()) break rounds;
        await step();
      }
      const took = now() - began;
      if (took < best) { best = took; bestRound = round; }
    } while (round - bestRound < bestRound);
    this.measured();
    this.close();
    this.timings = { ...this.opened };
    return now() - t0;
  }

  // bytes copied into the kernel's memory: where they are (to be given back with pesk_free)
  place(bytes) {
    const pointer = this.e.pesk_alloc(bytes.length);
    this.bytes(pointer, bytes.length).set(bytes);
    return pointer;
  }

  /**
   * Load a model from its bytes: the binary format or JSON, prepared or not. `since`: when the bytes
   * were in hand. `placed`: where they are in the kernel's memory, if they are there already.
   * `kept`: the model is one of which a prepared copy is kept (find()), and `kept.copy` is where
   * `kept.size` bytes found under its name are, if any were.
   */
  load(json, since = now(), placed, kept) {
    this.close();
    this.since = since;
    this.kept = undefined;
    this.cache = "none";
    this.stiffened = false;
    this.timings = { ...this.opened };
    // 1: generated code for what the kernel wants; 0: the interpreter alone. Registers share locals unless `packed` is false.
    this.engine = 1;
    this.packed = true;
    // (bytes that are in the kernel's memory are gone from `json` as soon as that grows)
    const t0 = now(), length = json.length;
    const pointer = placed ?? this.place(json);
    this.session = this.guard(() => (kept ? this.e.pesk_load_kept(pointer, length, kept.copy ?? 0, kept.size) : this.e.pesk_load(pointer, length)));
    this.e.pesk_free(pointer, length);
    if (kept?.copy !== undefined) this.e.pesk_free(kept.copy, kept.size);
    if (!this.session) throw new Error("pesk_load: " + this.message());
    this.timings.load_ms = now() - t0;
    this.instructions = this.e.pesk_instruction_count(this.session);
    // the interpreter's pace is measured anew for every model, which has its own mix of instructions
    this.interpreted = { instructions: 0, ms: 0 };
  }

  /**
   * Make the model ready to run, with the optimizer and, with `vectorize`, the pairing into vector
   * instructions left to generate(), where the kernel runs them on the functions it generates when it
   * generates them: what never runs, or stays interpreted, costs nothing. (optimize() and vectorize()
   * do all of it at once, for every function, and change what the interpreter runs.)
   */
  ready(vectorize = true) {
    const t0 = now();
    this.instructions = this.guard(() => this.e.pesk_prepare(this.session, vectorize ? 1 : 0));
    this.forget();
    this.timings.optimize_ms = now() - t0;
    // the interpreter's pace is that of the model that runs from here on
    this.interpreted = { instructions: 0, ms: 0 };
  }

  /** Run the kernel's optimizer over the model (optional). */
  optimize() {
    const t0 = now();
    this.instructions = this.guard(() => this.e.pesk_optimize(this.session));
    this.forget();
    this.timings.optimize_ms = now() - t0;
  }

  /** Pair scalar instructions into two-lane vector instructions (optional; after optimize, before generate). */
  vectorize() {
    const t0 = now();
    this.paired = this.guard(() => this.e.pesk_vectorize(this.session));
    this.forget();
    this.instructions = this.e.pesk_instruction_count(this.session);
    this.timings.vectorize_ms = now() - t0;
  }

  /**
   * Have the kernel decide on the functions that wait, and if it finds any worth generating,
   * compile the WebAssembly module it makes of them and install it in the kernel's function table;
   * true if there was one. The kernel decides by what the interpreter has done for a function and
   * by three times that only this side can know, all of which it has anyway: what the interpreter
   * takes for an instruction (from the pieces of this model's run without generated code: the
   * first row is one), what an instruction costs to generate, compile and put in place (measured():
   * nothing while there has been no module), and how long the model has been worked on.
   */
  async generate() {
    const e = this.e, s = this.session, { interpreted } = this;
    if (!e.pesk_waiting(s)) return false;
    const made = this.measured();
    const t0 = now();
    const table = e.__indirect_function_table, functions = e.pesk_function_count(s);
    // one model at a time: its functions take the places of the last one's
    if (functions > this.tableCount) {
      this.tableFirst = table.grow(functions);
      this.tableCount = functions;
    }
    const ns = 1e6, pace = (interpreted.ms * ns) / interpreted.instructions, price = made.instructions ? (made.ms * ns) / made.instructions : -1;
    const pointer = this.guard(() => e.pesk_generate(s, this.tableFirst, this.packed ? 1 : 0, pace, price, (t0 - this.since) * ns, made.longest ?? 0));
    if (!pointer) return false;
    const bytes = this.bytes(pointer, e.pesk_module_len(s)).slice();
    const t1 = now();
    const module = await compile(bytes);
    const t2 = now();
    // (a module imports the math it uses; what else there is here does no harm)
    this.imports ??= { k: { memory: e.memory, ...Object.fromEntries(Object.entries(e).filter(([name]) => name.startsWith("pesk_")).map(([name, f]) => [name.slice(5), f])) } };
    const instance = await instantiate(module, this.imports);
    // every function is exported under the number of its place in the table
    for (const [place, f] of Object.entries(instance.exports)) table.set(Number(place), f);
    e.pesk_bind(s);
    const t3 = now();
    const report = JSON.parse(this.text(e.pesk_module_report_ptr(s), e.pesk_module_report_len(s)));
    const instructions = report.reduce((sum, f) => sum + f.instructions, 0);
    this.latest = { instructions, ms: t3 - t0, longest: Math.max(...report.map((f) => f.instructions)) };
    this.bound = true;
    this.modules++;
    this.moduleBytes += bytes.length;
    this.dumped?.push(bytes);
    this.report.push(...report);
    const t = this.timings;
    t.generate_ms = (t.generate_ms ?? 0) + t1 - t0;
    t.compile_ms = (t.compile_ms ?? 0) + t2 - t1;
    t.bind_ms = (t.bind_ms ?? 0) + t3 - t2;
    // (for a timeline: with the price the module was decided on, per instruction)
    this.timeline?.push({ at: t0 - this.since, module: report.length, instructions, exits: report.reduce((sum, f) => sum + f.exits, 0), bytes: bytes.length,
                          generate_ms: t1 - t0, compile_ms: t2 - t1, bind_ms: t3 - t2, pace_ns: pace, price_ns: price,
                          largest: report.reduce((a, f) => (f.instructions > a.instructions ? f : a)).name });
    return true;
  }

  /**
   * What generating costs: the module that cost least per instruction so far (`made`), the latest
   * one counted once everything it took is known (settle()). A module made while the engine met
   * the generator for the first time, or a small one, of which most is what any module takes,
   * cost more than the next one will.
   */
  measured() {
    const last = this.latest, made = this.made;
    this.latest = undefined;
    if (last && last.ms > 0 && !(made.instructions && made.ms * last.instructions <= last.ms * made.instructions)) this.made = last;
    return this.made;
  }

  /** Ask for all of every function now, run or not: for tools that look at generated code, and tests. */
  wantAll() {
    for (let f = 0; f < this.e.pesk_function_count(this.session); f++) this.e.pesk_want(this.session, f, 0);
  }

  /** Test the exits of generated code for the rest of this model's runs (see `Tiered::stress` in the kernel). */
  stress(seed) { this.e.pesk_stress(this.session, seed); }

  /** What became of the generated functions: [{ name, generated (times), exits (calls that left their code), again (instructions the interpreter ran for those) }]. */
  tiers() {
    const length = this.e.pesk_tiers(this.session);
    return JSON.parse(this.text(this.e.pesk_module_report_ptr(this.session), length));
  }

  // One piece of a run: a call into the kernel that advances it. A piece without generated code
  // shows what the interpreter takes for an instruction.
  piece(advance) {
    const e = this.e, s = this.session, plain = !this.bound || !this.engine;
    const before = e.pesk_interpreted(s), rows = this.timeline && e.pesk_rows(s), t0 = now();
    const ok = this.guard(advance);
    const ms = now() - t0;
    if (plain) {
      this.interpreted.ms += ms;
      this.interpreted.instructions += e.pesk_interpreted(s) - before;
    }
    this.timeline?.push({ at: t0 - this.since, rows: [rows, e.pesk_rows(s)], ms, interpreted: e.pesk_interpreted(s) - before });
    if (!ok) throw new Error("pesk: " + this.message());
  }

  /**
   * Run in pieces: start() once, then advance(rows) until it returns true (the run has ended). A piece
   * ends on a row the run records anyway, so the rows are those of run(), to the last bit. It ends
   * before `rows` rows when functions wait for the kernel to decide on them, which the next piece
   * begins with (generate). Between pieces the caller can hand rows on (tables()) or drop the run.
   */
  start() { this.e.pesk_reset(this.session); }
  async advance(rows) {
    // what the piece before left waiting is decided on first, not at that piece's end: its rows
    // were the caller's to hand on before any of this
    if (this.engine && await this.generate() && this.settle()) return true;
    this.piece(() => this.e.pesk_advance_rows(this.session, this.engine, rows));
    return this.e.pesk_finished(this.session) !== 0;
  }

  /**
   * After a module, in a run: an engine compiles a function when it is first called, and that
   * belongs to what generating cost, like the compiling that could be timed. The first row run
   * with the new code shows it, against the row after: both are run here, and the difference is
   * added to the time generating has taken. True if the run has ended.
   */
  settle() {
    const e = this.e, s = this.session;
    const row = () => {
      const t0 = now();
      this.piece(() => e.pesk_advance_rows(s, this.engine, 1));
      return now() - t0;
    };
    const first = row();
    if (e.pesk_finished(s)) return true;
    const more = Math.max(0, first - row());
    if (this.latest) this.latest.ms += more;
    this.timings.settle_ms = (this.timings.settle_ms ?? 0) + more;
    return e.pesk_finished(s) !== 0;
  }

  /**
   * Load a model, prepare it and run it, giving its rows as they come: { tables, done, expected }
   * with the rows recorded since the last time, about every `every` ms once the run is under way
   * (`expected`: about how many rows the run will have). The first row comes alone and at once:
   * it needs no generated code, and nothing is prepared ahead of it (the optimizer's passes run
   * when code is generated).
   * No function has code at the start; the kernel ends a piece early when it wants functions
   * generated, so the run goes over to generated code as it shows what it uses. A piece is as
   * many rows as should take what is left of `every`, at the pace of the last one; `pieces`
   * (for tests) makes every piece that many rows instead.
   *
   * What comes out is `null` where there would be rows but `taking()` says the consumer still has
   * the last ones before it: the rows stay here and go with the next. A consumer that stops
   * asking (a newer model has come) ends the run. `prepared(this)` is called once the prepared
   * model is loaded, before it runs.
   *
   * `points` is for a consumer that draws: the number of points its drawing has for the whole
   * run. Where more than one row falls into a point, the rows come reduced (envelope()): the
   * first row as it is, then two rows for every point's worth. The last batch then has the
   * recorded rows as well, all of them, as `exact`: what the run computed is not changed by
   * how it was looked at on the way.
   */
  async *stream(model, { vectorize = true, store, every = 12, pieces = 0, taking = () => true, prepared, points = 0 } = {}) {
    await this.find(model, { vectorize, store });
    const taken = {}, bin = points ? Math.ceil(this.e.pesk_rows_expected(this.session) / points) : 1;
    let began = now(), any = false;
    // (how many rows there will be, about: a consumer that keeps them can make room once)
    const expected = bin > 1 ? undefined : this.e.pesk_rows_expected(this.session);
    const batch = (done, tables = bin > 1 ? this.envelope(taken, bin, done) : this.tables(taken)) => {
      for (const [name, table] of Object.entries(tables)) taken[name] = (taken[name] ?? 0) + (table.of ?? table.rows);
      any = true;
      return { tables, done, run_ms: now() - began, expected, ...(done && bin > 1 ? { exact: this.tables() } : {}) };
    };
    this.finish({ later: true });
    prepared?.(this);
    began = now();
    this.start();
    let rows = 1, done = false, handed = now();
    while (!done) {
      const before = this.rows, t0 = now();
      // (the first row alone, whatever the pieces: it is on its way before the stiffness engine is attached)
      if (any) this.stiff();
      done = await this.advance(any ? pieces || rows : 1);
      const t1 = now(), pace = (this.rows - before) / Math.max(t1 - t0, 0.05);
      if (done || pieces || !any || t1 - handed >= every) {
        yield done || taking() ? batch(done) : null;
        handed = now();
      }
      rows = Math.max(1, Math.round(pace * (every - (now() - handed))));
    }
  }

  /** Run from the start to `until` (default: the model's end); the time it took in ms. */
  async run(until = Infinity) {
    const e = this.e, s = this.session, t0 = now();
    this.start();
    for (;;) {
      this.piece(() => e.pesk_advance(s, this.engine, until));
      if (!this.engine || e.pesk_finished(s) || e.pesk_time(s) >= until) break;
      // (a run that is to stop before the end stops where it was told: the two rows of settle() are left out)
      if (await this.generate() && until === Infinity && this.settle()) break;
    }
    return now() - t0;
  }

  /**
   * The recorded tables, copied out: { name: { columns, width, rows, data: Float64Array } }. With `from`
   * (rows already taken, per table name) only the rows after those.
   */
  tables(from = {}) {
    const e = this.e, s = this.session, tables = {};
    for (let k = 0; k < e.pesk_record_count(s); k++) {
      const name = this.text(e.pesk_record_name_ptr(s, k), e.pesk_record_name_len(s, k));
      const columns = JSON.parse(this.text(e.pesk_record_columns_ptr(s, k), e.pesk_record_columns_len(s, k)));
      const width = e.pesk_record_width(s, k), length = e.pesk_table_len(s, k), skip = (from[name] ?? 0) * width;
      const data = new Float64Array(e.memory.buffer, e.pesk_table_ptr(s, k) + 8 * skip, Math.max(0, length - skip)).slice();
      tables[name] = { columns, width, rows: width ? data.length / width : 0, data };
    }
    return tables;
  }

  /**
   * The rows after those taken (`from`, as for tables()), reduced for a drawing in which `bin`
   * rows fall into one point: the first row of the run as it is, then every `bin` rows as two,
   * with each column's lowest and highest value among them in the order they came (the kernel's
   * `pesk_envelope`). Only whole bins, unless `rest` asks for what is left as well (at the end
   * of a run). Each table says how many recorded rows it stands for (`of`). The recorded rows
   * themselves stay as they are.
   */
  envelope(from = {}, bin, rest = false) {
    const e = this.e, s = this.session, tables = {};
    for (let k = 0; k < e.pesk_record_count(s); k++) {
      const name = this.text(e.pesk_record_name_ptr(s, k), e.pesk_record_name_len(s, k));
      const columns = JSON.parse(this.text(e.pesk_record_columns_ptr(s, k), e.pesk_record_columns_len(s, k)));
      const width = e.pesk_record_width(s, k), recorded = width ? e.pesk_table_len(s, k) / width : 0, first = from[name] ?? 0;
      // the first row of a run stays as it is: the bins begin after it, wherever a caller begins to take rows
      const alone = first === 0 && recorded > 0 ? 1 : 0, left = Math.max(0, recorded - first - alone), binned = rest ? left : Math.floor(left / bin) * bin;
      const data = new Float64Array((alone + 2 * Math.ceil(binned / bin)) * width);
      if (alone) data.set(new Float64Array(e.memory.buffer, e.pesk_table_ptr(s, k), width));
      const length = e.pesk_envelope(s, k, first + alone, first + alone + binned, bin);
      data.set(new Float64Array(e.memory.buffer, e.pesk_envelope_ptr(s), length), alone * width);
      tables[name] = { columns, width, rows: alone + length / Math.max(width, 1), of: alone + binned, data: data.subarray(0, alone * width + length) };
    }
    return tables;
  }

  /**
   * Compare the kernel's own `hypot` (libm's, with f64.sqrt) with libm's on `count` pairs, bit for bit.
   * Returns how many differ (0 is the only acceptable answer).
   */
  checkHypot(count = 2000000, seed = 1) {
    const e = this.e, bits = new BigUint64Array(2), f = new Float64Array(bits.buffer), out = new Float64Array(2), view = new BigUint64Array(out.buffer);
    let state = BigInt(seed) | 1n;
    const next = () => { // xorshift64*
      state ^= state >> 12n; state ^= (state << 25n) & 0xFFFFFFFFFFFFFFFFn; state ^= state >> 27n;
      return (state * 0x2545F4914F6CDD1Dn) & 0xFFFFFFFFFFFFFFFFn;
    };
    let different = 0;
    for (let i = 0; i < count; i++) {
      bits[0] = next();
      bits[1] = next();
      const kind = i % 4;
      if (kind === 1) { // similar magnitudes: the general path
        const exponent = (bits[0] >> 52n) & 0x7FFn, shift = BigInt(i % 120) - 60n;
        let other = exponent + shift;
        if (other < 0n) other = 0n;
        if (other > 0x7FEn) other = 0x7FEn;
        bits[1] = (bits[1] & 0x800FFFFFFFFFFFFFn) | (other << 52n);
      } else if (kind === 2) { // ordinary numbers
        f[0] = (Number(bits[0] >> 11n) / 2 ** 53 - 0.5) * 2000;
        f[1] = (Number(bits[1] >> 11n) / 2 ** 53 - 0.5) * 2000 * 10 ** (i % 7 - 3);
      } else if (kind === 3) { // very large and very small: the scaled paths
        const base = i % 8 < 4 ? 0x5FEn : 0x200n;
        bits[0] = (bits[0] & 0x800FFFFFFFFFFFFFn) | ((base + BigInt(i % 500)) << 52n);
        bits[1] = (bits[1] & 0x800FFFFFFFFFFFFFn) | ((base + BigInt((i >> 3) % 500)) << 52n);
      }
      out[0] = e.pesk_hypot(f[0], f[1]);
      out[1] = e.pesk_libm_hypot(f[0], f[1]);
      if (view[0] !== view[1]) different++;
    }
    return different;
  }

  get rhsCount() { return this.e.pesk_rhs_count(this.session); }
  /** How many rows the run has recorded. */
  get rows() { return this.e.pesk_rows(this.session); }
  get memoryBytes() { return this.e.memory.buffer.byteLength; }
}

/**
 * Everything once, in a fresh kernel instance: load, (prepare), `runs` runs, each generating what the
 * kernel has come to want. `generated: false` leaves everything to the interpreter.
 * `packed: false` generates plain code: one local per register. `vectorize` pairs scalar instructions
 * into vector instructions after the optimizer (generated code then needs WebAssembly SIMD).
 * `store` keeps the prepared model between calls (see Kernel.prepare). `warm` is a model to warm the
 * kernel with first (see Kernel.warm), followed by `idle` ms of doing nothing, as a page has before its
 * first model. `pieces` runs in pieces of that many rows instead of as far as the kernel goes.
 * `stress` (a seed) tests the exits of generated code, and `fault` (1 to 3) damages the code on purpose,
 * to see that the test notices (the kernel's `pesk_fault`). `dump` is an array that gets every module.
 * `points` (with `pieces`) has the first run hand its rows on reduced for a drawing of that many points
 * (see Kernel.stream); `drawn` is then what it handed on, batch by batch.
 * Returns the timings in ms, sizes and the tables of the last run.
 */
export async function simulate(kernel, json, { generated = true, optimize = true, vectorize = true, packed = true, runs = 2, until = Infinity, store,
                                               warm, idle = 0, pieces = 0, stress = 0, fault = 0, dump, points = 0 } = {}) {
  const k = await open(kernel);
  const warm_ms = warm ? await k.warm(warm) : undefined;
  if (idle) await new Promise((resolve) => setTimeout(resolve, idle));
  const ready = () => {
    Object.assign(k, { engine: generated ? 1 : 0, packed, dumped: dump });
    if (stress) k.stress(stress);
    if (fault) k.e.pesk_fault(k.session, fault);
  };
  const run_ms = [], first_row_ms = [];
  // in pieces the first run is the one a page's worker makes: the first row ahead of preparing, the rest as they come
  const streamed = pieces && optimize && generated;
  const drawn = [];
  if (streamed) {
    const t0 = now();
    for await (const rows of k.stream(json, { vectorize, store, pieces, prepared: ready, points })) {
      first_row_ms[0] ??= now() - t0; /* a page would hand the new rows on here */
      if (points) drawn.push(rows.tables);
    }
    run_ms.push(now() - t0);
  } else {
    if (optimize) await k.prepare(json, { vectorize, store }); else k.load(json);
    ready();
  }
  for (let i = streamed ? 1 : 0; i < runs; i++) {
    if (!pieces) { run_ms.push(await k.run(until)); continue; }
    const t0 = now();
    k.start();
    while (!(await k.advance(pieces))) first_row_ms[i] ??= now() - t0;
    run_ms.push(now() - t0);
  }
  await k.keep();
  return {
    engine: generated ? "generated" : "interpreter",
    optimized: optimize,
    vectorized: optimize && vectorize,
    cache: k.cache ?? "none",
    timings: { ...k.timings, warming_ms: warm_ms, run_ms, first_row_ms },
    model_bytes: json.length,
    instructions_run: k.instructions,
    module_bytes: k.moduleBytes,
    modules: k.modules,
    tiers: k.tiers(),
    report: k.report,
    interpreted: k.interpreted,
    made: k.made,
    n_rhs: k.rhsCount,
    memory_bytes: k.memoryBytes,
    tables: k.tables(),
    drawn: points ? drawn : undefined,
  };
}
