// The kernel from the host's side. Uses only WebAssembly and performance, so it runs unchanged in Node
// and in a browser page or worker.

const now = () => performance.now();
const hex = (buffer) => [...new Uint8Array(buffer)].map((b) => b.toString(16).padStart(2, "0")).join("");

/**
 * Where prepared models stay between visits, in a browser: an IndexedDB database. A store is any
 * object with get(key) -> bytes or undefined, put(key, bytes) and sweep(keep), which removes every
 * entry whose key `keep` rejects. Undefined where there is no IndexedDB.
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
 * One kernel instance. `kernel` is the URL of pesk.wasm (or a Response, or a promise of one), a compiled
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
    // generating, compiling and putting in place took, over all models so far (but see warm()).
    this.interpreted = { instructions: 0, ms: 0 };
    this.made = { instructions: 0, ms: 0 };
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
   * Load a model and make it ready to run: optimized and, with `vectorize`, paired into vector
   * instructions. With a `store`, the prepared model is kept there under the SHA-256 of the model's
   * bytes, this kernel's build mark and `vectorize`, and loading the same bytes again takes it from
   * there instead of preparing it. The kernel checks whatever it loads, so an entry that is damaged
   * or from another build is only ever a miss. `this.cache` tells which: "hit" or "none"; after a
   * miss, keep() writes the entry, which is work for after the first run.
   */
  async prepare(model, { vectorize = true, store } = {}) {
    const t0 = now();
    this.cache = "none";
    const subtle = globalThis.crypto?.subtle; // absent on a page that is not served securely
    let key, build, hash, lookup;
    // What generating costs in this browser, as an earlier visit left it (keep): asked for now,
    // and taken if by the time it is there this kernel has not found out for itself. A model's
    // functions are then decided on with the price known from the first, as after a warm-up.
    this.store = store;
    if (store && !this.made.instructions) {
      (async () => store.get("price-" + this.build))().then((kept) => {
        // (two numbers, as bytes: a store keeps bytes)
        if (this.made.instructions || kept?.byteLength !== 16) return;
        const [instructions, ms] = new Float64Array(new Uint8Array(kept).slice().buffer);
        if (instructions > 0 && ms > 0) this.made = { instructions, ms };
      }, () => {});
    }
    if (store && subtle && model.length <= this.e.pesk_largest_kept()) {
      build = this.build;
      key = hex(await subtle.digest("SHA-256", model)) + "-" + build + (vectorize ? "-v" : "-s");
      hash = now() - t0;
      const saved = await Promise.resolve(store.get(key)).catch(() => undefined);
      lookup = now() - t0 - hash;
      if (saved) {
        try {
          this.load(saved, t0);
          if (this.e.pesk_prepared(this.session)) this.cache = "hit";
        } catch (error) { /* not usable: prepare from the model */ }
      }
    }
    if (this.cache !== "hit") {
      this.load(model, t0);
      this.optimize();
      if (vectorize) this.vectorize();
    }
    if (key) Object.assign(this.timings, { hash_ms: hash, lookup_ms: lookup });
    if (key && this.cache !== "hit") this.unkept = { store, key, build };
  }

  /**
   * Write the prepared model that prepare() did not find; `this.cache` becomes "stored" when the
   * store took it. And what generating has cost so far, for the next visit to start with.
   */
  async keep() {
    if (this.store && this.made.instructions) {
      const price = new Uint8Array(new Float64Array([this.made.instructions, this.made.ms]).buffer);
      await (async () => this.store.put("price-" + this.build, price))().catch(() => {});
    }
    const unkept = this.unkept;
    if (!unkept) return;
    this.unkept = undefined;
    const { store, key, build } = unkept;
    try {
      await store.put(key, this.save());
      // entries of other kernel builds will never be read again
      await store.sweep((k) => k.split("-")[1] === build);
      this.cache = "stored";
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
   * What generating costs is taken from the fastest round, the nearest to a warm kernel: the price
   * the first real model starts with.
   */
  async warm(model, { interrupted = () => false } = {}) {
    const t0 = now();
    let best = Infinity, bestRound = 0, round = 0, plain, made = this.made;
    const stressed = async () => {
      this.stress(round);
      this.start();
      for (const began = now(); now() - began < plain && !(await this.advance(1)););
    };
    const steps = [() => this.load(model), () => this.optimize(), () => this.vectorize(),
                   () => { this.engine = 0; return this.run(); }, async () => { this.engine = 1; plain = await this.run(); }, stressed];
    rounds: do {
      round++;
      this.made = { instructions: 0, ms: 0 };
      const began = now();
      for (const step of steps) {
        if (await interrupted()) break rounds;
        await step();
      }
      const took = now() - began;
      if (took < best) { best = took; bestRound = round; made = this.made; }
    } while (round - bestRound < bestRound);
    this.made = made;
    this.close();
    this.timings = { ...this.opened };
    return now() - t0;
  }

  /** Load a model from its bytes: the binary format or JSON, prepared or not. `since`: when the bytes were in hand. */
  load(json, since = now()) {
    this.close();
    this.since = since;
    this.unkept = undefined;
    this.timings = { ...this.opened };
    // 1: generated code for what the kernel wants; 0: the interpreter alone. Registers share locals unless `packed` is false.
    this.engine = 1;
    this.packed = true;
    const t0 = now();
    const pointer = this.e.pesk_alloc(json.length);
    this.bytes(pointer, json.length).set(json);
    this.session = this.guard(() => this.e.pesk_load(pointer, json.length));
    this.e.pesk_free(pointer, json.length);
    if (!this.session) throw new Error("pesk_load: " + this.message());
    this.timings.load_ms = now() - t0;
    this.instructions = this.e.pesk_instruction_count(this.session);
    // the interpreter's pace is measured anew for every model, which has its own mix of instructions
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
   * first row is one), what an instruction costs to generate, compile and put in place (from every
   * module so far; nothing while there has been none), and how long the model has been worked on.
   */
  async generate() {
    const e = this.e, s = this.session, { interpreted, made } = this;
    if (!e.pesk_waiting(s)) return false;
    const t0 = now();
    const table = e.__indirect_function_table, functions = e.pesk_function_count(s);
    // one model at a time: its functions take the places of the last one's
    if (functions > this.tableCount) {
      this.tableFirst = table.grow(functions);
      this.tableCount = functions;
    }
    const ns = 1e6, pace = (interpreted.ms * ns) / interpreted.instructions, price = made.instructions ? (made.ms * ns) / made.instructions : -1;
    const pointer = this.guard(() => e.pesk_generate(s, this.tableFirst, this.packed ? 1 : 0, pace, price, (t0 - this.since) * ns));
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
    made.instructions += report.reduce((sum, f) => sum + f.instructions, 0);
    made.ms += t3 - t0;
    this.bound = true;
    this.modules++;
    this.moduleBytes += bytes.length;
    this.dumped?.push(bytes);
    this.report.push(...report);
    const t = this.timings;
    t.generate_ms = (t.generate_ms ?? 0) + t1 - t0;
    t.compile_ms = (t.compile_ms ?? 0) + t2 - t1;
    t.bind_ms = (t.bind_ms ?? 0) + t3 - t2;
    return true;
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
    const before = e.pesk_interpreted(s), t0 = now();
    const ok = this.guard(advance);
    if (plain) {
      this.interpreted.ms += now() - t0;
      this.interpreted.instructions += e.pesk_interpreted(s) - before;
    }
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
    this.made.ms += more;
    this.timings.settle_ms = (this.timings.settle_ms ?? 0) + more;
    return e.pesk_finished(s) !== 0;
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
 * Returns the timings in ms, sizes and the tables of the last run.
 */
export async function simulate(kernel, json, { generated = true, optimize = true, vectorize = true, packed = true, runs = 2, until = Infinity, store,
                                               warm, idle = 0, pieces = 0, stress = 0, fault = 0, dump } = {}) {
  const k = await open(kernel);
  const warm_ms = warm ? await k.warm(warm) : undefined;
  if (idle) await new Promise((resolve) => setTimeout(resolve, idle));
  if (optimize) await k.prepare(json, { vectorize, store }); else k.load(json);
  Object.assign(k, { engine: generated ? 1 : 0, packed, dumped: dump });
  if (stress) k.stress(stress);
  if (fault) k.e.pesk_fault(k.session, fault);
  const run_ms = [], first_row_ms = [];
  for (let i = 0; i < runs; i++) {
    if (!pieces) { run_ms.push(await k.run(until)); continue; }
    const t0 = now();
    k.start();
    while (!(await k.advance(pieces))) first_row_ms[i] ??= now() - t0; /* a page would hand the new rows on here */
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
  };
}
