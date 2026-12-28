//! pesk run MODEL.json [--engine jit|interp] [--out DIR] [--repeat N] [--until T]
use peslite_kernel::{interp::Interp, jit::Jit, model::Model, sim};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

type Stiff = Option<Box<peslite_kernel::expo::Engine>>;

/// What `run` found: the least time of its runs, and of the first of them, when (in milliseconds
/// after `origin`) its first row was recorded and when it ended.
struct Outcome { run_ms: f64, first_row_ms: f64, end_ms: f64, n_rhs: u64, results: sim::Results }

fn run<E: sim::Exec>(model: &Model, exec: &mut E, stiff: &mut Stiff, until: f64, repeat: usize, origin: Instant) -> Outcome {
    let mut outcome = Outcome { run_ms: f64::INFINITY, first_row_ms: 0.0, end_ms: 0.0, n_rhs: 0, results: sim::Results::default() };
    for round in 0..repeat {
        let mut work = sim::Work::new(model);
        if let Some(engine) = stiff.as_mut() { engine.clear(); }
        work.expo = stiff.take();
        let started = Instant::now();
        let mut state = sim::initial(model, exec, &mut work);
        let mut results = sim::Results { tables: vec![Vec::new(); model.records.len()] };
        // the row at the start, then the rest: the same run as in one go, with a look at the clock between
        sim::advance(model, exec, &mut work, &mut state, 0.0, &mut results);
        if round == 0 { outcome.first_row_ms = origin.elapsed().as_secs_f64() * 1e3; }
        sim::advance(model, exec, &mut work, &mut state, until, &mut results);
        outcome.run_ms = outcome.run_ms.min(started.elapsed().as_secs_f64() * 1e3);
        if round == 0 { outcome.end_ms = origin.elapsed().as_secs_f64() * 1e3; }
        outcome.n_rhs = state.n_rhs;
        outcome.results = results;
        *stiff = work.expo.take();
    }
    outcome
}

/// Wraps an executor to count calls and time per function.
struct Profile<E> { inner: E, calls: Vec<u64>, nanos: Vec<u64> }
impl<E: sim::Exec> sim::Exec for Profile<E> {
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        let started = Instant::now();
        let value = self.inner.call(model, fid, t, slots, y, out);
        self.nanos[fid] += started.elapsed().as_nanos() as u64;
        self.calls[fid] += 1;
        value
    }
}

/// pesk sweep MODEL.json --slot NAME --values a,b,c --at T [--threads K] [--watch COLUMN]
/// Every variant sets one slot at time T and runs to the end: once from the start each, and once
/// from a snapshot taken at T, in parallel.
fn sweep(arguments: &[String]) {
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let mut model = Model::load(&std::fs::read(&arguments[2]).expect("model file")).expect("model");
    peslite_kernel::opt::prepare(&mut model, !arguments.iter().any(|a| a == "--no-vec"));
    let slot_name = option("--slot").expect("--slot");
    let slot = model.slot_names.iter().position(|n| *n == slot_name).unwrap_or_else(|| panic!("no slot named {slot_name}"));
    let values: Vec<f64> = option("--values").expect("--values").split(',').map(|v| v.parse().unwrap()).collect();
    let at: f64 = option("--at").expect("--at").parse().unwrap();
    let threads: usize = option("--threads").map(|v| v.parse().unwrap()).unwrap_or(4);
    let watch = option("--watch");
    let column = watch.as_ref().and_then(|w| model.records[0].columns.iter().position(|c| c == w)).unwrap_or(1);
    let width = model.records[0].width;
    let model = Arc::new(model);
    let jit = Jit::new(&model, Instant::now());
    let model = &*model;
    let finish = |exec: &mut peslite_kernel::jit::Handle, state: &mut sim::State, value: f64| -> f64 {
        let mut work = sim::Work::new(model);
        let mut results = sim::Results { tables: vec![Vec::new(); model.records.len()] };
        state.slots[slot] = value;
        state.stage_valid = false;
        state.slots_valid = false;
        sim::advance(model, exec, &mut work, state, f64::INFINITY, &mut results);
        let table = &results.tables[0];
        table[table.len() - width + column]
    };
    // each variant from the start
    let started = Instant::now();
    let mut full = Vec::new();
    for &value in &values {
        let mut exec = jit.handle();
        let mut work = sim::Work::new(model);
        let mut state = sim::initial(model, &mut exec, &mut work);
        let mut results = sim::Results { tables: vec![Vec::new(); model.records.len()] };
        sim::advance(model, &mut exec, &mut work, &mut state, at, &mut results);
        full.push(finish(&mut exec, &mut state, value));
    }
    let full_ms = started.elapsed().as_secs_f64() * 1e3;
    // one run to the snapshot, then every variant from a copy of it, in parallel
    let started = Instant::now();
    let mut exec = jit.handle();
    let mut work = sim::Work::new(model);
    let mut state = sim::initial(model, &mut exec, &mut work);
    let mut results = sim::Results { tables: vec![Vec::new(); model.records.len()] };
    sim::advance(model, &mut exec, &mut work, &mut state, at, &mut results);
    let shared_ms = started.elapsed().as_secs_f64() * 1e3;
    let snapshot = &state;
    let jit_ref = &jit;
    let mut forked = vec![0.0; values.len()];
    std::thread::scope(|scope| {
        for (chunk_values, chunk_out) in values.chunks(values.len().div_ceil(threads)).zip(forked.chunks_mut(values.len().div_ceil(threads))) {
            scope.spawn(move || {
                let mut exec = jit_ref.handle();
                for (value, out) in chunk_values.iter().zip(chunk_out.iter_mut()) {
                    let mut copy = snapshot.clone();
                    *out = finish(&mut exec, &mut copy, *value);
                }
            });
        }
    });
    let fork_ms = started.elapsed().as_secs_f64() * 1e3;
    let same = full.iter().zip(&forked).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("{{\"variants\": {}, \"each_from_start_ms\": {full_ms:.2}, \"shared_start_ms\": {shared_ms:.2}, \"from_snapshot_total_ms\": {fork_ms:.2}, \"speedup\": {:.2}, \"identical_results\": {same}, \"snapshot_bytes\": {}, \"watched\": \"{}\", \"first_values\": {:?}}}",
             values.len(), full_ms / fork_ms, (state.y.len() + state.slots.len()) * 8, model.records[0].columns[column], &forked[..forked.len().min(4)]);
}

/// pesk batch MODEL.json --runs N [--threads K]: N independent full runs across threads.
fn batch(arguments: &[String]) {
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let mut model = Model::load(&std::fs::read(&arguments[2]).expect("model file")).expect("model");
    peslite_kernel::opt::prepare(&mut model, !arguments.iter().any(|a| a == "--no-vec"));
    let runs: usize = option("--runs").map(|v| v.parse().unwrap()).unwrap_or(16);
    let threads: usize = option("--threads").map(|v| v.parse().unwrap()).unwrap_or(4);
    let model = Arc::new(model);
    let jit = Jit::new(&model, Instant::now());
    let (model, jit_ref) = (&*model, &jit);
    let one = |count: usize| {
        let mut exec = jit_ref.handle();
        for _ in 0..count {
            let mut work = sim::Work::new(model);
            let mut state = sim::initial(model, &mut exec, &mut work);
            let mut results = sim::Results { tables: vec![Vec::new(); model.records.len()] };
            sim::advance(model, &mut exec, &mut work, &mut state, f64::INFINITY, &mut results);
        }
    };
    let started = Instant::now();
    one(runs);
    let serial_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    std::thread::scope(|scope| { for _ in 0..threads { scope.spawn(|| one(runs / threads)); } });
    let parallel_ms = started.elapsed().as_secs_f64() * 1e3;
    println!("{{\"runs\": {runs}, \"threads\": {threads}, \"one_thread_ms\": {serial_ms:.1}, \"parallel_ms\": {parallel_ms:.1}, \"runs_per_second\": {:.0}, \"scaling\": {:.2}}}",
             runs as f64 / parallel_ms * 1e3, serial_ms / parallel_ms);
}

/// pesk micro MODEL.json [--at T]: nanoseconds per call of the derivative function, without timer overhead:
/// compiled whole, compiled as a run to T leaves it (the parts that ran, with exits), and interpreted.
fn micro(arguments: &[String]) {
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let mut model = Model::load(&std::fs::read(&arguments[2]).expect("model file")).expect("model");
    if !arguments.iter().any(|a| a == "--no-opt") { peslite_kernel::opt::prepare(&mut model, !arguments.iter().any(|a| a == "--no-vec")); }
    let at: f64 = option("--at").map(|v| v.parse().unwrap()).unwrap_or(0.6);
    let model = Arc::new(model);
    let fid = model.entry.evaluate;
    let to_at = |exec: &mut Jit| {
        let mut work = sim::Work::new(&model);
        let mut state = sim::initial(&model, exec, &mut work);
        let mut results = sim::Results { tables: vec![Vec::new(); model.records.len()] };
        sim::advance(&model, exec, &mut work, &mut state, at, &mut results);
        state
    };
    let mut whole = Jit::whole(&model, &[fid]);
    let mut state = to_at(&mut whole);
    let mut dy = vec![0.0; model.n_state];
    let mut time = |exec: &mut dyn sim::Exec, calls: usize| {
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let started = Instant::now();
            for k in 0..calls { exec.call(&model, fid, at + 1e-9 * k as f64, &mut state.slots, &mut state.y, &mut dy); }
            best = best.min(started.elapsed().as_secs_f64() * 1e9 / calls as f64);
        }
        best
    };
    let compiled = time(&mut whole, 400_000);
    // (made only now: its compiling threads would be in the way of the timing above)
    let mut tiered = Jit::new(&model, Instant::now());
    to_at(&mut tiered);
    let as_run = time(&mut tiered, 400_000);
    let mut interp = Interp::new(&model);
    let interpreted = time(&mut interp, 40_000);
    println!("{{\"states\": {}, \"instructions\": {}, \"compiled_ns\": {compiled:.1}, \"tiered_ns\": {as_run:.1}, \"interpreted_ns\": {interpreted:.1}}}", model.n_state, model.functions[fid].code.len());
}

/// A name for a model's bytes in a cache directory: two sums over the bytes taken eight at a time
/// (a megabyte takes a fraction of a millisecond; byte by byte it took longer than preparing a
/// small model does), each folding the two halves of a 128-bit product so that every bit of a
/// word reaches every bit of the sum, and the length.
fn key(bytes: &[u8]) -> String {
    let fold = |sum: u64, word: u64, by: u64| { let product = (sum ^ word) as u128 * by as u128; product as u64 ^ (product >> 64) as u64 };
    let (mut a, mut b) = (0xcbf29ce484222325u64, 0x84222325cbf29ce4u64);
    let mut words = bytes.chunks_exact(8);
    for word in &mut words {
        let word = u64::from_le_bytes(word.try_into().unwrap());
        a = fold(a, word, 0x9e3779b97f4a7c15);
        b = fold(b, word.rotate_left(32), 0xd6e8feb86659fd93);
    }
    let mut last = [0u8; 8];
    last[..words.remainder().len()].copy_from_slice(words.remainder());
    for word in [u64::from_le_bytes(last), bytes.len() as u64] {
        a = fold(a, word, 0x9e3779b97f4a7c15);
        b = fold(b, word.rotate_left(32), 0xd6e8feb86659fd93);
    }
    format!("{a:016x}{b:016x}")
}

/// pesk prepare MODEL OUT [--no-vec]: write the model prepared (optimized, merged, paired) for this kernel build.
fn prepare(arguments: &[String]) {
    let mut model = Model::load(&std::fs::read(&arguments[2]).expect("model file")).expect("model");
    let started = Instant::now();
    peslite_kernel::opt::prepare(&mut model, !arguments.iter().any(|a| a == "--no-vec"));
    let bytes = model.save();
    std::fs::write(&arguments[3], &bytes).unwrap();
    println!("{{\"prepare_ms\": {:.2}, \"bytes\": {}, \"build\": \"{}\"}}", started.elapsed().as_secs_f64() * 1e3, bytes.len(), peslite_kernel::model::BUILD);
}

/// pesk check MODEL: load the model and say whether the kernel accepts it (exit status 0) or why not (1).
fn check(arguments: &[String]) {
    match Model::load(&std::fs::read(&arguments[2]).expect("model file")) {
        Ok(model) => println!("{{\"accepted\": true, \"prepared\": {}, \"functions\": {}}}", model.prepared, model.functions.len()),
        Err(error) => { println!("{{\"accepted\": false, \"reason\": {}}}", serde_json::to_string(&error).unwrap()); std::process::exit(1); }
    }
}

fn main() {
    let origin = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    if arguments[1] == "prepare" { return prepare(&arguments); }
    if arguments[1] == "check" { return check(&arguments); }
    if arguments[1] == "micro" { return micro(&arguments); }
    if arguments[1] == "sweep" { return sweep(&arguments); }
    if arguments[1] == "batch" { return batch(&arguments); }
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let has = |name: &str| arguments.iter().any(|a| a == name);
    // (reading the file and naming it for the cache are part of loading: they are waited for all the same)
    let loaded = Instant::now();
    let bytes = std::fs::read(&arguments[2]).expect("model file");
    // a prepared copy of this model from an earlier run, when a cache directory is given
    let cached = option("--cache").filter(|_| bytes.len() <= peslite_kernel::model::LARGEST_KEPT).map(|directory| {
        let flags = format!("{}{}", if has("--no-vec") { "s" } else { "v" }, if has("--split") { "p" } else { "" });
        format!("{directory}/{}-{}-{flags}.pesk", key(&bytes), peslite_kernel::model::BUILD)
    });
    let mut model = None;
    let mut cache = "none";
    if let (Some(path), false) = (&cached, has("--no-opt")) {
        if let Ok(saved) = std::fs::read(path) {
            // a file that fails any check is not used
            if let Ok(ready) = Model::load(&saved) { if ready.prepared { model = Some(ready); cache = "hit"; } }
        }
    }
    let mut model = model.unwrap_or_else(|| Model::load(&bytes).expect("model"));
    let load_ms = loaded.elapsed().as_secs_f64() * 1e3;
    let optimized = Instant::now();
    let mut stiff: Stiff = None;
    if !has("--no-opt") {
        let stats = peslite_kernel::opt::prepare_with(&mut model, !has("--no-vec"), has("--split"));
        if let (Some(path), true) = (&cached, cache != "hit") {
            std::fs::create_dir_all(std::path::Path::new(path).parent().unwrap()).unwrap();
            std::fs::write(path, model.save()).unwrap();
            cache = "stored";
        }
        if !has("--no-stiff") { stiff = peslite_kernel::opt::stiff(&mut model).map(Box::new); }
        if has("--stats") {
            if let Some(stage) = model.entry.stage {
                let size = |fid: Option<usize>| fid.map(|f| model.functions[f].code.len()).unwrap_or(0);
                eprintln!("derivative split: {} instructions depend on slots only, {} on time, {} on the state",
                          size(stage.slots), size(stage.time), size(Some(stage.state)));
            }
            for (function, s) in model.functions.iter().zip(&stats) {
                eprintln!("{:28} {:7} -> {:7} instructions; {} reused, {} reads forwarded, {} sine/cosine joined, {} exponentials of zero replaced", function.name, s.before, s.after, s.reused, s.loads, s.joined, s.folded);
            }
        }
    }
    if let Some(name) = option("--dump") {
        for function in model.functions.iter().filter(|f| f.name == name) {
            let mut depth = 0usize;
            for i in &function.code {
                let op = i.op as i64;
                if op == peslite_kernel::ops::END || op == peslite_kernel::ops::ELSE { depth = depth.saturating_sub(1); }
                eprintln!("{}{} {} {} {} {} {}", "  ".repeat(depth), peslite_kernel::ops::NAMES[i.op as usize], i.a, i.b, i.c, i.d, i.e);
                if matches!(op, peslite_kernel::ops::IF | peslite_kernel::ops::BLOCK | peslite_kernel::ops::LOOP | peslite_kernel::ops::ELSE) { depth += 1; }
            }
        }
    }
    let optimize_ms = optimized.elapsed().as_secs_f64() * 1e3;
    let model = Arc::new(model);
    let repeat: usize = option("--repeat").map(|v| v.parse().unwrap()).unwrap_or(1);
    let until: f64 = option("--until").map(|v| v.parse().unwrap()).unwrap_or(f64::INFINITY);
    let engine = option("--engine").unwrap_or("jit".into());
    let (compile_ms, tier, Outcome { run_ms, first_row_ms, end_ms, n_rhs, results }) = if engine == "interp" {
        (0.0, Default::default(), run(&model, &mut Interp::new(&model), &mut stiff, until, repeat, origin))
    } else if arguments.iter().any(|a| a == "--profile") {
        let jit = Jit::new(&model, origin);
        let compile = jit.compile_ms;
        let mut profile = Profile { inner: jit, calls: vec![0; model.functions.len()], nanos: vec![0; model.functions.len()] };
        let outcome = run(&model, &mut profile, &mut stiff, until, 1, origin);
        let total: u64 = profile.nanos.iter().sum();
        let mut order: Vec<usize> = (0..model.functions.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(profile.nanos[k]));
        eprintln!("in model functions: {:.2} ms of {:.2} ms", total as f64 / 1e6, outcome.run_ms);
        for k in order.into_iter().take(12) {
            if profile.calls[k] > 0 {
                eprintln!("  {:28} {:>8} calls {:>8.2} ms {:>7.0} ns/call  {} instructions", model.functions[k].name, profile.calls[k],
                          profile.nanos[k] as f64 / 1e6, profile.nanos[k] as f64 / profile.calls[k] as f64, model.functions[k].code.len());
            }
        }
        (compile, profile.inner.stats(), outcome)
    } else {
        let mut jit = Jit::new(&model, origin);
        let outcome = run(&model, &mut jit, &mut stiff, until, repeat, origin);
        (jit.compile_ms, jit.stats(), outcome)
    };
    if let Some(out) = option("--out") {
        std::fs::create_dir_all(&out).unwrap();
        for (record, table) in model.records.iter().zip(&results.tables) {
            let mut file = std::fs::File::create(format!("{out}/{}.f64", record.name)).unwrap();
            let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
            file.write_all(&bytes).unwrap();
            std::fs::write(format!("{out}/{}.columns.json", record.name), serde_json::to_string(&record.columns).unwrap()).unwrap();
        }
    }
    let rows: Vec<usize> = model.records.iter().zip(&results.tables).map(|(r, t)| t.len() / r.width.max(1)).collect();
    // what was compiled while the model ran: functions and compilations (more where functions were compiled again),
    // the instructions given to the compiler, calls handed over to the interpreter, compiling time on all threads
    let tiering = format!("{{\"functions\": {}, \"compilations\": {}, \"instructions\": {}, \"exits\": {}, \"compile_ms\": {:.2}}}",
                          tier.functions, tier.compilations, tier.instructions, tier.exits, tier.compile_ms);
    println!("{{\"engine\": \"{engine}\", \"cache\": \"{cache}\", \"load_ms\": {load_ms:.2}, \"optimize_ms\": {optimize_ms:.2}, \"compile_ms\": {compile_ms:.2}, \"first_row_ms\": {first_row_ms:.2}, \"end_ms\": {end_ms:.2}, \"run_ms\": {run_ms:.3}, \"n_rhs\": {n_rhs}, \"rows\": {rows:?}, \"tiering\": {tiering}}}");
}
