//! pesk run MODEL [--set NAME=VALUE]... [--engine jit|interp] [--out DIR] [--repeat N] [--until T]
//!               [--cache DIR | --no-cache] [--early] [--no-opt] [--no-vec] [--no-stiff]
//! and `prepare`, `check`, `cpp`, `sweep`, `batch`: see each below.
use peslite_kernel::{interp::Interp, jit::Jit, model::{Model, Source}, sim};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

type Stiff = Option<Box<peslite_kernel::expo::Engine>>;

/// What `run` found: the time of its first run and the least of all (later runs find the code the
/// first one had compiled), and of the first, when (in milliseconds after `origin`) its first row
/// was recorded and when it ended. Of the last run, what the stiffness engine did, if there is one.
struct Outcome { first_run_ms: f64, run_ms: f64, first_row_ms: f64, end_ms: f64, n_rhs: u64, results: sim::Results, stiff: String, located: Option<[u64; 4]> }

/// A model refused, with why; the process ends.
fn refused(error: String) -> ! {
    eprintln!("{error}");
    std::process::exit(1);
}

/// The model with what its parameters come to (`fold::settle`): refused, with why, where they do not go together.
fn settled(mut model: Model) -> Model {
    peslite_kernel::fold::settle(&mut model, &mut peslite_kernel::interp::run).unwrap_or_else(|error| refused(error));
    model
}

/// A run that a call of the host's function ended (this program gives none) is stopped here, as one
/// that stops in the model is.
fn stopped() { if let Some(failure) = peslite_kernel::host::take() { panic!("{failure}"); } }

fn run<E: sim::Exec>(model: &Model, exec: &mut E, stiff: &mut Stiff, until: f64, repeat: usize, origin: Instant) -> Outcome {
    let mut outcome = Outcome { first_run_ms: 0.0, run_ms: f64::INFINITY, first_row_ms: 0.0, end_ms: 0.0, n_rhs: 0, results: sim::Results::default(), stiff: "null".to_string(), located: None };
    for round in 0..repeat {
        let mut work = sim::Work::new(model);
        if let Some(engine) = stiff.as_mut() { engine.clear(); }
        let asked = stiff.as_ref().map_or(0, |engine| engine.asked());
        work.expo = stiff.take();
        let started = Instant::now();
        let mut state = sim::initial(model, exec, &mut work);
        if round == 0 { peslite_kernel::par::mark("init call"); }
        let mut results = sim::Results::new(model);
        // the row at the start, then the rest: the same run as in one go, with a look at the clock between
        sim::advance(model, exec, &mut work, &mut state, 0.0, &mut results);
        if round == 0 { outcome.first_row_ms = origin.elapsed().as_secs_f64() * 1e3; peslite_kernel::par::mark("first row"); }
        sim::advance(model, exec, &mut work, &mut state, until, &mut results);
        stopped();
        let took = started.elapsed().as_secs_f64() * 1e3;
        outcome.run_ms = outcome.run_ms.min(took);
        if round == 0 { (outcome.first_run_ms, outcome.end_ms) = (took, origin.elapsed().as_secs_f64() * 1e3); peslite_kernel::par::mark("end of run"); }
        outcome.n_rhs = state.n_rhs;
        outcome.located = work.located();
        outcome.results = results;
        *stiff = work.expo.take();
        if let Some(engine) = stiff.as_ref() {
            // counts of work done, the same in every run of the same model on any machine
            let did = &state.expo.stats;
            outcome.stiff = format!("{{\"jacobians\": {}, \"jacobians_changed\": {}, \"anchors\": {}, \"ladders_built\": {}, \"ladders_reused\": {}, \"exponential_intervals\": {}, \"runge_kutta_intervals\": {}, \"steps\": {}, \"rejected\": {}, \"certificates\": {}}}",
                                    did.n_jac, did.n_jac_changed, did.anchors, engine.builds, engine.asked() - asked - engine.builds, did.expo_intervals, did.rk_intervals, did.steps, did.rejected, did.n_certificates);
        }
    }
    outcome
}

/// pesk sweep MODEL.json --slot NAME --values a,b,c --at T [--threads K] [--watch COLUMN]
/// Every variant sets one slot at time T and runs to the end: once from the start each, and once
/// from a snapshot taken at T, in parallel.
fn sweep(arguments: &[String]) {
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let mut model = settled(Model::open(&arguments[2]).expect("model"));
    peslite_kernel::fold::prepare(&mut model, !arguments.iter().any(|a| a == "--no-vec"), &mut peslite_kernel::interp::run);
    // stiffness detection and the exponential stepper, as in `run`; every run gets an engine of its own
    let stiff = if arguments.iter().any(|a| a == "--no-stiff") { None } else { peslite_kernel::opt::stiff(&mut model) };
    let stiff = &stiff;
    let engine = move || stiff.as_ref().and_then(|e| e.duplicate()).map(Box::new);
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
        work.expo = engine();
        let mut results = sim::Results::new(model);
        state.slots[slot] = value;
        sim::advance(model, exec, &mut work, state, f64::INFINITY, &mut results);
        stopped();
        let table = &results.tables[0];
        table[table.len() - width + column]
    };
    // each variant from the start
    let started = Instant::now();
    let mut full = Vec::new();
    let mut steps = 0;
    for &value in &values {
        let mut exec = jit.handle();
        let (_, mut state, _) = sim::run(model, &mut exec, engine(), at);
        stopped();
        full.push(finish(&mut exec, &mut state, value));
        // (a step of the fixed-step integrator evaluates the derivative four times)
        steps = state.n_rhs / 4;
    }
    let full_ms = started.elapsed().as_secs_f64() * 1e3;
    // one run to the snapshot, then every variant from a copy of it, in parallel
    let started = Instant::now();
    let (_, state, _) = sim::run(model, &mut jit.handle(), engine(), at);
    stopped();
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
    println!("{{\"variants\": {}, \"steps\": {steps}, \"threads\": {threads}, \"each_from_start_ms\": {full_ms:.2}, \"shared_start_ms\": {shared_ms:.2}, \"from_snapshot_total_ms\": {fork_ms:.2}, \"speedup\": {:.2}, \"identical_results\": {same}, \"snapshot_bytes\": {}, \"watched\": \"{}\", \"first_values\": {:?}}}",
             values.len(), full_ms / fork_ms, (state.y.len() + state.slots.len()) * 8, model.records[0].columns[column], &forked[..forked.len().min(4)]);
}

/// pesk batch MODEL.json --runs N [--threads K]: N independent full runs, on one thread and across threads.
/// Says how many steps a run takes and whether every run, on whichever thread, gave the same values.
fn batch(arguments: &[String]) {
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let mut model = settled(Model::open(&arguments[2]).expect("model"));
    peslite_kernel::fold::prepare(&mut model, !arguments.iter().any(|a| a == "--no-vec"), &mut peslite_kernel::interp::run);
    let runs: usize = option("--runs").map(|v| v.parse().unwrap()).unwrap_or(16);
    let threads: usize = option("--threads").map(|v| v.parse().unwrap()).unwrap_or(4);
    // stiffness detection and the exponential stepper, as in `run`; every run gets an engine of its own
    let stiff = if arguments.iter().any(|a| a == "--no-stiff") { None } else { peslite_kernel::opt::stiff(&mut model) };
    let stiff = &stiff;
    let model = Arc::new(model);
    let jit = Jit::new(&model, Instant::now());
    let (model, jit_ref) = (&*model, &jit);
    // per run: the derivatives it evaluated and a sum over every value it recorded
    let one = |count: usize| -> Vec<(u64, u64)> {
        let mut exec = jit_ref.handle();
        (0..count).map(|_| {
            let (_, state, results) = sim::run(model, &mut exec, stiff.as_ref().and_then(|e| e.duplicate()).map(Box::new), f64::INFINITY);
            stopped();
            (state.n_rhs, results.tables.iter().flatten().fold(0u64, |sum, value| (sum ^ value.to_bits()).wrapping_mul(0x100000001b3)))
        }).collect()
    };
    // one run first, which is not timed: it interprets and has the code compiled that the others use
    let started = Instant::now();
    one(1);
    let first_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    let mut done = one(runs);
    let serial_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    std::thread::scope(|scope| {
        let others: Vec<_> = (0..threads).map(|_| scope.spawn(|| one(runs / threads))).collect();
        for other in others { done.extend(other.join().unwrap()); }
    });
    let parallel_ms = started.elapsed().as_secs_f64() * 1e3;
    let same = done.iter().all(|run| *run == done[0]);
    // (a step of the fixed-step integrator evaluates the derivative four times)
    println!("{{\"runs\": {runs}, \"threads\": {threads}, \"steps\": {}, \"first_run_ms\": {first_ms:.1}, \"one_thread_ms\": {serial_ms:.1}, \"parallel_ms\": {parallel_ms:.1}, \"runs_per_second\": {:.0}, \"scaling\": {:.2}, \"identical_results\": {same}}}",
             done[0].0 / 4, (runs / threads * threads) as f64 / parallel_ms * 1e3, serial_ms / parallel_ms * (runs / threads * threads) as f64 / runs as f64);
}

/// pesk prepare MODEL OUT [--no-vec]: write the model prepared (optimized, merged, paired) for this kernel build.
fn prepare(arguments: &[String]) {
    let mut model = settled(Model::open(&arguments[2]).expect("model"));
    let started = Instant::now();
    peslite_kernel::fold::prepare(&mut model, !arguments.iter().any(|a| a == "--no-vec"), &mut peslite_kernel::interp::run);
    let bytes = model.save();
    std::fs::write(&arguments[3], &bytes).unwrap();
    println!("{{\"prepare_ms\": {:.2}, \"bytes\": {}, \"build\": \"{}\"}}", started.elapsed().as_secs_f64() * 1e3, bytes.len(), peslite_kernel::model::BUILD);
}

/// pesk cpp MODEL OUT.cpp: print the model as a C++ program that runs it (`peslite_kernel::cgen`). The
/// model is printed as the kernel would run it with every pass done beforehand, pairing
/// included: a program made from that form runs three quarters of the instructions of one made
/// from the model as it came (a tenth fewer than without pairing), and its compiler takes less
/// time and far less memory.
fn cpp(arguments: &[String]) {
    let mut model = settled(Model::open(&arguments[2]).expect("model"));
    peslite_kernel::fold::prepare(&mut model, true, &mut peslite_kernel::interp::run);
    let text = peslite_kernel::cgen::print(&model);
    std::fs::write(&arguments[3], &text).unwrap();
    println!("{{\"functions\": {}, \"instructions\": {}, \"bytes\": {}}}", model.functions.len(), model.functions.iter().map(|f| f.code.len()).sum::<usize>(), text.len());
}

/// pesk check MODEL [--beside SOURCE]: load the model and say whether the kernel accepts it (exit
/// status 0) or why not (1). With SOURCE, MODEL is a prepared copy kept beside that file.
fn check(arguments: &[String]) {
    let loaded = match arguments.iter().position(|a| a == "--beside") {
        None => Model::open(&arguments[2]),
        Some(at) => {
            let source = Source::open(&arguments[at + 1]).expect("the file beside");
            source.name().and_then(|name| Model::beside(&Source::open(&arguments[2]).expect("model file"), &source, &name)).map(|(model, _)| model)
        }
    };
    match loaded.and_then(|mut model| peslite_kernel::fold::settle(&mut model, &mut peslite_kernel::interp::run).map(|_| model)) {
        Ok(model) => println!("{{\"accepted\": true, \"prepared\": {}, \"functions\": {}}}", model.prepared, model.functions.len()),
        Err(error) => { println!("{{\"accepted\": false, \"reason\": {}}}", serde_json::to_string(&error).unwrap()); std::process::exit(1); }
    }
}

/// Whether a file or directory is the user's who runs this and nobody else may write to it. A file
/// of machine code is run as it is found, and nothing in it can show who wrote it (`peslite_kernel::keep`):
/// one that somebody else could have written is not run, so keeping code lets nobody do what they
/// could not do before. (Where the system does not say whose a file is, no code is kept.)
fn only_mine(file: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        unsafe extern "C" { fn geteuid() -> u32; }
        file.uid() == unsafe { geteuid() } && file.mode() & 0o022 == 0
    }
    #[cfg(not(unix))]
    { let _ = file; false }
}

/// The machine code kept in the file at `path`, if the file is the user's alone (asked of the file
/// that is read, not of its name).
fn kept_code(path: &str) -> Result<Vec<u8>, &'static str> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|_| "there is no code from an earlier run")?;
    if !file.metadata().is_ok_and(|file| only_mine(&file)) { return Err("the file could have been written by someone else"); }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|_| "the file cannot be read")?;
    Ok(bytes)
}

fn main() {
    let origin = Instant::now();
    peslite_kernel::par::mark("main");
    let arguments: Vec<String> = std::env::args().collect();
    if arguments[1] == "prepare" { return prepare(&arguments); }
    if arguments[1] == "check" { return check(&arguments); }
    if arguments[1] == "cpp" { return cpp(&arguments); }
    if arguments[1] == "sweep" { return sweep(&arguments); }
    if arguments[1] == "batch" { return batch(&arguments); }
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let has = |name: &str| arguments.iter().any(|a| a == name);
    // (opening the file and looking for a prepared copy are part of loading: they are waited for all the same)
    let loaded = Instant::now();
    // The model with the values `--set` gives its parameters is another model: its bytes, and its
    // name, have them (`Model::with_values`).
    let sets = Model::assignments(arguments.windows(2).filter(|pair| pair[0] == "--set").map(|pair| pair[1].as_str())).unwrap_or_else(|error| refused(error));
    let source = if sets.is_empty() { Source::open(&arguments[2]).expect("model file") } else {
        Source::Whole(Model::with_values(&std::fs::read(&arguments[2]).expect("model file"), &sets).unwrap_or_else(|error| refused(error)))
    };
    // The prepared copy of this model that an earlier run kept (see `keep` below), under the
    // model's name, this kernel's build and how the model is prepared: in the directory `--cache`
    // names, else the one in PESK_CACHE, else the user's own for such files; `--no-cache`, or an
    // empty name, and nothing is looked for or kept.
    let directory = option("--cache").or_else(|| std::env::var("PESK_CACHE").ok())
        .or_else(|| std::env::var("XDG_CACHE_HOME").ok().filter(|home| !home.is_empty()).map(|home| format!("{home}/pesk")))
        .or_else(|| std::env::var("HOME").ok().filter(|home| !home.is_empty()).map(|home| format!("{home}/.cache/pesk")))
        .filter(|directory| !directory.is_empty() && !has("--no-cache") && !has("--no-opt"));
    let kept = directory.map(|directory| {
        let name = source.name().expect("model");
        let flags = if has("--no-vec") { "s" } else { "v" };
        (format!("{directory}/{name}-{}-{flags}.pesk", peslite_kernel::model::BUILD), name)
    });
    peslite_kernel::par::mark("open, name");
    // a copy that fails any check, or goes with another file, is not used
    let ready = kept.as_ref().and_then(|(path, name)| Model::beside(&Source::open(path).ok()?, &source, name).ok()).filter(|(model, _)| model.prepared);
    let mut cache = if ready.is_some() { "hit" } else { "none" };
    let (model, parts) = ready.unwrap_or_else(|| Model::read(&source, kept.is_some()).expect("model"));
    let mut model = settled(model);
    peslite_kernel::par::mark("load");
    let load_ms = loaded.elapsed().as_secs_f64() * 1e3;
    let optimized = Instant::now();
    let mut stiff: Stiff = None;
    // how many functions the model has before the stiffness engine adds its own
    let mut before = model.functions.len();
    if !has("--no-opt") {
        // the passes run when code is made; all of them now if --early asks for it, or if
        // the interpreter alone runs the model and no code will be made
        let early = has("--early") || option("--engine").as_deref() == Some("interp");
        (if early { peslite_kernel::fold::prepare } else { peslite_kernel::fold::prepare_late })(&mut model, !has("--no-vec"), &mut peslite_kernel::interp::run);
        // (a copy that was kept by a run with the passes left to the compiler: those not yet run are run now)
        if early { peslite_kernel::opt::finish(&mut model); }
        before = model.functions.len();
        if !has("--no-stiff") { stiff = peslite_kernel::opt::stiff(&mut model).map(Box::new); }
        peslite_kernel::par::mark("stiff");
    }
    let optimize_ms = optimized.elapsed().as_secs_f64() * 1e3;
    let model = Arc::new(model);
    let repeat: usize = option("--repeat").map(|v| v.parse().unwrap()).unwrap_or(1);
    let until: f64 = option("--until").map(|v| v.parse().unwrap()).unwrap_or(f64::INFINITY);
    let engine = option("--engine").unwrap_or("jit".into());
    let mut made = peslite_kernel::model::Kept::default();
    // Whether code is kept is asked of the directory: it must be the user's alone (`only_mine`). One
    // that is not there is made so now, whatever the process's mask for new files is; one that is
    // there and that others may write keeps no code, and the report says why.
    let (mut code, mut to_keep) = ("none".to_string(), None);
    let code_path = kept.as_ref().filter(|_| !has("--no-opt")).and_then(|(path, _)| {
        let directory = std::path::Path::new(path).parent()?;
        if !directory.exists() {
            let mut make = std::fs::DirBuilder::new();
            make.recursive(true);
            #[cfg(unix)]
            { use std::os::unix::fs::DirBuilderExt; make.mode(0o700); }
            let _ = make.create(directory);
        }
        if !directory.metadata().is_ok_and(|directory| only_mine(&directory)) {
            code = "none: the directory is not the user's alone".to_string();
            return None;
        }
        Some(format!("{}-{}.code", path.trim_end_matches(".pesk"), peslite_kernel::jit::target()))
    });
    let (compile_ms, tier, Outcome { first_run_ms, run_ms, first_row_ms, end_ms, n_rhs, results, stiff, located }) = if engine == "interp" {
        let mut interp = Interp::new(&model);
        let outcome = run(&model, &mut interp, &mut stiff, until, repeat, origin);
        (0.0, peslite_kernel::jit::Stats { interpreted: interp.ran, ..Default::default() }, outcome)
    } else {
        // The machine code an earlier run made for this model on a machine like this one, beside
        // where the prepared copy is kept: this run begins with it, and leaves what it has at its
        // end. Only in a directory that is the user's alone, and from a file that is: `only_mine`.
        let found = code_path.as_ref().map(|path| kept_code(path));
        let mut jit = Jit::with(&model, origin, found.as_ref().map(|found| found.as_deref().unwrap_or_default()));
        if let Some(found) = found { code = match found.and(jit.began) { Ok(pieces) => format!("hit, {pieces} pieces"), Err(why) => format!("miss: {why}") }; }
        peslite_kernel::par::mark("Jit::new");
        let outcome = run(&model, &mut jit, &mut stiff, until, repeat, origin);
        made = jit.kept();
        to_keep = jit.keep();
        (jit.compile_ms, jit.stats(), outcome)
    };
    peslite_kernel::par::mark("code given back");
    if let Some(out) = option("--out") { results.write(&model, &out).expect("the tables written"); }
    let rows: Vec<usize> = model.records.iter().zip(&results.tables).map(|(r, t)| t.len() / r.width.max(1)).collect();
    // What was compiled while the model ran: functions and compilations (more where functions were compiled again),
    // the instructions given to the compiler, calls handed over to the interpreter, compiling time on all threads;
    // and the instructions the interpreter ran. With the interpreter alone that count is the same in every run.
    let tiering = format!("{{\"functions\": {}, \"compilations\": {}, \"instructions\": {}, \"exits\": {}, \"compile_ms\": {:.2}, \"interpreted\": {}}}",
                          tier.functions, tier.compilations, tier.instructions, tier.exits, tier.compile_ms, tier.interpreted);
    let size = format!("{{\"functions\": {}, \"instructions\": {}, \"constants\": {}}}", model.functions.len(), model.functions.iter().map(|f| f.code.len()).sum::<usize>(), model.pool.len());
    peslite_kernel::par::mark("output");
    eprint!("{}", peslite_kernel::par::marks());
    // when `main` began and when this is said, by the clock every process reads: for timing the process from outside
    let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64());
    let began = now() - origin.elapsed().as_secs_f64();
    // the most memory the process has held at one time, as the system counts it (0 where it does not say)
    let peak = std::fs::read_to_string("/proc/self/status").ok().and_then(|status| {
        status.lines().find_map(|line| line.strip_prefix("VmHWM:")?.trim().strip_suffix("kB")?.trim().parse::<f64>().ok())
    }).unwrap_or(0.0) / 1024.0;
    // What is kept of this run for the next of the same model (`Model::save_beside`): the functions
    // the compiler ran the optimizer's passes on, and the stiffness engine's derivation. Written when a run has something to add to what it found, after its
    // output, which nobody then waits for any longer than without.
    let keep = kept.as_ref().filter(|_| !has("--no-opt")).and_then(|(path, name)| Some((path, name, model.keeping(std::mem::take(&mut made), before, cache == "hit")?)));
    if keep.is_some() && cache != "hit" { cache = "stored"; }
    if code_path.is_some() && to_keep.is_some() { code += ", stored"; }
    println!("{{\"engine\": \"{engine}\", \"cache\": \"{cache}\", \"code\": \"{code}\", \"code_file\": \"{}\", \"threads\": {}, \"peak_mb\": {peak:.1}, \"load_ms\": {load_ms:.2}, \"optimize_ms\": {optimize_ms:.2}, \"compile_ms\": {compile_ms:.2}, \"first_row_ms\": {first_row_ms:.2}, \"end_ms\": {end_ms:.2}, \"first_run_ms\": {first_run_ms:.3}, \"run_ms\": {run_ms:.3}, \"n_rhs\": {n_rhs}, \"rows\": {rows:?}, \"model\": {size}, \"tiering\": {tiering}, \"stiff\": {stiff}, \"located\": {}, \"began\": {began:.6}, \"said\": {:.6}}}",
             code_path.as_deref().unwrap_or(""), peslite_kernel::par::threads(),
             located.map_or("null".to_string(), |[instants, rhs, looks, steps]| format!("{{\"instants\": {instants}, \"rhs\": {rhs}, \"looks\": {looks}, \"steps\": {steps}}}")), now());
    if let Some((path, name, made)) = keep {
        let _ = std::io::stdout().flush();
        let directory = std::path::Path::new(path).parent().expect("a file in a directory");
        // (whole or not at all, for whoever looks meanwhile: written beside its place, then put there)
        let beside = format!("{path}.{}", std::process::id());
        let written = std::fs::create_dir_all(directory).and_then(|_| std::fs::write(&beside, model.save_beside(name, &parts, &made))).and_then(|_| std::fs::rename(&beside, path));
        if written.is_err() { let _ = std::fs::remove_file(&beside); }
        // copies of this model that other kernel builds kept will not be read again by them or by this one
        let (own, flags) = (format!("{name}-{}-", peslite_kernel::model::BUILD), path.rsplit('-').next().unwrap_or(""));
        for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
            let file = entry.file_name().to_string_lossy().into_owned();
            if file.starts_with(&format!("{name}-")) && file.ends_with(&format!("-{flags}")) && !file.starts_with(&own) { let _ = std::fs::remove_file(entry.path()); }
        }
        peslite_kernel::par::mark("kept");
    }
    // The code, likewise now that the run is over; written beside its place and moved there, so
    // that no run ever finds half a file. Other builds' code of this model goes as their copies do.
    if let (Some(path), Some(bytes)) = (&code_path, &to_keep) {
        let _ = std::io::stdout().flush();
        let beside = format!("{path}.{}", std::process::id());
        // (the user's alone from the start, whatever the process's mask for new files is)
        let write = |bytes: &[u8]| -> std::io::Result<()> {
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            { use std::os::unix::fs::OpenOptionsExt; options.mode(0o600); }
            options.open(&beside)?.write_all(bytes)
        };
        if write(bytes).and_then(|_| std::fs::rename(&beside, path)).is_err() { let _ = std::fs::remove_file(&beside); }
        if let (Some((_, name)), Some(directory)) = (&kept, std::path::Path::new(path).parent()) {
            for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
                let file = entry.file_name().to_string_lossy().into_owned();
                if file.starts_with(&format!("{name}-")) && file.ends_with(".code") && !file.starts_with(&format!("{name}-{}-", peslite_kernel::model::BUILD)) { let _ = std::fs::remove_file(entry.path()); }
            }
        }
        peslite_kernel::par::mark("code kept");
    }
}
