//! Differential test of shared code (`peslite_kernel::twin`).
//!
//! twinfuzz DIR [--seed S] [--copies K] [--faults] [--emit OUT]
//!
//! DIR holds models written by `vecfuzz --emit DIR`. Of each, every function gets a few
//! instructions in front that change memory they have read, with a constant, and then K copies on
//! other memory: every stretch of places the function names is moved somewhere else, each by
//! itself (so a copy's memory is not the original's at one distance), some stay where they are
//! (memory the copies share), registers are renamed, constants come from other places in the pool
//! with the same value, and the constant in front has another value in every copy. One more copy
//! in three is damaged a little (an instruction changed, or one place moved without the others
//! that name it), which mostly makes it something that is not a twin. The functions are taken
//! scalar, paired (`vec::pair_with`), and scalar with the passes left to the compiler
//! (`opt::prepare_late`), which then optimizes and pairs each form as one function, with the
//! bases it names as spaces. Then, bit for bit against the interpreter running every function as
//! it stands (any NaN equals any NaN):
//!   - every function compiled for itself (`Jit::whole`);
//!   - every class's form compiled once and called as each member (`Jit::share`);
//!   - the form cut down (`tier::cut`) by the record of some calls of some members, with parts
//!     forgotten at random, called as each member: where the code leaves a call, the interpreter
//!     runs it again, as in a run.
//! Every undamaged copy must be found a twin of its original. --faults puts a fault into every
//! cut-down form (`tier::damage`) and says how often each kind was noticed: exit status 1 if one
//! never was. --emit OUT writes the scalar models as OUT/twin-<name>.json for
//! `node web/fuzz.mjs --vec-models OUT`, which runs them through the WebAssembly back end.
//! Exit status 1 if anything differs or a twin is missed.
use peslite_kernel::model::{Ask, Function, Ins, Model};
use peslite_kernel::{interp::Interp, jit::Jit, ops::*, opt, tier, twin, vec};
use std::sync::Arc;

mod fuzz;
use fuzz::{call, cut_down, difference, Exits, Rng, FAULTS};

fn shuffle<T>(rng: &mut Rng, items: &mut [T]) { for k in (1..items.len()).rev() { items.swap(k, rng.pick(k + 1)); } }

/// What the original's memory is, per space, and how much room every copy gets for its own.
struct Rooms { original: [i32; 3], room: [i32; 3] }

/// `function` with instructions in front that read a place of its own, multiply by constant
/// `gain` and store it back (and the same with a vector, if it has any).
fn fronted(function: &Function, rooms: &Rooms, gain: i32) -> Function {
    let mut f = function.clone();
    let (a, c, m) = (f.nf as i32, f.nf as i32 + 1, f.nf as i32 + 2);
    f.nf += 3;
    let ins = |op: i64, a: i32, b: i32, c: i32| Ins::new(op, [a, b, c, 0, 0]);
    // (the places past the ones the generated functions use)
    let (slot, state) = (rooms.original[0] - 2, rooms.original[1] - 2);
    let mut code = vec![ins(LOAD, a, 0, slot), ins(CONST, c, gain, 0), ins(MUL, m, a, c), ins(STORE, 0, slot, m)];
    if f.nv > 0 {
        let (x, y, z) = (f.nv as i32, f.nv as i32 + 1, f.nv as i32 + 2);
        f.nv += 3;
        code.extend([ins(VLOAD, x, 1, state), ins(VCONST, y, gain, 2), ins(VMUL, z, x, y), ins(VSTORE, 1, state, z)]);
    }
    code.extend_from_slice(&f.code);
    f.code = code;
    f
}

/// A copy of `function` on other memory, with other registers and constants from other places.
/// `region`: which copy this is (its memory lies in room `region` of every space). `gain`: the
/// constant of the instructions in front. `duplicates`: how far up the pool the same values are again.
fn copy(function: &Function, rooms: &Rooms, region: i32, gain: i32, duplicates: i32, rng: &mut Rng) -> Function {
    // the stretches of places the function names, per space: overlapping places are one stretch, touching ones often
    let mut places: Vec<(i32, i32, i32)> = function.code.iter().filter_map(|i| i.site().map(|(_, space, first, count)| (space, first, first + count))).collect();
    places.sort_unstable();
    let mut stretches: Vec<(i32, i32, i32)> = Vec::new();
    for (space, first, end) in places {
        match stretches.last_mut() {
            Some(last) if last.0 == space && (first < last.2 || first == last.2 && rng.chance(0.7)) => last.2 = last.2.max(end),
            _ => stretches.push((space, first, end)),
        }
    }
    // where each goes: one in five stays (memory the copies share), the others side by side in a
    // random order in the copy's room, with gaps
    let mut order: Vec<usize> = (0..stretches.len()).collect();
    shuffle(rng, &mut order);
    let mut next = [region * rooms.room[0], region * rooms.room[1], region * rooms.room[2]];
    let mut shifts = vec![0; stretches.len()];
    for k in order {
        let (space, first, end) = stretches[k];
        if rng.chance(0.2) { continue; }
        let at = &mut next[space as usize];
        *at += rng.pick(3) as i32;
        shifts[k] = *at - first;
        *at += end - first;
    }
    let shift_of = |space: i32, first: i32| shifts[stretches.iter().position(|s| s.0 == space && s.1 <= first && first < s.2).expect("a place that is named")];
    // registers: the parameter and nothing else stays what it is
    let mut renaming: [Vec<i32>; 3] = [(0..function.nf as i32).collect(), (0..function.nb as i32).collect(), (0..function.nv as i32).collect()];
    shuffle(rng, &mut renaming[0][1..]);
    shuffle(rng, &mut renaming[1]);
    shuffle(rng, &mut renaming[2]);
    let mut f = function.clone();
    for (pc, i) in f.code.iter_mut().enumerate() {
        let mut values = i.operands();
        for &(k, kind) in i.reads().iter().chain(i.writes()) { values[k as usize] = renaming[kind as usize][values[k as usize] as usize]; }
        for (k, ask) in i.asks().iter().enumerate() {
            match ask {
                // the constant in front (the second instruction, and the vector's) is the copy's own
                Ask::Constant => if (pc == 1 || pc == 5 && i.op as i64 == VCONST) && k == 1 { values[k] = gain } else if rng.chance(0.3) { values[k] += duplicates },
                _ => {}
            }
        }
        if let Some((operand, space, first, _)) = i.site() { values[operand + 1] += shift_of(space, first); }
        *i = i.with(values);
    }
    if f.ret_kind > 0 { f.ret = renaming[f.ret_kind as usize - 1][f.ret] as usize; }
    f
}

/// Change `function` a little: another instruction in one place, or one place moved by one
/// without the others that name it. False if it has nothing to change.
fn damage(function: &mut Function, rng: &mut Rng) -> bool {
    // (not in a loop: its counter must go on counting)
    let mut open: Vec<bool> = Vec::new();
    let mut arithmetic: Vec<usize> = Vec::new();
    for (pc, i) in function.code.iter().enumerate() {
        match i.op as i64 {
            IF | BLOCK | LOOP => open.push(i.op as i64 == LOOP),
            END => { open.pop(); }
            ADD | SUB | MUL => if !open.contains(&true) { arithmetic.push(pc); }
            _ => {}
        }
    }
    let sites: Vec<usize> = (0..function.code.len()).filter(|&pc| function.code[pc].site().is_some()).collect();
    if rng.chance(0.5) && !arithmetic.is_empty() {
        let i = &mut function.code[arithmetic[rng.pick(arithmetic.len())]];
        i.op = (if i.op as i64 == ADD { SUB } else { ADD }) as u8;
        true
    } else if !sites.is_empty() {
        let i = &mut function.code[sites[rng.pick(sites.len())]];
        let mut values = i.operands();
        values[i.site().unwrap().0 + 1] += 1;
        *i = i.with(values);
        true
    } else { false }
}

fn function_json(function: &Function, name: &str) -> String {
    let code: Vec<String> = function.code.iter().flat_map(|i| [i.op as i32, i.a, i.b, i.c, i.d, i.e]).map(|v| v.to_string()).collect();
    let ret = match function.ret_kind { 1 => format!("[\"f\", {}]", function.ret), 2 => format!("[\"b\", {}]", function.ret), _ => "[\"\", 0]".to_string() };
    format!("{{\"name\": \"{name}\", \"params\": \"{}\", \"nf\": {}, \"nb\": {}, \"nv\": {}, \"ret\": {ret}, \"code\": [{}]}}",
            String::from_utf8_lossy(&function.params), function.nf, function.nb, function.nv, code.join(","))
}

/// The model of `base`'s functions (but the last, which is its entry points' empty one) with
/// copies, as JSON; which functions are an original with its undamaged copies; and how many
/// copies were damaged.
fn twin_model(base: &Model, copies: usize, rng: &mut Rng) -> (String, Vec<Vec<usize>>, usize) {
    let width = base.records[0].width as i32;
    // two more slots and states than the functions use, for the instructions in front; a copy's
    // stretches lie side by side with gaps of up to two places, and one of them may be moved by one
    let original = [base.n_slot as i32 + 2, base.n_state as i32 + 2, width];
    let rooms = Rooms { original, room: original.map(|size| 3 * size + 1) };
    // the constants twice, so that every value is in two places; the gains are tame values
    let pool: Vec<String> = base.pool.iter().chain(&base.pool).map(|v| if v.is_nan() { "NaN".to_string() } else if v.is_infinite() { if *v > 0.0 { "inf".into() } else { "-inf".into() } } else { format!("{v:e}") }).collect();
    let gains: Vec<i32> = (0..base.pool.len()).filter(|&k| base.pool[k].is_finite() && base.pool[k].abs() > 0.1 && base.pool[k].abs() < 10.0).map(|k| k as i32).collect();
    let mut functions: Vec<(String, Function)> = Vec::new();
    let mut expected: Vec<Vec<usize>> = Vec::new();
    let mut damaged = 0;
    for (k, function) in base.functions[..base.functions.len() - 1].iter().enumerate() {
        let gain = |rng: &mut Rng| gains[rng.pick(gains.len())];
        let first = fronted(function, &rooms, gain(rng));
        let mut class = vec![functions.len()];
        functions.push((format!("f{k}"), first.clone()));
        for region in 1..=copies as i32 {
            class.push(functions.len());
            functions.push((format!("f{k}c{region}"), copy(&first, &rooms, region, gain(rng), base.pool.len() as i32, rng)));
        }
        if rng.chance(0.33) {
            let mut other = copy(&first, &rooms, copies as i32 + 1, gain(rng), base.pool.len() as i32, rng);
            if damage(&mut other, rng) { damaged += 1; functions.push((format!("f{k}d"), other)); }
        }
        expected.push(class);
    }
    let count = functions.len();
    let sizes = rooms.room.map(|room| room * (copies as i32 + 2) + 4);
    let mut bodies: Vec<String> = functions.iter().map(|(name, function)| function_json(function, name)).collect();
    bodies.push("{\"name\": \"none\", \"params\": \"\", \"nf\": 1, \"nb\": 1, \"ret\": [\"\", 0], \"code\": []}".to_string());
    let records: Vec<String> = (0..count).map(|k| format!("{{\"name\": \"r{k}\", \"columns\": [], \"width\": {}, \"fid\": {k}}}", sizes[2])).collect();
    let pool: Vec<String> = pool.iter().map(|c| format!("\"{c}\"")).collect();
    let json = format!("{{\"n_state\": {}, \"n_slot\": {}, \"pool\": [{}], \"functions\": [{}], \
             \"entry\": {{\"init\": {count}, \"evaluate\": {count}, \"sync\": {count}, \"reconcile\": -1, \"units\": [], \"actions\": []}}, \
             \"run\": {{\"end\": 0, \"output_period\": 1, \"dt\": 1, \"time_eps\": 1e-10, \"action_times\": [], \"stop_on_trip\": false}}, \
             \"records\": [{}], \"slot_names\": []}}", sizes[1], sizes[0], pool.join(","), bodies.join(","), records.join(","));
    (json, expected, damaged)
}

const INPUTS: usize = 3;

#[derive(Default)]
struct Found {
    models: usize, functions: usize, classes: usize, members: usize, missed: usize, damaged: usize, damaged_in_a_class: usize,
    compared: usize, separate_different: usize, shared_different: usize, cut: Exits,
    bases: usize, cells: usize,
}

/// Everything about one model; with a `fault`, only the cut-down forms, damaged: `cut.different`
/// then counts the forms where that showed. `late`: the passes are left to the compiler.
fn test(json: &str, late: bool, expected: &[Vec<usize>], rng: &mut Rng, fault: Option<tier::Fault>, found: &mut Found) {
    let mut model = Model::parse(json).unwrap_or_else(|e| panic!("twin model: {e}"));
    if late { opt::prepare_late(&mut model, true); }
    let model = Arc::new(model);
    let functions = model.functions.len() - 1;
    let twins = twin::find(&model);
    let reference: Vec<Vec<Vec<u64>>> = (0..functions).map(|fid| (0..INPUTS).map(|input| call(&mut Interp::new(&model), &model, fid, input)).collect()).collect();
    if fault.is_none() {
        found.models += 1;
        found.functions += functions;
        found.classes += twins.classes().len();
        for class in twins.classes() {
            found.members += class.members.len();
            found.bases += class.bases.len();
            found.cells += twins.cell_values(class.members[0]).len();
        }
        for class in expected {
            let missed = class.iter().filter(|&&fid| twins.lead(fid) != twins.lead(class[0])).count();
            if missed > 0 && found.missed < 5 { eprintln!("MISSED: {} copies of {} are not its twins", missed, model.functions[class[0]].name); }
            found.missed += missed;
        }
        found.damaged_in_a_class += (0..functions).filter(|&fid| model.functions[fid].name.ends_with('d') && twins.class(fid).is_some()).count();
        let complain = |what: &str, fid: usize, input: usize, result: &[u64], count: usize| {
            if count > 5 { return; }
            eprintln!("DIFFERENT: {what}, function {}, input {input}, {}", model.functions[fid].name, difference(result, &reference[fid][input]));
        };
        // every function for itself
        let every: Vec<usize> = (0..functions).collect();
        let mut separate = Jit::whole(&model, &every);
        for fid in 0..functions {
            for input in 0..INPUTS {
                found.compared += 1;
                let result = call(&mut separate, &model, fid, input);
                if result != reference[fid][input] { found.separate_different += 1; complain("compiled for itself", fid, input, &result, found.separate_different); }
            }
        }
        // every class in its form
        let mut shared = Jit::new(&model, std::time::Instant::now());
        for class in twins.classes() { shared.share(class.members[0], &class.form); }
        for class in twins.classes() {
            for &fid in &class.members {
                for input in 0..INPUTS {
                    found.compared += 1;
                    let result = call(&mut shared, &model, fid, input);
                    if result != reference[fid][input] { found.shared_different += 1; complain("in its class's code", fid, input, &result, found.shared_different); }
                }
            }
        }
    }
    // the forms cut down
    let mut jit = Jit::new(&model, std::time::Instant::now());
    for class in twins.classes() {
        let form = &class.form;
        // (a damaged form may compute an index out of range, which stops the program, or never leave a loop)
        if fault.is_some() && form.code.iter().any(|i| matches!(i.op as i64, LOADX | STOREX | LOOP)) { continue; }
        for _ in 0..2 {
            // what some calls of some members reached
            let mut recorder = Interp::new(&model);
            let mut record = Vec::new();
            for &fid in &class.members {
                for input in 0..INPUTS {
                    if rng.chance(0.4) { call(&mut recorder, &model, fid, input); }
                }
                tier::join(&mut record, &[recorder.take(fid)]);
            }
            let Some(short) = cut_down(form, record, rng, fault) else { continue };
            jit.share(class.members[0], &short);
            found.cut.compare(&mut jit, &model, class.members.iter().flat_map(|&fid| (0..INPUTS).map(move |input| (fid, input))).map(|(fid, input)| (fid, input, &reference[fid][input])), "its class's code cut down", fault.is_some());
            // (with a fault: the forms it was put into)
            if fault.is_some() { found.classes += 1; }
        }
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let flag = |name: &str| arguments.iter().any(|a| a == name);
    let seed: u64 = option("--seed").map(|v| v.parse().unwrap()).unwrap_or(1);
    let copies: usize = option("--copies").map(|v| v.parse().unwrap()).unwrap_or(3);
    let emit = option("--emit");
    if let Some(directory) = &emit { std::fs::create_dir_all(directory).unwrap(); }
    let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x7717);
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&arguments[1]).expect("the directory of models").map(|entry| entry.unwrap().path()).filter(|path| path.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    let mut found = Found::default();
    let mut noticed = [[0usize; 2]; FAULTS.len()];
    for file in &files {
        let text = std::fs::read_to_string(file).unwrap();
        for (paired, late) in [(false, false), (true, false), (false, true)] {
            let mut base = Model::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            if paired { for function in base.functions.iter_mut() { vec::pair_with(function, &vec::Options::default()); } }
            let (json, expected, damaged) = twin_model(&base, copies, &mut rng);
            if flag("--faults") {
                for (k, &(fault, _)) in FAULTS.iter().enumerate() {
                    let mut one = Found::default();
                    test(&json, late, &expected, &mut rng, Some(fault), &mut one);
                    noticed[k] = [noticed[k][0] + one.classes, noticed[k][1] + one.cut.different];
                }
                continue;
            }
            found.damaged += damaged;
            if let (Some(directory), false, false) = (&emit, paired, late) {
                std::fs::write(format!("{directory}/twin-{}", file.file_name().unwrap().to_string_lossy()), &json).unwrap();
            }
            test(&json, late, &expected, &mut rng, None, &mut found);
        }
    }
    if flag("--faults") {
        let list: Vec<String> = FAULTS.iter().zip(&noticed).map(|((_, name), n)| format!("\"{name}\": {{\"forms\": {}, \"noticed\": {}}}", n[0], n[1])).collect();
        println!("{{\"seed\": {seed}, \"models\": {}, \"faults\": {{{}}}}}", 3 * files.len(), list.join(", "));
        std::process::exit(if noticed.iter().any(|n| n[1] == 0) { 1 } else { 0 });
    }
    let different = found.separate_different + found.shared_different + found.cut.different;
    println!("{{\"seed\": {seed}, \"models\": {}, \"functions\": {}, \"classes\": {}, \"members\": {}, \"bases\": {}, \"cells\": {}, \"copies_missed\": {}, \"damaged_copies\": {}, \"damaged_copies_still_twins\": {}, \
              \"compared\": {}, \"compiled_for_itself_different\": {}, \"shared_different\": {}, \"cut_down_compared\": {}, \"cut_down_left_their_code\": {}, \"cut_down_different\": {}, \"different\": {different}}}",
             found.models, found.functions, found.classes, found.members, found.bases, found.cells, found.missed, found.damaged, found.damaged_in_a_class,
             found.compared, found.separate_different, found.shared_different, found.cut.compared, found.cut.left, found.cut.different);
    std::process::exit(if different > 0 || found.missed > 0 { 1 } else { 0 });
}
