//! The host's functions that a model calls (`ops::CALL`): a part of the model that is the host's own
//! code, such as a controller whose law the kernel does not have, called at the instants the
//! model's events give, with the places in memory the model hands over.
//!
//! The host gives one function for all of them (`set`), which is told which one is called (the
//! number of the model's `externals`), the time, and the places: it reads them and writes its
//! results there before it returns. One function for the process, as the kernel's math is: a host
//! that runs several models at once tells them apart by what it is given. A model without CALL
//! never comes here.

use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// What a host gives: called with what it gave with it, which external, the time, the places and
/// how many. Not 0 if it failed: the run ends at that instant (`failed`), and the host is not
/// called again on that thread until the failure is taken (`take`). A failure does not unwind through the model's
/// code, compiled or the host's, so a host in the same process (the native library) is not ended by it.
pub type Function = unsafe extern "C" fn(user: *mut c_void, index: u32, t: f64, places: *mut f64, count: u32) -> i32;

static FUNCTION: AtomicUsize = AtomicUsize::new(0);
static USER: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
thread_local! {
    /// How a call of the host on this thread failed, since it was last taken: the thread's own, as
    /// a run is (its code calls the host on the thread that runs it), so runs on other threads go on.
    static FAILURE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    static FAILED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The host's function from now on (none: a model that calls one stops there).
pub fn set(function: Option<Function>, user: *mut c_void) {
    USER.store(user, Ordering::Release);
    FUNCTION.store(function.map_or(0, |function| function as usize), Ordering::Release);
}

/// External `index` on the `count` places from `places`, at time `t`: what the executors call,
/// the compiled code directly.
///
/// # Safety
/// `places` addresses `count` places of the model's memory.
pub unsafe extern "C" fn call(index: u64, t: f64, places: *mut f64, count: u64) {
    if failed() { return; }
    let function = FUNCTION.load(Ordering::Acquire);
    let failure = if function == 0 {
        format!("the model stopped: it calls the host's function {index}, and the host gave none")
    } else {
        // (stored by `set` from a `Function`)
        let function: Function = unsafe { std::mem::transmute::<usize, Function>(function) };
        if unsafe { function(USER.load(Ordering::Acquire), index as u32, t, places, count as u32) } == 0 { return; }
        format!("the model stopped: the host's function {index} failed at t = {t}")
    };
    fail(failure);
}

/// The run on this thread ends here, saying `failure`: a call of the host failed, or the model came
/// to a stop of its own (TRAP, which every executor sends here). The call ends at once and the
/// loop at the instant (`failed`); nothing unwinds. The first failure is the one that is said.
pub fn fail(failure: String) {
    if failed() { return; }
    FAILURE.set(Some(failure));
    FAILED.set(true);
}

/// Whether a call of the host on this thread failed since the failure was last taken: the event
/// loop ends the run there.
#[inline]
pub fn failed() -> bool { FAILED.get() }

/// A model's function stopped at an index outside its table (`length` long): `index` is the
/// register, whose whole part is the index (as `as i64` takes it, NaN 0). Interpreted or compiled.
pub fn outside(function: &str, index: f64, length: i32) {
    fail(format!("{function}: the model stopped: index {} outside {length}", index as i64));
}

/// How a call of the host on this thread failed, if one did; the host is called again from now on.
pub fn take() -> Option<String> {
    FAILED.set(false);
    FAILURE.take()
}

#[cfg(test)]
mod tests {
    //! A model's call of the host: the host sees the places the code stored and the code sees what
    //! the host wrote, in the interpreter, in compiled code and after the optimizer; a call that has
    //! called the host is never cut after it; a call of a host's function the model does not name is
    //! refused, and so is one where the loop runs the function more than once at an instant; and the
    //! host is called once at each of a unit's instants however the steps between them are taken.
    use super::*;
    use crate::interp::Interp;
    use crate::model::Model;
    use crate::ops::*;
    use std::sync::Mutex;

    /// (the host is the process's: one test at a time sets it)
    static HOST: Mutex<Vec<f64>> = Mutex::new(Vec::new());

    /// The host: of places (p, q), q becomes 10 p + t and p becomes -1; the time is written down.
    unsafe extern "C" fn host(_user: *mut c_void, index: u32, t: f64, places: *mut f64, count: u32) -> i32 {
        assert_eq!((index, count), (0, 2));
        let places = unsafe { std::slice::from_raw_parts_mut(places, 2) };
        places[1] = 10.0 * places[0] + t;
        places[0] = -1.0;
        HOST.try_lock().expect("held by the test").push(t);
        0
    }

    /// A host that writes nothing and fails at its third call.
    unsafe extern "C" fn failing(_user: *mut c_void, _index: u32, t: f64, _places: *mut f64, _count: u32) -> i32 {
        let mut times = HOST.try_lock().expect("held by the test");
        times.push(t);
        (times.len() == 3) as i32
    }

    /// The host set for as long as the result lives, and the times it was called at.
    fn hosted<T>(work: impl FnOnce() -> T) -> (T, Vec<f64>) { hosted_by(host, work) }

    fn hosted_by<T>(function: Function, work: impl FnOnce() -> T) -> (T, Vec<f64>) {
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        HOST.lock().unwrap().clear();
        set(Some(function), std::ptr::null_mut());
        let result = work();
        set(None, std::ptr::null_mut());
        (result, std::mem::take(&mut *HOST.lock().unwrap()))
    }

    fn json(code: &[[i64; 6]]) -> String { code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(",") }

    /// Function 1 (an action): slot 1 = 2 slot 0, the host on slots 1 and 2, then slot 3 = slot 2 +
    /// slot 1, and if slot 0 is negative (never here) slot 3 = 7. `externals`: how many the model names.
    fn model(externals: usize, index: i64) -> Result<Model, String> {
        let code = json(&[
            [LOAD, 1, 0, 0, 0, 0], [CONST, 2, 0, 0, 0, 0], [MUL, 3, 1, 2, 0, 0], [STORE, 0, 1, 3, 0, 0],
            [CALL, index, 0, 1, 2, 0],
            [LOAD, 4, 0, 2, 0, 0], [LOAD, 5, 0, 1, 0, 0], [ADD, 6, 4, 5, 0, 0], [STORE, 0, 3, 6, 0, 0],
            [CONST, 7, 1, 0, 0, 0], [LT, 0, 1, 7, 0, 0], [IF, 0, 0, 0, 0, 0], [CONST, 8, 2, 0, 0, 0], [STORE, 0, 3, 8, 0, 0], [END, 0, 0, 0, 0, 0],
        ]);
        let names = (0..externals).map(|k| format!(r#"{{"name": "h{k}", "places": ["p", "q"]}}"#)).collect::<Vec<_>>().join(",");
        Model::parse(&format!(
            r#"{{"n_state": 1, "n_slot": 4, "pool": ["2", "0", "7"], "externals": [{names}],
                "functions": [{{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
                              {{"name": "f", "params": "f", "nf": 9, "nb": 1, "ret": ["", 0], "code": [{code}]}}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": [1]}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [0.5], "stop_on_trip": false}},
                "records": [{{"name": "r", "columns": [], "width": 0, "fid": 0}}], "slot_names": []}}"#))
    }

    #[test]
    fn the_host_sees_what_was_stored_and_the_code_what_the_host_wrote() {
        let plain = std::sync::Arc::new(model(1, 0).unwrap());
        let mut optimized = model(1, 0).unwrap();
        crate::opt::prepare(&mut optimized, true);
        let optimized = std::sync::Arc::new(optimized);
        let run = |exec: &mut dyn crate::sim::Exec, model: &Model| {
            let (mut slots, mut y) = (vec![3.0, 0.0, 0.0, 0.0], vec![0.0]);
            let (_, times) = hosted(|| exec.call(model, 1, 0.5, &mut slots, &mut y, &mut []));
            assert_eq!(times, [0.5], "one call of the host");
            slots
        };
        // q = 10 * (2 * 3) + 0.5; then slot 3 = q + p = 60.5 - 1
        let want = vec![3.0, -1.0, 60.5, 59.5];
        assert_eq!(run(&mut Interp::new(&plain), &plain), want, "interpreted");
        assert_eq!(run(&mut Interp::new(&optimized), &optimized), want, "optimized and interpreted");
        #[cfg(feature = "jit")]
        assert_eq!(run(&mut crate::jit::Jit::whole(&plain, &[1]), &plain), want, "compiled");
        // the part that never ran comes after the call: it is kept, and the call has no exit
        let mut interp = Interp::new(&plain);
        run(&mut interp, &plain);
        let short = crate::tier::cut(&plain.functions[1], interp.record(1));
        assert!(short.code.iter().all(|i| i.op as i64 != EXIT), "an exit after the host was called");
    }

    #[test]
    fn a_host_function_the_model_does_not_name_is_refused() {
        assert!(model(1, 0).is_ok());
        assert!(model(1, 1).is_err());
        assert!(model(0, 0).is_err());
    }

    /// A model of one state that falls at rate 1 from 1, sampled by one unit every eighth of a
    /// second (its sensing calls the host), up to 1 s. `steps`: how its run steps ("fixed",
    /// "adaptive", or "watched": a device changes where the state falls below 0.3, between two
    /// instants of the unit). `elsewhere`: the call is in that use of the model instead.
    fn sampled(steps: &str, elsewhere: Option<&str>) -> Result<Model, String> {
        // slots: 0 the unit's next instant, 1 and 2 the host's places, 3 the device has changed
        let (sense, call) = (vec![[CALL, 0, 0, 1, 2, 0], [BCONST, 0, 0, 0, 0, 0]], [CALL, 0, 0, 1, 2, 0]);
        let watched = steps == "watched";
        let with = |what: &str, mut code: Vec<[i64; 6]>| { if elsewhere == Some(what) { code.insert(0, call); } json(&code) };
        let functions = [
            ("init", "", "", with("init", vec![[CONST, 1, 0, 0, 0, 0], [STORE, 0, 0, 1, 0, 0], [CONST, 2, 1, 0, 0, 0], [STORE, 1, 0, 2, 0, 0]])),
            ("evaluate", "f", "", with("evaluate", vec![[CONST, 1, 2, 0, 0, 0], [STORE, 2, 0, 1, 0, 0]])),
            ("sync", "f", "", with("sync", Vec::new())),
            ("next", "", "f", with("a unit's next event time", vec![[LOAD, 1, 0, 0, 0, 0]])),
            ("protect", "f", "b", with("protect", vec![[BCONST, 0, 0, 0, 0, 0]])),
            ("sense", "f", "b", if elsewhere.is_some() { with("sense", vec![[BCONST, 0, 0, 0, 0, 0]]) } else { json(&sense) }),
            ("actuate", "f", "b", with("actuate", vec![[LOAD, 1, 0, 0, 0, 0], [CONST, 2, 0, 0, 0, 0], [ADD, 3, 1, 2, 0, 0], [STORE, 0, 0, 3, 0, 0], [BCONST, 0, 0, 0, 0, 0]])),
            ("record", "f", "", with("a record", vec![[STORE, 2, 0, 0, 0, 0], [LOAD, 1, 1, 0, 0, 0], [STORE, 2, 1, 1, 0, 0]])),
            // the device's margin: the state less 0.3 until it has changed
            ("watch", "f", "", with("the watch", if !watched { Vec::new() } else { vec![[LOAD, 1, 1, 0, 0, 0], [CONST, 2, 3, 0, 0, 0], [SUB, 3, 1, 2, 0, 0],
                [LOAD, 4, 0, 3, 0, 0], [F2B, 0, 4, 0, 0, 0], [CONST, 5, 4, 0, 0, 0], [SELECT, 6, 0, 5, 3, 0], [STORE, 2, 0, 6, 0, 0]] })),
            ("change", "f", "", with("a change of pattern", vec![[CONST, 1, 1, 0, 0, 0], [STORE, 0, 3, 1, 0, 0]])),
        ].iter().map(|(name, params, ret, code)| format!(
            r#"{{"name": "{name}", "params": "{params}", "nf": 9, "nb": 1, "ret": ["{ret}", {}], "code": [{code}]}}"#, if ret.is_empty() { 0 } else { 1 - (*ret == "b") as i32 }))
            .collect::<Vec<_>>().join(",");
        let events = if watched { r#", "events": {"watch": 8, "change": [9], "passes": 8, "resolution": 1e-15}"# } else { "" };
        let run = if steps == "adaptive" { r#""dt": 0.0, "adaptive": {"atol": 1e-6, "rtol": 1e-8, "safety": 0.9, "error": 1.0}"# } else { r#""dt": 0.03"# };
        Model::parse(&format!(
            r#"{{"n_state": 1, "n_slot": 4, "pool": ["0.125", "1", "-1", "0.3", "Infinity"], "externals": [{{"name": "h"}}], "functions": [{functions}],
                "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": -1, "actions": [],
                           "units": [{{"name": "u", "next": 3, "protect": 4, "sense": 5, "actuate": 6}}]{events}}},
                "run": {{"end": 1.0, "output_period": 0.25, "time_eps": 1e-12, "action_times": [], "stop_on_trip": false, {run}}},
                "records": [{{"name": "r", "columns": [], "width": 2, "fid": 7}}], "slot_names": []}}"#))
    }

    /// Wherever the loop may run a function more than once at an instant, a call of the host there
    /// is refused, and the refusal names that use: the host would be called at each stage, look,
    /// pass of settling or row.
    #[test]
    fn a_call_where_the_loop_runs_a_function_again_is_refused() {
        for what in ["evaluate", "sync", "a unit's next event time", "a record", "the watch", "a change of pattern"] {
            let refusal = sampled("watched", Some(what)).err().unwrap_or_else(|| panic!("a call in {what} is taken"));
            assert!(refusal.contains(&format!("a call of the host's function in {what}, which the loop runs more than once at an instant")), "{refusal}");
        }
        for what in ["init", "protect", "actuate"] { assert!(sampled("watched", Some(what)).is_ok(), "a call in {what}"); }
    }

    /// The host is called at the unit's instants and at no other, once at each: with fixed steps,
    /// with the adaptive pair's steps (seven derivatives each, and steps taken again) and with a
    /// device that changes between two instants (steps looked at, a landing found, settling).
    #[test]
    fn the_host_is_called_once_at_each_instant_of_the_unit() {
        let instants: Vec<f64> = (1..=8).map(|k| k as f64 * 0.125).collect();
        for steps in ["fixed", "adaptive", "watched"] {
            let model = std::sync::Arc::new(sampled(steps, None).unwrap());
            let ((_, state, results), times) = hosted(|| crate::sim::run(&model, &mut Interp::new(&model), None, f64::INFINITY));
            assert_eq!(times, instants, "{steps}: the host's calls");
            assert!(state.finished && state.n_rhs > 8 * 4, "{steps}: {} derivatives", state.n_rhs);
            if steps == "watched" { assert_eq!(state.slots[3], 1.0, "the device changed"); }
            #[cfg(feature = "jit")]
            {
                let all: Vec<usize> = (0..model.functions.len()).collect();
                let ((_, _, compiled), again) = hosted(|| crate::sim::run(&model, &mut crate::jit::Jit::whole(&model, &all), None, f64::INFINITY));
                assert_eq!((again, compiled.tables), (instants.clone(), results.tables), "{steps}: compiled");
            }
        }
    }

    /// A host that fails ends the run at that instant, before its row, on this thread only: it is
    /// not called again, nothing unwinds, and the failure says where; taken, the next run goes on.
    #[test]
    fn a_host_that_fails_ends_the_run_where_it_failed() {
        let model = std::sync::Arc::new(sampled("fixed", None).unwrap());
        fn ended<E: crate::sim::Exec>(model: &Model, exec: &mut E) {
            let ((_, state, results), times) = hosted_by(failing, || crate::sim::run(model, exec, None, f64::INFINITY));
            assert_eq!(times, [0.125, 0.25, 0.375], "the host's calls");
            assert!(!state.finished && state.t == 0.375, "ended at {}", state.t);
            let rows: Vec<f64> = results.tables[0].chunks(2).map(|row| row[0]).collect();
            assert_eq!(rows, [0.0, 0.25], "rows at 0 and 0.25 only");
            assert!(std::thread::spawn(|| !failed()).join().unwrap(), "another thread's runs go on");
            let failure = take().expect("the failure");
            assert!(failure.contains("the host's function 0 failed at t = 0.375"), "{failure}");
            assert!(!failed() && take().is_none(), "taken once");
        }
        ended(&model, &mut Interp::new(&model));
        #[cfg(feature = "jit")]
        ended(&model, &mut crate::jit::Jit::whole(&model, &(0..model.functions.len()).collect::<Vec<_>>()));
        let ((_, state, _), times) = hosted(|| crate::sim::run(&model, &mut Interp::new(&model), None, f64::INFINITY));
        assert!(state.finished && times.len() == 8, "the next run");
    }

    /// A stop of the model's own (TRAP) ends the run the same way, wherever it is: in `init`, in a
    /// unit's function (at the instant 0.375), in the derivative (where the state is below 0.7,
    /// inside a step): no row after it, nothing unwinds, the failure says the model's text; the
    /// interpreter and compiled code alike, and the next run goes on.
    #[test]
    fn a_stop_of_the_model_ends_the_run_where_it_is() {
        // (function, the slot or state it looks at, stop where that is at least / below this)
        for (fid, name, space, at_least, value, rows) in [(0, "init", 0, true, 0.0, &[][..]), (5, "sense", 0, true, 0.375, &[0.0, 0.25][..]),
                                                          (1, "evaluate", 1, false, 0.7, &[0.0, 0.25][..])] {
            let mut model = sampled("fixed", None).unwrap();
            model.pool.push(value);
            model.messages = vec!["it stops".to_string()];
            let (constant, function) = (model.pool.len() as i64 - 1, &mut model.functions[fid]);
            let (r, b) = (function.nf as i64, function.nb as i64);
            (function.nf, function.nb) = (function.nf + 2, function.nb + 1);
            let test = if at_least { [GE, b, r, r + 1, 0, 0] } else { [LT, b, r, r + 1, 0, 0] };
            let stop = [[LOAD, r, space, 0, 0, 0], [CONST, r + 1, constant, 0, 0, 0], test, [IF, b, 0, 0, 0, 0], [TRAP, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0]];
            function.code.splice(0..0, stop.iter().map(|i| crate::model::Ins::new(i[0], [i[1] as i32, i[2] as i32, i[3] as i32, i[4] as i32, i[5] as i32])));
            crate::model::link(name, &mut function.code).unwrap();
            let model = std::sync::Arc::new(model);
            fn ended<E: crate::sim::Exec>(model: &Model, exec: &mut E, name: &str, rows: &[f64]) {
                let ((_, state, results), _) = hosted(|| crate::sim::run(model, exec, None, f64::INFINITY));
                assert!(!state.finished && state.t < 0.5, "{name}: ended at {}", state.t);
                let recorded: Vec<f64> = results.tables[0].chunks(2).map(|row| row[0]).collect();
                assert_eq!(recorded, rows, "{name}: the rows before the stop");
                let failure = take().expect("the failure");
                assert_eq!(failure, format!("{name}: the model stopped: it stops"), "{name}");
            }
            ended(&model, &mut Interp::new(&model), name, rows);
            #[cfg(feature = "jit")]
            ended(&model, &mut crate::jit::Jit::whole(&model, &(0..model.functions.len()).collect::<Vec<_>>()), name, rows);
            assert!(!failed(), "taken");
        }
    }
}
