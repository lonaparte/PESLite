//! The same work on many items, on several threads.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// More threads than this are not started unless asked for: the work here is milliseconds, and
/// on a machine with very many processors starting a thread for each would cost more of them.
const MOST: usize = 8;

/// How many threads to work on: as many as the machine offers, up to `MOST`, or as PESK_THREADS
/// says. One where there are no threads to ask for, as in the WebAssembly build.
pub fn threads() -> usize {
    // (said outright there, so that nothing for starting threads is built into that kernel)
    if cfg!(target_arch = "wasm32") { return 1; }
    // asked once: the answer does not change, and the machine is slow to give it
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("PESK_THREADS").ok().and_then(|count| count.parse().ok());
        asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |count| count.get().min(MOST))).max(1)
    })
}

/// What it last took from starting a thread until the thread ran, in nanoseconds; 0 while that
/// is not known. On a machine that is busy with other work this is long, and then threads are
/// rightly started late or not at all.
static START: AtomicU64 = AtomicU64::new(0);
/// How long this process has worked in `map` so far, and how much of that has been spent on
/// starting threads (by what a start took when it was made), in nanoseconds.
static WORKED: AtomicU64 = AtomicU64::new(0);
static STARTING: AtomicU64 = AtomicU64::new(0);

/// Do `work` on every item and return the results in the order of the items. With several items
/// several threads take them from one queue, each with a `state` of its own to work in. Which
/// thread does which item is left open, so `work` must not depend on it: then neither does the result.
///
/// The calling thread starts on the items at once. Another thread is started when the work this
/// process has done here, in this call and those before it, has taken as long as starting the
/// threads so far and one more: threads never cost more than work already done, so a little
/// work is not held up by them, and a process that has much to do has them all from early on.
/// While nothing is known of what starting a thread takes, a thread that does nothing is started
/// to find out; nobody waits for it.
pub fn map<T: Send, S, R: Send>(items: impl ExactSizeIterator<Item = T> + Send, state: impl Fn() -> S + Sync,
                                work: impl Fn(&mut S, T) -> R + Sync) -> Vec<R> {
    let threads = if items.len() > 1 { threads().min(items.len()) } else { 1 };
    let queue = Mutex::new(items.enumerate());
    // (as a statement of its own, so that the queue is free again while the item is worked on)
    let next = || queue.lock().unwrap().next();
    let run = || {
        let mut state = state();
        let mut done = Vec::new();
        while let Some((index, item)) = next() { done.push((index, work(&mut state, item))); }
        done
    };
    // (one thread takes the items in their order: only several leave the results to be put in order,
    // and where there are never several, as in the WebAssembly build, nothing for that is built in)
    let done = if threads <= 1 { run() } else {
        std::thread::scope(|scope| {
            let begun = std::time::Instant::now();
            let started = move || START.store((begun.elapsed().as_nanos() as u64).max(1), Relaxed);
            static ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if START.load(Relaxed) == 0 && !ASKED.swap(true, Relaxed) { std::thread::spawn(started); }
            let (before, run) = (WORKED.load(Relaxed), &run);
            let mut others = Vec::new();
            let more = |others: &mut Vec<_>| {
                let price = START.load(Relaxed);
                while price > 0 && others.len() + 1 < threads && before + begun.elapsed().as_nanos() as u64 >= STARTING.load(Relaxed) + price {
                    STARTING.fetch_add(price, Relaxed);
                    // (the thread says how long it took to come to life, for the next time)
                    let from = std::time::Instant::now();
                    others.push(scope.spawn(move || { START.store((from.elapsed().as_nanos() as u64).max(1), Relaxed); run() }));
                }
            };
            more(&mut others);
            let mut state = state();
            let mut done = Vec::new();
            while let Some((index, item)) = next() {
                done.push((index, work(&mut state, item)));
                more(&mut others);
            }
            for other in others { done.extend(other.join().expect("a worker thread")); }
            WORKED.fetch_add(begun.elapsed().as_nanos() as u64, Relaxed);
            done.sort_unstable_by_key(|&(index, _)| index);
            done
        })
    };
    done.into_iter().map(|(_, result)| result).collect()
}

/// Marks on the way from the start of the process to the first row, kept when PESK_PHASES is set:
/// what was reached, when, and how long this thread had run by then. The running time is the
/// system's own count for the thread, so it says what a part costs even on a busy machine; with
/// one thread (PESK_THREADS=1) it is all the work there is.
static MARKS: Mutex<Vec<(&'static str, std::time::Instant, f64)>> = Mutex::new(Vec::new());

pub fn mark(name: &'static str) {
    // (said outright for the WebAssembly build, which has no clock to ask)
    if cfg!(target_arch = "wasm32") { return; }
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ASKED.get_or_init(|| std::env::var("PESK_PHASES").is_ok()) { return; }
    let ran = std::fs::read_to_string("/proc/thread-self/schedstat").ok()
        .and_then(|text| text.split(' ').next().and_then(|nanos| nanos.parse::<f64>().ok())).unwrap_or(0.0);
    MARKS.lock().unwrap().push((name, std::time::Instant::now(), ran / 1e6));
}

/// The marks as text: per part, the milliseconds that passed and those this thread ran.
pub fn marks() -> String {
    let marks = MARKS.lock().unwrap();
    marks.windows(2).map(|pair| format!("{:>24} {:9.3} ms {:9.3} ms run\n", pair[1].0, (pair[1].1 - pair[0].1).as_secs_f64() * 1e3, pair[1].2 - pair[0].2)).collect()
}
