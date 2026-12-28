//! The same work on many items, on several threads.

use std::sync::Mutex;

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

/// Do `work` on every item and return the results in the order of the items. With several items
/// several threads take them from one queue, each with a `state` of its own to work in. Which
/// thread does which item is left open, so `work` must not depend on it: then neither does the result.
pub fn map<T: Send, S, R: Send>(items: impl ExactSizeIterator<Item = T> + Send, state: impl Fn() -> S + Sync,
                                work: impl Fn(&mut S, T) -> R + Sync) -> Vec<R> {
    let threads = if items.len() > 1 { threads().min(items.len()) } else { 1 };
    let queue = Mutex::new(items.enumerate());
    let run = || {
        let mut state = state();
        let mut done = Vec::new();
        loop {
            // (as a statement of its own, so that the queue is free again while the item is worked on)
            let next = queue.lock().unwrap().next();
            let Some((index, item)) = next else { break };
            done.push((index, work(&mut state, item)));
        }
        done
    };
    let mut done = if threads <= 1 { run() } else {
        std::thread::scope(|scope| {
            let others: Vec<_> = (1..threads).map(|_| scope.spawn(&run)).collect();
            let mut done = run();
            for other in others { done.extend(other.join().expect("a worker thread")); }
            done
        })
    };
    done.sort_unstable_by_key(|&(index, _)| index);
    done.into_iter().map(|(_, result)| result).collect()
}
