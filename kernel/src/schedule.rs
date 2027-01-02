//! The kernel's routine for a phase-shift modulator's switch schedule: what a model's call (`ops::CALL`) of an
//! external with a `Schedule` runs, on the places of its call, in place of the export's containers.
//!
//! The export (cpp.py `PhaseShiftModulator`, `PulseSequenceState`, `merge_short_intervals`, the schedule of
//! `make_switches_*` and the loop that applies it) makes at each load of the compare registers the list of every edge
//! of the load interval, sorts it, keeps the level changes, merges changes closer than the shortest interval and
//! installs the rest as switches. The pattern is periodic: the edges of one pulse boundary are one arithmetic sequence
//! of times, so the sorted list is a merge of the sequences (one cursor each), and every later step reads the list in
//! time order only. Here each list is therefore a stream whose state is a few places, and the switches are made one
//! at a time: a load gives the held value and the first switch, and each switch, when the loop reaches it, the next.
//! How many switches a load interval has follows from the frequency register, a run-time value, so nothing here holds
//! them; the places are as many as the sizes (`Schedule`) say, which the mode table and the bridge's words make.
//! Complete-pulse updates (`PulseSequenceState`) read their parts in time order too: what they look up at a load is
//! read from a stream started again from the registers (it is a function of them), and their changes are merged by
//! time and group.
//!
//! Every value is made by the export's operations in the export's order (+, -, *, /, comparisons, fmod and remainder,
//! which are exact), so the switch times and values are the export's to the bit. Where two changes of one group have
//! the same time, the export's sort leaves their order open; here they keep the order they are made in.

use crate::model::Schedule;

const PI: f64 = core::f64::consts::PI;

/// Where the parts of a schedule are among the places of its call. In: what is asked (1 a load, 0 the switches due
/// now, 2 the switches up to now), the time, the load interval, the registers (width, phase, frequency, mode, enabled), the held value; out:
/// the held value, the next switch's time (infinite: none), and a stop (0, 1 invalid registers, 2 a mode the table
/// has not). Then the table the model writes once (`TABLE`, the words per level, the value held per word, the group
/// of each word, per mode its number, its pulse count and its pulses), the complete-pulse state (as the export has
/// it: entry, next, remaining, next remaining, time, restored), and the streams' own places.
#[derive(Clone, Copy, Debug)]
pub struct At { pub words: usize, pub encoded: usize, pub groups: usize, pub modes: usize, pub pulse: usize, pub state: usize, pub end: usize }

pub const REQUEST: usize = 0;
pub const T: usize = 1;
pub const SPAN: usize = 2;
pub const WIDTH: usize = 3;
pub const PHASE: usize = 4;
pub const FREQUENCY: usize = 5;
pub const MODE: usize = 6;
pub const ENABLED: usize = 7;
pub const HELD: usize = 8;
pub const NEXT: usize = 9;
pub const STOP: usize = 10;
/// The table's numbers: the edge snap (in periods), the shortest interval, the run's time resolution.
pub const SNAP: usize = 11;
pub const MINIMUM: usize = 12;
pub const EPS: usize = 13;
const TABLE: usize = 14;

// a stream of edges (`Raw`): its places from its first
const R_THETA: usize = 0;
const R_OMEGA: usize = 1;
const R_SNAP: usize = 2;
const R_WIDTH: usize = 3;
const R_PHASE: usize = 4;
const R_PERIOD: usize = 5;
const R_LAST: usize = 6;
const R_LEVEL: usize = 7;
const R_COUNT: usize = 8;
const R_MODE: usize = 9;
const R_CURSORS: usize = 10;
// the parts of a load interval's merged edges (`Parts`), after its edges' places
const P_PREV: usize = 0;
const P_CURSOR: usize = 1;
const P_VALUE: usize = 2;
const P_PENDING: usize = 3;
const P_PENDING_LEVEL: usize = 4;
const P_HAS_PENDING: usize = 5;
const P_FIRST: usize = 6;
const P_DONE: usize = 7;
const P_LAST_WORD: usize = 8;
const P_HAS_LAST: usize = 9;
const P_SIZE: usize = 10;
// a group's changes (complete-pulse updates), before its parts' places
const G_PHASE: usize = 0;
const G_FREE: usize = 1;
const G_BEGIN: usize = 2;
const G_VALUE: usize = 3;
const G_HEAD: usize = 4;
const G_HEAD2: usize = 5;
const G_TAIL: usize = 6;
const G_PENDING: usize = 7;
const G_PENDING_WORD: usize = 8;
const G_HAS_PENDING: usize = 9;
const G_SIZE: usize = 10;
// the switches (`Out`): its places from the first of the state
const O_PREV: usize = 0;
const O_AT: usize = 1;
const O_PENDING: usize = 2;
const O_PENDING_WORD: usize = 3;
const O_HAS_PENDING: usize = 4;
const O_NEXT_WORD: usize = 5;
const O_SPAN: usize = 6;
const O_WORD: usize = 7;
const O_SIZE: usize = 8;

impl Schedule {
    /// The places of a call, None where the sizes are not those of a schedule (no mode, no word, or more than fit).
    pub fn layout(&self) -> Option<At> {
        let &Schedule { modes, pulses, words, groups } = self;
        if modes == 0 || words == 0 || words >= usize::BITS as usize - 1 || groups > words { return None; }
        let words_at = TABLE;
        let encoded = words_at.checked_add(words.checked_mul(3)?)?;
        let groups_at = encoded.checked_add(1usize.checked_shl(words as u32)?)?;
        let modes_at = groups_at.checked_add(words)?;
        let pulse = modes_at.checked_add(modes.checked_mul(pulses.checked_mul(2)?.checked_add(2)?)?)?;
        let state = pulse.checked_add(if groups > 0 { 2 * words + 2 * groups + 2 } else { 0 })?;
        let raw = R_CURSORS.checked_add(pulses.checked_mul(2)?)?;
        let parts = raw.checked_add(P_SIZE)?;
        let streams = if groups == 0 { raw } else { groups.checked_mul(G_SIZE.checked_add(parts)?)?.checked_add(parts)? };
        let end = state.checked_add(O_SIZE)?.checked_add(streams)?;
        Some(At { words: words_at, encoded, groups: groups_at, modes: modes_at, pulse, state, end })
    }
}

/// `run` as compiled code calls it, with the schedule's sizes (`jit`, `wasmgen`; the browser's kernel exports it as
/// `pesk_schedule`).
///
/// # Safety
/// `places` addresses the places of a schedule of these sizes, which a model's check has made sure of.
pub unsafe extern "C" fn call(modes: usize, pulses: usize, words: usize, groups: usize, places: *mut f64) {
    let s = Schedule { modes, pulses, words, groups };
    let count = s.layout().expect("a schedule the model was checked to have").end;
    run(&s, unsafe { std::slice::from_raw_parts_mut(places, count) });
}

/// Do what the places ask (a load or the switches due now) and write the result there.
pub fn run(s: &Schedule, p: &mut [f64]) {
    let at = s.layout().expect("a schedule the model was checked to have");
    let mut c = Call { s: *s, at, p };
    match c.p[REQUEST] { 1.0 => c.load(), 2.0 => c.through(), _ => c.advance() }
}

/// std::max and std::min as C++ has them.
fn max(a: f64, b: f64) -> f64 { if a < b { b } else { a } }
fn clamp(v: f64, low: f64, high: f64) -> f64 { if v < low { low } else if high < v { high } else { v } }

struct Call<'a> { s: Schedule, at: At, p: &'a mut [f64] }

impl Call<'_> {
    fn raw_size(&self) -> usize { R_CURSORS + 2 * self.s.pulses }
    fn parts_size(&self) -> usize { self.raw_size() + P_SIZE }
    /// The first place of group `g`'s changes, and of the scratch parts that a load reads again.
    fn group(&self, g: usize) -> usize { self.at.state + O_SIZE + g * (G_SIZE + self.parts_size()) }
    fn scratch(&self) -> usize { self.group(self.s.groups) }
    fn source(&self) -> usize { self.at.state + O_SIZE }

    // ---- words: a word is held as the number whose bit k is its value k (every value is 0 or 1)
    fn level_word(&self, level: f64) -> usize {
        let row = self.at.words + (level + 1.0) as usize * self.s.words;
        (0..self.s.words).fold(0, |word, k| word | (((self.p[row + k] != 0.0) as usize) << k))
    }
    fn in_group(&self, k: usize, g: usize) -> bool { self.p[self.at.groups + k] == g as f64 }
    fn different(&self, a: usize, b: usize, g: usize) -> bool { (0..self.s.words).any(|k| self.in_group(k, g) && (a >> k & 1) != (b >> k & 1)) }
    fn active(&self, word: usize, g: usize) -> bool { (0..self.s.words).any(|k| self.in_group(k, g) && word >> k & 1 != 0) }
    fn assign(&self, target: usize, source: usize, g: usize) -> usize {
        (0..self.s.words).fold(target, |word, k| if self.in_group(k, g) { word & !(1 << k) | (source & 1 << k) } else { word })
    }
    fn place_word(&self, at: usize) -> usize { (0..self.s.words).fold(0, |word, k| word | (((self.p[at + k] != 0.0) as usize) << k)) }
    fn put_word(&mut self, at: usize, word: usize) { for k in 0..self.s.words { self.p[at + k] = (word >> k & 1) as f64; } }
    fn encoded(&self, word: usize) -> f64 { self.p[self.at.encoded + word] }

    /// The level just after angle `y` (`PhaseShiftModulator::level`): the pulse of the mode at `mode` that covers it.
    fn level(&self, width: f64, mode: usize, y: f64) -> f64 {
        if width <= 0.0 { return 0.0; }
        let half = 0.5 * PI * width;
        for j in 0..self.p[mode + 1] as usize {
            let (centre, level) = (self.p[mode + 2 + 2 * j], self.p[mode + 3 + 2 * j]);
            let mut offset = libm::remainder(y - centre, 2.0 * PI);
            if offset == PI { offset = -PI; }
            if -half <= offset && offset < half { return level; }
        }
        0.0
    }

    // ---- the edges of one load interval (`PhaseShiftModulator::edges` from the start of the interval)
    fn raw_start(&mut self, r: usize, t: f64, last: f64) {
        let (width, phase, frequency) = (self.p[WIDTH], self.p[PHASE], self.p[FREQUENCY]);
        let mode = self.mode().expect("a mode checked at the load");
        let mut angle = libm::fmod(2.0 * PI * frequency * t, 2.0 * PI);
        if angle < 0.0 { angle += 2.0 * PI; }
        let omega = 2.0 * PI * frequency;
        let period = 1.0 / frequency;
        let snap = self.p[SNAP] * period;
        let width = clamp(width, 0.0, 1.0);
        let first = 0.0;
        let start = angle + omega * first - phase;
        let level = self.level(width, mode, start + omega * snap);
        let mut count = 0;
        let period = 2.0 * PI / omega;
        if !(width <= 0.0 || last - snap <= first + snap) {
            let half = 0.5 * PI * width;
            for j in 0..self.p[mode + 1] as usize {
                let centre = self.p[mode + 2 + 2 * j];
                for bound in [centre - half, centre + half] {
                    let mut x = libm::fmod(bound - start, 2.0 * PI);
                    if x < 0.0 { x += 2.0 * PI; }
                    x /= omega;
                    if x <= snap { x += period; }
                    self.p[r + R_CURSORS + count] = x;
                    count += 1;
                }
            }
        }
        for (k, value) in [angle, omega, snap, width, phase, period, last, level, count as f64, mode as f64].into_iter().enumerate() { self.p[r + k] = value; }
    }

    /// The next level change of edges `r`: the earliest edge (a merge of the boundaries' sequences) whose level differs.
    fn raw_change(&mut self, r: usize) -> Option<(f64, f64)> {
        let first = 0.0;
        let (snap, last, period) = (self.p[r + R_SNAP], self.p[r + R_LAST], self.p[r + R_PERIOD]);
        loop {
            let mut least: Option<usize> = None;
            for k in 0..self.p[r + R_COUNT] as usize {
                let x = self.p[r + R_CURSORS + k];
                if first + x <= last - snap && least.is_none_or(|j| x < self.p[r + R_CURSORS + j]) { least = Some(k); }
            }
            let k = least?;
            let at = first + self.p[r + R_CURSORS + k];
            self.p[r + R_CURSORS + k] += period;
            let (theta, omega, width, phase) = (self.p[r + R_THETA], self.p[r + R_OMEGA], self.p[r + R_WIDTH], self.p[r + R_PHASE]);
            let after = self.level(width, self.p[r + R_MODE] as usize, theta + omega * at - phase + omega * snap);
            if after != self.p[r + R_LEVEL] {
                self.p[r + R_LEVEL] = after;
                return Some((at, after));
            }
        }
    }

    // ---- the merged segments of edges as parts (cursor, word): the export's `raw` of a complete-pulse load
    fn parts_start(&mut self, q: usize, t: f64, last: f64) {
        self.raw_start(q, t, last);
        let (b, minimum) = (q + self.raw_size(), self.p[MINIMUM]);
        let (mut value, prev) = (self.p[q + R_LEVEL], 0.0);
        let mut c = self.raw_change(q);
        while let Some((time, level)) = c { if time - prev > minimum { break } value = level; c = self.raw_change(q); }
        self.p[b + P_PREV] = prev;
        self.p[b + P_CURSOR] = 0.0;
        self.p[b + P_VALUE] = value;
        self.set_pending(b, c);
        self.p[b + P_FIRST] = 1.0;
        self.p[b + P_DONE] = 0.0;
        self.p[b + P_HAS_LAST] = 0.0;
    }
    fn set_pending(&mut self, b: usize, c: Option<(f64, f64)>) {
        self.p[b + P_HAS_PENDING] = c.is_some() as u8 as f64;
        if let Some((time, level)) = c { self.p[b + P_PENDING] = time; self.p[b + P_PENDING_LEVEL] = level; }
    }
    fn parts_next(&mut self, q: usize) -> Option<(f64, usize)> {
        let (b, minimum) = (q + self.raw_size(), self.p[MINIMUM]);
        if self.p[b + P_FIRST] != 0.0 {
            self.p[b + P_FIRST] = 0.0;
            return Some((0.0, self.level_word(self.p[b + P_VALUE])));
        }
        if self.p[b + P_DONE] != 0.0 || self.p[b + P_HAS_PENDING] == 0.0 { return None; }
        let (boundary, mut value) = (self.p[b + P_PENDING], self.p[b + P_PENDING_LEVEL]);
        let mut c = self.raw_change(q);
        while let Some((time, level)) = c { if time - boundary > minimum { break } value = level; c = self.raw_change(q); }
        if c.is_none() && !(self.p[q + R_LAST] - boundary > minimum) { self.p[b + P_DONE] = 1.0; return None; }
        self.p[b + P_CURSOR] += boundary - self.p[b + P_PREV];
        self.p[b + P_PREV] = boundary;
        self.set_pending(b, c);
        Some((self.p[b + P_CURSOR], self.level_word(value)))
    }
    /// The parts of group `g`: a segment begins one where its word differs, in the group, from the part before.
    fn distinct(&mut self, q: usize, g: usize) -> Option<(f64, usize)> {
        let b = q + self.raw_size();
        loop {
            let (cursor, word) = self.parts_next(q)?;
            if self.p[b + P_HAS_LAST] == 0.0 || self.different(word, self.p[b + P_LAST_WORD] as usize, g) {
                self.p[b + P_LAST_WORD] = word as f64;
                self.p[b + P_HAS_LAST] = 1.0;
                return Some((cursor, word));
            }
        }
    }
    /// `at(parts, time)` of group `g`: the word of the last part that begins by `time`.
    fn word_at(&mut self, g: usize, t: f64, last: f64, time: f64) -> usize {
        let q = self.scratch();
        self.parts_start(q, t, last);
        let mut value = self.distinct(q, g).expect("a first part").1;
        while let Some((cursor, word)) = self.distinct(q, g) { if cursor > time { break } value = word; }
        value
    }

    // ---- the changes of group g (complete-pulse updates), in the order the export makes them
    fn group_next(&mut self, g: usize, span: f64, snap: f64) -> Option<(f64, usize)> {
        let b = self.group(g);
        loop {
            match self.p[b + G_PHASE] as u8 {
                0 => { self.p[b + G_PHASE] = 1.0; if self.p[b + G_HEAD] != 0.0 { return Some((self.p[b + G_FREE], 0)); } }
                1 => { self.p[b + G_PHASE] = 2.0; if self.p[b + G_HEAD2] != 0.0 { return Some((self.p[b + G_BEGIN], self.p[b + G_VALUE] as usize)); } }
                2 if self.p[b + G_TAIL] != 0.0 => {
                    let q = b + G_SIZE;
                    match self.distinct(q, g) {
                        Some((cursor, word)) if cursor < span - snap => { if cursor > self.p[b + G_BEGIN] + snap { return Some((cursor, word)); } }
                        _ => { self.p[b + G_PHASE] = 3.0; return None; }
                    }
                }
                _ => return None,
            }
        }
    }
    fn group_peek(&mut self, g: usize, span: f64, snap: f64) {
        let b = self.group(g);
        let c = self.group_next(g, span, snap);
        self.p[b + G_HAS_PENDING] = c.is_some() as u8 as f64;
        if let Some((time, word)) = c { self.p[b + G_PENDING] = time; self.p[b + G_PENDING_WORD] = word as f64; }
    }

    /// The next change of what is switched: (time, word). Without complete-pulse updates the edges' level changes;
    /// with them, the groups' changes merged by time and group, each written into the word so far.
    fn source_next(&mut self) -> Option<(f64, usize)> {
        if self.s.groups == 0 {
            let r = self.source();
            return self.raw_change(r).map(|(time, level)| (time, self.level_word(level)));
        }
        let o = self.at.state;
        let (span, snap) = (self.p[o + O_SPAN], self.p[SNAP] * (1.0 / self.p[FREQUENCY]));
        let mut least: Option<usize> = None;
        for g in 0..self.s.groups {
            let b = self.group(g);
            if self.p[b + G_HAS_PENDING] != 0.0 && least.is_none_or(|h| self.p[b + G_PENDING] < self.p[self.group(h) + G_PENDING]) { least = Some(g); }
        }
        let g = least?;
        let b = self.group(g);
        let time = self.p[b + G_PENDING];
        let word = self.assign(self.p[o + O_WORD] as usize, self.p[b + G_PENDING_WORD] as usize, g);
        self.p[o + O_WORD] = word as f64;
        self.group_peek(g, span, snap);
        Some((time, word))
    }

    // ---- the switches: merge_short_intervals and the schedule, one switch at a time
    fn set_out_pending(&mut self, c: Option<(f64, usize)>) {
        let o = self.at.state;
        self.p[o + O_HAS_PENDING] = c.is_some() as u8 as f64;
        if let Some((time, word)) = c { self.p[o + O_PENDING] = time; self.p[o + O_PENDING_WORD] = word as f64; }
    }
    /// The next switch (time, word), or None: its change, the later ones within the shortest interval of it (their
    /// word is the switch's), and none where the last change is within the shortest interval of the end.
    fn produce(&mut self) -> Option<(f64, usize)> {
        let (o, minimum) = (self.at.state, self.p[MINIMUM]);
        if self.p[o + O_HAS_PENDING] == 0.0 { return None; }
        let (boundary, mut value) = (self.p[o + O_PENDING], self.p[o + O_PENDING_WORD] as usize);
        let mut c = self.source_next();
        while let Some((time, word)) = c { if time - boundary > minimum { break } value = word; c = self.source_next(); }
        self.set_out_pending(c);
        if c.is_none() && !(self.p[o + O_SPAN] - boundary > minimum) { return None; }
        self.p[o + O_AT] += boundary - self.p[o + O_PREV];
        self.p[o + O_PREV] = boundary;
        Some((self.p[o + O_AT], value))
    }

    fn mode(&self) -> Option<usize> {
        let size = 2 + 2 * self.s.pulses;
        (0..self.s.modes).map(|m| self.at.modes + m * size).find(|&at| self.p[at] == self.p[MODE])
    }

    /// A load: the export's checks of the registers, the first segment's word as the held value (changes within the
    /// shortest interval of the start belong to it), switches that fall at the load applied, and the first later one.
    fn load(&mut self) {
        let (width, phase, frequency, mode) = (self.p[WIDTH], self.p[PHASE], self.p[FREQUENCY], self.p[MODE]);
        self.p[STOP] = 0.0;
        if !(width.is_finite() && phase.is_finite() && frequency.is_finite() && frequency > 0.0 && mode.is_finite() && mode == libm::trunc(mode)) {
            self.p[STOP] = 1.0;
            return;
        }
        if self.mode().is_none() { self.p[STOP] = 2.0; return; }
        let (t, span, minimum, eps) = (self.p[T], self.p[SPAN], self.p[MINIMUM], self.p[EPS]);
        let o = self.at.state;
        self.p[o + O_SPAN] = span;
        self.p[o + O_PREV] = 0.0;
        self.p[o + O_AT] = t;
        let initial = if self.s.groups == 0 {
            let r = self.source();
            self.raw_start(r, t, span);
            self.level_word(self.p[r + R_LEVEL])
        } else {
            match self.pulse_load(t, span) { Some(word) => word, None => {
                self.p[HELD] = self.encoded(0);
                self.p[NEXT] = f64::INFINITY;
                self.p[o + O_HAS_PENDING] = 0.0;
                return;
            } }
        };
        self.p[o + O_WORD] = initial as f64;
        let mut value = initial;
        let mut c = self.source_next();
        while let Some((time, word)) = c { if time - 0.0 > minimum { break } value = word; c = self.source_next(); }
        self.set_out_pending(c);
        let mut held = value;
        self.p[NEXT] = f64::INFINITY;
        while let Some((at, word)) = self.produce() {
            if at <= t + eps { held = word; } else { self.p[NEXT] = at; self.p[o + O_NEXT_WORD] = word as f64; break; }
        }
        self.p[HELD] = self.encoded(held);
    }

    /// The switches due now (within the time resolution of `t`) applied, in turn, and the next one made.
    fn advance(&mut self) {
        let (t, eps) = (self.p[T], self.p[EPS]);
        self.apply_while(|next| (next - t).abs() < eps);
    }

    /// Every switch up to `t` (by the time resolution) applied: where a run continues from a time within a load
    /// interval, the switches the interval had made by then, as a load applies those up to its own time.
    fn through(&mut self) {
        let (t, eps) = (self.p[T], self.p[EPS]);
        self.apply_while(|next| next <= t + eps);
    }

    fn apply_while(&mut self, due: impl Fn(f64) -> bool) {
        let o = self.at.state;
        self.p[STOP] = 0.0;
        while due(self.p[NEXT]) {
            self.p[HELD] = self.encoded(self.p[o + O_NEXT_WORD] as usize);
            match self.produce() {
                Some((at, word)) => { self.p[NEXT] = at; self.p[o + O_NEXT_WORD] = word as f64; }
                None => self.p[NEXT] = f64::INFINITY,
            }
        }
    }

    /// `PulseSequenceState::load`: the state passed on from the last load, and per group what is free of the last
    /// pulse, where the next one begins, and the changes in the interval (as streams); the word at the start, or None
    /// where the bridge is not enabled (the zero word, no switch).
    fn pulse_load(&mut self, t: f64, span: f64) -> Option<usize> {
        let (n, g_count, at) = (self.s.words, self.s.groups, self.at.pulse);
        let (entry, next, remaining, next_remaining, time, restored) = (at, at + n, at + 2 * n, at + 2 * n + g_count, at + 2 * n + 2 * g_count, at + 2 * n + 2 * g_count + 1);
        if self.p[time] != t {
            if self.p[restored] == 0.0 {
                for k in 0..n { self.p[entry + k] = self.p[next + k]; }
                for g in 0..g_count { self.p[remaining + g] = self.p[next_remaining + g]; }
            }
            self.p[time] = t;
            self.p[restored] = 0.0;
        }
        if self.p[ENABLED] == 0.0 {
            for k in 0..n { self.p[next + k] = 0.0; }
            for g in 0..g_count { self.p[next_remaining + g] = 0.0; }
            return None;
        }
        let period = 1.0 / self.p[FREQUENCY];
        let last = span + period;
        let snap = self.p[SNAP] * period;
        let entry_word = self.place_word(entry);
        let (mut initial, mut next_word) = (0usize, 0usize);
        for g in 0..g_count {
            let b = self.group(g);
            let free = if self.active(entry_word, g) { max(0.0, self.p[remaining + g]) * period } else { 0.0 };
            initial = self.assign(initial, if free > snap { entry_word } else { 0 }, g);
            let (mut after, mut left) = (0usize, 0.0);
            for k in [G_PHASE, G_HEAD, G_HEAD2, G_TAIL] { self.p[b + k] = 0.0; }
            self.p[b + G_FREE] = free;
            if free >= span - snap {
                after = if free > span + snap { entry_word } else { 0 };
                left = max(0.0, (free - span) / period);
            } else {
                self.p[b + G_HEAD] = (free > snap) as u8 as f64;
                let q = self.scratch();
                self.parts_start(q, t, last);
                let p0 = self.distinct(q, g).expect("a first part");
                let mut begin = f64::INFINITY;
                let mut value = 0;
                match self.distinct(q, g) {
                    None => { begin = free; value = p0.1; }
                    Some(mut part) => {
                        loop {
                            if self.active(part.1, g) && part.0 >= free - snap { begin = part.0; value = part.1; break; }
                            match self.distinct(q, g) { Some(later) => part = later, None => break }
                        }
                        if free <= snap && self.active(p0.1, g) {
                            let later = self.word_at(g, t, last, period - snap);
                            if self.different(p0.1, later, g) { begin = 0.0; value = p0.1; }
                        }
                        begin = max(free, begin);
                    }
                }
                if begin < span - snap {
                    if begin <= snap { initial = self.assign(initial, value, g); } else { self.p[b + G_HEAD2] = 1.0; }
                    self.p[b + G_BEGIN] = begin;
                    self.p[b + G_VALUE] = value as f64;
                    // the tail: the parts after the first, read as the changes come due
                    self.p[b + G_TAIL] = 1.0;
                    self.parts_start(b + G_SIZE, t, last);
                    self.distinct(b + G_SIZE, g);
                    after = self.word_at(g, t, last, span + snap);
                    if self.active(after, g) {
                        let q = self.scratch();
                        self.parts_start(q, t, last);
                        self.distinct(q, g);
                        while let Some((cursor, _)) = self.distinct(q, g) {
                            if cursor > span + snap { left = (cursor - span) / period; break; }
                        }
                    }
                }
            }
            next_word = self.assign(next_word, after, g);
            self.p[next_remaining + g] = left;
        }
        self.put_word(next, next_word);
        for g in 0..g_count { self.group_peek(g, span, snap); }
        Some(initial)
    }
}

#[cfg(test)]
mod tests {
    //! The routine against the export's algorithm written again here as the export has it (lists and a sort): the
    //! same held values, switch times and values, and complete-pulse state, bit for bit.
    use super::*;

    const MODES: [(f64, &[(f64, f64)]); 4] = [(0.0, &[(0.0, 1.0), (PI, -1.0)]), (1.0, &[(0.0, 1.0)]), (3.0, &[]), (4.0, &[(PI, -1.0)])];
    const SNAP_FRACTION: f64 = 1e-9;
    const TIME_EPS: f64 = 1e-10;

    // ---- the export's algorithm (cpp.py _PHASE_SHIFT_KERNEL, _SHORT_INTERVALS, _PULSE_SEQUENCE_KERNEL, the schedule)
    fn level(width: f64, mode: f64, y: f64) -> f64 {
        if width <= 0.0 { return 0.0; }
        let half = 0.5 * PI * width;
        for &(centre, level) in MODES.iter().find(|m| m.0 == mode).unwrap().1 {
            let mut offset = libm::remainder(y - centre, 2.0 * PI);
            if offset == PI { offset = -PI; }
            if -half <= offset && offset < half { return level; }
        }
        0.0
    }
    fn merge<V: Copy>(span: f64, minimum: f64, mut value: V, changes: &[(f64, V)]) -> Vec<(f64, V)> {
        let (mut result, mut previous) = (Vec::new(), 0.0);
        for &(at, next) in changes {
            if at - previous > minimum { result.push((at - previous, value)); previous = at; }
            value = next;
        }
        if span - previous > minimum || result.is_empty() { result.push((span - previous, value)); } else { result.last_mut().unwrap().0 += span - previous; }
        result
    }
    fn modulator(t: f64, span: f64, width: f64, phase: f64, frequency: f64, mode: f64, minimum: f64) -> Vec<(f64, f64)> {
        let (initial, changes) = edges(t, span, width, phase, frequency, mode);
        merge(span, minimum, initial, &changes)
    }
    /// The level at the start and the level changes of a load interval (`PhaseShiftModulator::edges`).
    fn edges(t: f64, span: f64, width: f64, phase: f64, frequency: f64, mode: f64) -> (f64, Vec<(f64, f64)>) {
        let mut theta = libm::fmod(2.0 * PI * frequency * t, 2.0 * PI);
        if theta < 0.0 { theta += 2.0 * PI; }
        let omega = 2.0 * PI * frequency;
        let snap = SNAP_FRACTION * (1.0 / frequency);
        let width = clamp(width, 0.0, 1.0);
        let (first, last) = (0.0, span);
        let start = theta + omega * first - phase;
        let initial = level(width, mode, start + omega * snap);
        let mut changes = Vec::new();
        if !(width <= 0.0 || last - snap <= first + snap) {
            let period = 2.0 * PI / omega;
            let half = 0.5 * PI * width;
            let mut times = Vec::new();
            for &(centre, _) in MODES.iter().find(|m| m.0 == mode).unwrap().1 {
                for bound in [centre - half, centre + half] {
                    let mut x = libm::fmod(bound - start, 2.0 * PI);
                    if x < 0.0 { x += 2.0 * PI; }
                    x /= omega;
                    if x <= snap { x += period; }
                    while first + x <= last - snap { times.push(first + x); x += period; }
                }
            }
            times.sort_by(f64::total_cmp);
            let mut previous = initial;
            for at in times {
                let after = level(width, mode, theta + omega * at - phase + omega * snap);
                if after != previous { changes.push((at, after)); previous = after; }
            }
        }
        (initial, changes)
    }
    type Word = [f64; 2];
    fn word(level: f64) -> Word { [if level == 1.0 { 1.0 } else { 0.0 }, if level == -1.0 { 1.0 } else { 0.0 }] }
    fn encode(word: Word) -> f64 { word[0] - word[1] }
    fn schedule(t: f64, segments: &[(f64, Word)]) -> (f64, Vec<(f64, f64)>) {
        let mut held = encode(segments[0].1);
        let (mut at, mut switches) = (t, Vec::new());
        for k in 0..segments.len() - 1 {
            at += segments[k].0;
            let value = encode(segments[k + 1].1);
            if at <= t + TIME_EPS { held = value; } else { switches.push((at, value)); }
        }
        (held, consumed(&switches))
    }
    /// The switches as the export's loop applies them: at a switch's time every switch within the time resolution of
    /// it, the last one's value held.
    fn consumed(switches: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let (mut out, mut k) = (Vec::new(), 0);
        while k < switches.len() {
            let t = switches[k].0;
            let mut value = switches[k].1;
            while k < switches.len() && (switches[k].0 - t).abs() < TIME_EPS { value = switches[k].1; k += 1; }
            out.push((t, value));
        }
        out
    }
    /// The export's PulseSequenceState with its groups (words 0 and 1 in `groups`).
    #[derive(Clone, PartialEq, Debug)]
    struct Pulse { groups: [usize; 2], g: usize, entry: Word, next: Word, remaining: Vec<f64>, next_remaining: Vec<f64>, time: f64, restored: bool }
    impl Pulse {
        fn different(&self, a: Word, b: Word, g: usize) -> bool { (0..2).any(|k| self.groups[k] == g && a[k] != b[k]) }
        fn active(&self, w: Word, g: usize) -> bool { (0..2).any(|k| self.groups[k] == g && w[k] != 0.0) }
        fn assign(&self, target: &mut Word, source: Word, g: usize) { for k in 0..2 { if self.groups[k] == g { target[k] = source[k]; } } }
        fn load(&mut self, t: f64, span: f64, period: f64, raw: &[(f64, Word)], enabled: bool, minimum: f64) -> Vec<(f64, Word)> {
            if self.time != t {
                if !self.restored { self.entry = self.next; self.remaining = self.next_remaining.clone(); }
                self.time = t;
                self.restored = false;
            }
            if !enabled { self.next = [0.0; 2]; self.next_remaining = vec![0.0; self.g]; return vec![(span, [0.0; 2])]; }
            let mut changes: Vec<(f64, usize, Word)> = Vec::new();
            let (mut initial, mut next_word) = ([0.0; 2], [0.0; 2]);
            let snap = SNAP_FRACTION * period;
            let at = |parts: &[(f64, Word)], time: f64| { let mut v = parts[0].1; for part in &parts[1..] { if part.0 <= time { v = part.1 } else { break } } v };
            for group in 0..self.g {
                let free = if self.active(self.entry, group) { max(0.0, self.remaining[group]) * period } else { 0.0 };
                self.assign(&mut initial, if free > snap { self.entry } else { [0.0; 2] }, group);
                let (mut after, mut left) = ([0.0; 2], 0.0);
                if free >= span - snap {
                    after = if free > span + snap { self.entry } else { [0.0; 2] };
                    left = max(0.0, (free - span) / period);
                } else {
                    if free > snap { changes.push((free, group, [0.0; 2])); }
                    let mut parts: Vec<(f64, Word)> = Vec::new();
                    let mut cursor = 0.0;
                    for segment in raw {
                        if parts.is_empty() || self.different(parts.last().unwrap().1, segment.1, group) { parts.push((cursor, segment.1)); }
                        cursor += segment.0;
                    }
                    let (mut begin, mut value) = (f64::INFINITY, [0.0; 2]);
                    if parts.len() == 1 { begin = free; value = parts[0].1; } else {
                        for part in &parts[1..] { if self.active(part.1, group) && part.0 >= free - snap { begin = part.0; value = part.1; break; } }
                        if free <= snap && self.active(parts[0].1, group) && self.different(parts[0].1, at(&parts, period - snap), group) { begin = 0.0; value = parts[0].1; }
                        begin = max(free, begin);
                    }
                    if begin < span - snap {
                        if begin <= snap { self.assign(&mut initial, value, group); } else { changes.push((begin, group, value)); }
                        for part in &parts[1..] { if part.0 > begin + snap && part.0 < span - snap { changes.push((part.0, group, part.1)); } }
                        after = at(&parts, span + snap);
                        if self.active(after, group) { if let Some(part) = parts[1..].iter().find(|p| p.0 > span + snap) { left = (part.0 - span) / period; } }
                    }
                }
                self.assign(&mut next_word, after, group);
                self.next_remaining[group] = left;
            }
            self.next = next_word;
            // (a stable sort: changes of one time and group in the order they were made)
            changes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut words = Vec::new();
            let mut w = initial;
            for (time, group, value) in changes { self.assign(&mut w, value, group); words.push((time, w)); }
            merge(span, minimum, initial, &words)
        }
    }

    // ---- the routine, through its places
    fn places(groups: Option<[usize; 2]>, g: usize) -> (Schedule, Vec<f64>) {
        let pulses = MODES.iter().map(|m| m.1.len()).max().unwrap();
        let s = Schedule { modes: MODES.len(), pulses, words: 2, groups: if groups.is_some() { g } else { 0 } };
        let at = s.layout().unwrap();
        let mut p = vec![0.0; at.end];
        p[SNAP] = SNAP_FRACTION;
        p[EPS] = TIME_EPS;
        for (k, level) in [-1.0, 0.0, 1.0].into_iter().enumerate() { p[at.words + 2 * k..at.words + 2 * k + 2].copy_from_slice(&word(level)); }
        for index in 0..4 { p[at.encoded + index] = encode([(index & 1) as f64, (index >> 1 & 1) as f64]); }
        for k in 0..2 { p[at.groups + k] = groups.map_or(0, |g| g[k]) as f64; }
        for (m, (mode, pulse)) in MODES.iter().enumerate() {
            let base = at.modes + m * (2 + 2 * pulses);
            p[base] = *mode;
            p[base + 1] = pulse.len() as f64;
            for (j, (centre, level)) in pulse.iter().enumerate() { p[base + 2 + 2 * j] = *centre; p[base + 3 + 2 * j] = *level; }
        }
        (s, p)
    }
    /// One load and every switch after it, as the kernel's loop takes them: (held, switches).
    fn routine(s: &Schedule, p: &mut [f64], t: f64, span: f64, registers: [f64; 5], minimum: f64) -> (f64, Vec<(f64, f64)>) {
        p[REQUEST] = 1.0; p[T] = t; p[SPAN] = span; p[MINIMUM] = minimum;
        p[WIDTH..=ENABLED].copy_from_slice(&registers);
        run(s, p);
        let held = p[HELD];
        let mut switches = Vec::new();
        while p[NEXT].is_finite() {
            let at = p[NEXT];
            p[REQUEST] = 0.0; p[T] = at;
            run(s, p);
            switches.push((at, p[HELD]));
        }
        (held, switches)
    }

    /// One of the items (all made first), by the generator `n`.
    macro_rules! pick { ($n:expr, [$($item:expr),* $(,)?]) => {{ let items = [$($item),*]; $n.pick(&items) }}; }

    /// A small generator of numbers (the tests need no other crate).
    struct Numbers(u64);
    impl Numbers {
        fn next(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 }
        fn pick<T: Copy>(&mut self, items: &[T]) -> T { items[(self.next() * items.len() as f64) as usize % items.len()] }
        fn uniform(&mut self, low: f64, high: f64) -> f64 { low + (high - low) * self.next() }
    }

    fn plain_case(n: &mut Numbers) -> (f64, f64, [f64; 5], f64) {
        let base = 85000.0;
        let f = base * pick!(n, [1.0, n.uniform(0.2, 20.0), n.uniform(0.9, 1.1)]);
        let span = pick!(n, [1.0 / base, 1.0 / base + 1.0 / f, n.uniform(1e-7, 1e-4)]);
        let t = pick!(n, [0.0, (n.next() * 2e5).floor() * span, n.uniform(0.0, 0.01)]);
        let width = pick!(n, [0.0, 1.0, 1.0 - 1e-15, n.uniform(-0.2, 1.2), n.uniform(0.0, 1e-9)]);
        let phase = pick!(n, [0.0, PI, n.uniform(-10.0, 10.0)]);
        let minimum = pick!(n, [1e-12, 0.0, n.uniform(0.0, 1e-7)]);
        (t, span, [width, phase, f, pick!(n, [0.0, 1.0, 3.0, 4.0]), 1.0], minimum)
    }

    #[test]
    fn edges_merged_and_short_intervals_as_the_export() {
        let mut n = Numbers(0x9e37_79b9_7f4a_7c15);
        let (s, mut p) = places(None, 0);
        let (mut most, mut total) = (0, 0);
        for _ in 0..20000 {
            let (t, span, r, minimum) = plain_case(&mut n);
            let segments: Vec<(f64, Word)> = modulator(t, span, r[0], r[1], r[2], r[3], minimum).into_iter().map(|(l, v)| (l, word(v))).collect();
            let expected = schedule(t, &segments);
            let got = routine(&s, &mut p, t, span, r, minimum);
            assert_eq!(bits(&expected), bits(&got), "t {t:e} span {span:e} registers {r:?} minimum {minimum:e}");
            most = most.max(got.1.len());
            total += got.1.len();
        }
        assert!(most > 100 && total > 100000, "the cases reach many switches in a load ({most}, {total})");
    }

    fn bits(r: &(f64, Vec<(f64, f64)>)) -> (u64, Vec<(u64, u64)>) { (r.0.to_bits(), r.1.iter().map(|(a, b)| (a.to_bits(), b.to_bits())).collect()) }

    #[test]
    fn short_intervals_at_the_start_and_the_end() {
        // edges near the start and the end of the interval, with a shortest interval that swallows them
        let (s, mut p) = places(None, 0);
        let f = 85000.0;
        let span = 1.0 / f;
        for minimum in [0.0, 1e-12, 2e-7, 3e-6, 1.2e-5] {
            for phase in [0.0, 1e-7, -1e-7, PI / 2.0, 2.0 * PI - 1e-9] {
                for width in [0.5, 0.999999, 1.0, 1e-6] {
                    for mode in [0.0, 1.0, 4.0] {
                        let r = [width, phase, f, mode, 1.0];
                        let segments: Vec<(f64, Word)> = modulator(0.0, span, width, phase, f, mode, minimum).into_iter().map(|(l, v)| (l, word(v))).collect();
                        assert_eq!(bits(&schedule(0.0, &segments)), bits(&routine(&s, &mut p, 0.0, span, r, minimum)), "{r:?} {minimum:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_load_and_an_update_exactly_on_an_edge() {
        // phase such that an edge falls at the load (x <= snap: the next period's) and a switch at t + time_eps
        let (s, mut p) = places(None, 0);
        let f = 85000.0;
        let span = 1.0 / f;
        for t in [0.0, 3.0 * span, 1234.0 * span] {
            let theta = { let a = libm::fmod(2.0 * PI * f * t, 2.0 * PI); if a < 0.0 { a + 2.0 * PI } else { a } };
            let half = 0.5 * PI * 0.5;
            for phase in [theta + half, theta - half, theta + half + 2.0 * PI * f * TIME_EPS, theta + half + 2.0 * PI * f * 0.5 * TIME_EPS] {
                let r = [0.5, phase, f, 0.0, 1.0];
                let segments: Vec<(f64, Word)> = modulator(t, span, 0.5, phase, f, 0.0, 1e-12).into_iter().map(|(l, v)| (l, word(v))).collect();
                assert_eq!(bits(&schedule(t, &segments)), bits(&routine(&s, &mut p, t, span, r, 1e-12)), "t {t:e} phase {phase}");
            }
        }
    }

    #[test]
    fn complete_pulse_updates_over_loads() {
        for (groups, g) in [([0, 0], 1), ([0, 1], 2), ([1, 0], 2)] {
            let mut n = Numbers(0x2545_f491_4f6c_dd1d ^ g as u64 ^ (groups[0] as u64) << 8);
            let (s, mut p) = places(Some(groups), g);
            let at = s.layout().unwrap();
            let span = 1.0 / 85000.0;
            let mut switches = 0;
            for _ in 0..300 {
                let mut reference = Pulse { groups, g, entry: [0.0; 2], next: [0.0; 2], remaining: vec![0.0; g], next_remaining: vec![0.0; g], time: -span, restored: false };
                for k in at.pulse..at.state { p[k] = 0.0; }
                p[at.pulse + 4 + 2 * g] = -span;
                let mut registers = [n.uniform(0.0, 1.0), n.uniform(-4.0, 4.0), 85000.0 * pick!(n, [1.0, n.uniform(0.5, 4.0)]), pick!(n, [0.0, 1.0, 3.0, 4.0]), 1.0];
                for k in 0..60 {
                    let t = k as f64 * span;
                    if n.next() < 0.3 {
                        registers = [pick!(n, [0.0, 1.0, n.uniform(-0.1, 1.1)]), n.uniform(-4.0, 4.0), 85000.0 * pick!(n, [1.0, n.uniform(0.5, 4.0)]), pick!(n, [0.0, 1.0, 3.0, 4.0]), 1.0];
                    }
                    registers[4] = if n.next() > 0.05 { 1.0 } else { 0.0 };
                    let period = 1.0 / registers[2];
                    let raw: Vec<(f64, Word)> = modulator(t, span + period, registers[0], registers[1], registers[2], registers[3], 1e-12).into_iter().map(|(l, v)| (l, word(v))).collect();
                    let expected = schedule(t, &reference.load(t, span, period, &raw, registers[4] != 0.0, 1e-12));
                    let got = routine(&s, &mut p, t, span, registers, 1e-12);
                    assert_eq!(bits(&expected), bits(&got), "groups {groups:?} load {k} registers {registers:?}");
                    let state: Vec<f64> = [&reference.entry[..], &reference.next[..], &reference.remaining, &reference.next_remaining, &[reference.time, reference.restored as u8 as f64]].concat();
                    assert_eq!(state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), p[at.pulse..at.state].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "pulse state, load {k}");
                    switches += got.1.len();
                }
            }
            assert!(switches > 1000, "{switches} switches");
        }
    }

    /// A run continued from within a load interval: the load made again at the interval's start, then every switch up to
    /// the continued run's start applied (request 2), as the bridge restores them: the held value and the later switches.
    #[test]
    fn a_continued_interval() {
        let mut n = Numbers(0x5851_f42d_4c95_7f2d);
        let (s, mut p) = places(None, 0);
        for _ in 0..3000 {
            let (t, span, r, minimum) = plain_case(&mut n);
            let now = t + span * pick!(n, [n.next(), 0.0, 1.0, 0.5]);
            let segments: Vec<(f64, Word)> = modulator(t, span, r[0], r[1], r[2], r[3], minimum).into_iter().map(|(l, v)| (l, word(v))).collect();
            // (the bridge: the held value of every switch up to now, the later ones its schedule)
            let mut held = encode(segments[0].1);
            let (mut at, mut later) = (t, Vec::new());
            for k in 0..segments.len() - 1 {
                at += segments[k].0;
                let value = encode(segments[k + 1].1);
                if at <= now + TIME_EPS { held = value; } else { later.push((at, value)); }
            }
            p[REQUEST] = 1.0; p[T] = t; p[SPAN] = span; p[MINIMUM] = minimum;
            p[WIDTH..=ENABLED].copy_from_slice(&r);
            run(&s, &mut p);
            p[REQUEST] = 2.0; p[T] = now;
            run(&s, &mut p);
            let mut got = (p[HELD], Vec::new());
            while p[NEXT].is_finite() {
                let at = p[NEXT];
                p[REQUEST] = 0.0; p[T] = at;
                run(&s, &mut p);
                got.1.push((at, p[HELD]));
            }
            assert_eq!(bits(&(held, consumed(&later))), bits(&got), "t {t:e} now {now:e} registers {r:?}");
        }
    }

    /// The routine's x as `raw_start` makes it for the boundary `bound` (t = 0, the first of the interval).
    fn first_edge(bound: f64, phase: f64, frequency: f64) -> (f64, f64) {
        let omega = 2.0 * PI * frequency;
        let snap = SNAP_FRACTION * (1.0 / frequency);
        let start = 0.0 + omega * 0.0 - phase;
        let mut x = libm::fmod(bound - start, 2.0 * PI);
        if x < 0.0 { x += 2.0 * PI; }
        (x / omega, snap)
    }

    /// An edge exactly a snap after the start belongs to the next period, as in the export (`x <= snap`).
    #[test]
    fn an_edge_exactly_a_snap_after_the_start() {
        let (s, mut p) = places(None, 0);
        // (a pulse so narrow that its boundary and the phase are of the snap's size: the edge can be put on it exactly)
        let (f, width) = (85000.0, 1e-9);
        let half = 0.5 * PI * width;
        let target = SNAP_FRACTION * (1.0 / f) * (2.0 * PI * f);
        let mut found = 0;
        let mut phase = target - half;
        for _ in 0..4000 {
            let (x, snap) = first_edge(half, phase, f);
            if x == snap {
                found += 1;
                let span = 1.0 / f;
                let r = [width, phase, f, 1.0, 1.0];
                let segments: Vec<(f64, Word)> = modulator(0.0, span, width, phase, f, 1.0, 1e-12).into_iter().map(|(l, v)| (l, word(v))).collect();
                assert_eq!(bits(&schedule(0.0, &segments)), bits(&routine(&s, &mut p, 0.0, span, r, 1e-12)), "phase {phase:e}");
            }
            phase = f64::from_bits(if x < snap { phase.to_bits() + 1 } else { phase.to_bits() - 1 });
            if found > 2 { break; }
        }
        assert!(found > 0, "no phase gives an edge exactly a snap after the start");
    }

    /// A change exactly the shortest interval after the switch before it: merged into that switch (`>`, not `>=`).
    #[test]
    fn a_change_exactly_the_shortest_interval_after_a_switch() {
        let mut n = Numbers(0x1234_5678_9abc_def1);
        let (s, mut p) = places(None, 0);
        let mut tried = 0;
        for _ in 0..2000 {
            let (t, span, r, _) = plain_case(&mut n);
            let (_, changes) = edges(t, span, r[0], r[1], r[2], r[3]);
            if changes.len() < 3 { continue; }
            let minimum = changes[2].0 - changes[1].0;
            if !(minimum > 0.0) { continue; }
            let segments: Vec<(f64, Word)> = modulator(t, span, r[0], r[1], r[2], r[3], minimum).into_iter().map(|(l, v)| (l, word(v))).collect();
            assert_eq!(bits(&schedule(t, &segments)), bits(&routine(&s, &mut p, t, span, r, minimum)), "t {t:e} registers {r:?} minimum {minimum:e}");
            tried += 1;
        }
        assert!(tried > 100, "{tried}");
    }

    /// A pulse with exactly a snap of it left at a load (restored): not held at the start (`free > snap`).
    #[test]
    fn a_pulse_with_exactly_a_snap_left() {
        let (s, mut p) = places(Some([0, 0]), 1);
        let at = s.layout().unwrap();
        let span = 1.0 / 85000.0;
        for remaining in [SNAP_FRACTION, 2.0 * SNAP_FRACTION, 0.25] {
            let mut reference = Pulse { groups: [0, 0], g: 1, entry: [1.0, 0.0], next: [0.0; 2], remaining: vec![remaining], next_remaining: vec![0.0], time: -1.0, restored: true };
            let state = [1.0, 0.0, 0.0, 0.0, remaining, 0.0, -1.0, 1.0];
            p[at.pulse..at.state].copy_from_slice(&state);
            let registers = [0.4, 0.3, 85000.0, 0.0, 1.0];
            let period = 1.0 / registers[2];
            let raw: Vec<(f64, Word)> = modulator(0.0, span + period, 0.4, 0.3, 85000.0, 0.0, 1e-12).into_iter().map(|(l, v)| (l, word(v))).collect();
            let expected = schedule(0.0, &reference.load(0.0, span, period, &raw, true, 1e-12));
            assert_eq!(bits(&expected), bits(&routine(&s, &mut p, 0.0, span, registers, 1e-12)), "remaining {remaining}");
        }
    }

    #[test]
    fn stops() {
        let (s, mut p) = places(None, 0);
        for (registers, stop) in [([0.5, 0.0, 85000.0, 2.0, 1.0], 2.0), ([f64::NAN, 0.0, 85000.0, 0.0, 1.0], 1.0), ([0.5, 0.0, 0.0, 0.0, 1.0], 1.0),
                                  ([0.5, 0.0, 85000.0, 0.5, 1.0], 1.0), ([0.5, f64::INFINITY, 85000.0, 0.0, 1.0], 1.0), ([0.5, 0.0, 85000.0, 0.0, 1.0], 0.0)] {
            p[REQUEST] = 1.0; p[T] = 0.0; p[SPAN] = 1.0 / 85000.0;
            p[WIDTH..=ENABLED].copy_from_slice(&registers);
            run(&s, &mut p);
            assert_eq!(p[STOP], stop, "{registers:?}");
        }
    }

    #[test]
    fn sizes() {
        assert!(Schedule { modes: 0, pulses: 2, words: 2, groups: 0 }.layout().is_none());
        assert!(Schedule { modes: 4, pulses: 2, words: 0, groups: 0 }.layout().is_none());
        assert!(Schedule { modes: 4, pulses: 2, words: 2, groups: 3 }.layout().is_none());
        assert!(Schedule { modes: 4, pulses: usize::MAX, words: 2, groups: 0 }.layout().is_none());
        assert!(Schedule { modes: 4, pulses: 2, words: 70, groups: 0 }.layout().is_none());
        assert!(Schedule { modes: 4, pulses: 2, words: 2, groups: 1 }.layout().is_some());
    }
}
