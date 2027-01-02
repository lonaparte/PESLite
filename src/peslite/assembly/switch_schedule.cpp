// The kernel's routine for a phase-shift modulator's switch schedule (kernel/src/schedule.rs), written again: the
// same places, the same operations in the same order, so that its switches are the kernel's to the bit.
struct SwitchSchedule {
    int modes, pulses, words, groups;
    int words_at, encoded_at, groups_at, modes_at, pulse_at, state_at;
    double* p;
    enum { REQUEST, T, SPAN, WIDTH, PHASE, FREQUENCY, MODE, ENABLED, HELD, NEXT, STOP, SNAP, MINIMUM, EPS, TABLE };
    enum { R_THETA, R_OMEGA, R_SNAP, R_WIDTH, R_PHASE, R_PERIOD, R_LAST, R_LEVEL, R_COUNT, R_MODE, R_CURSORS };
    enum { P_PREV, P_CURSOR, P_VALUE, P_PENDING, P_PENDING_LEVEL, P_HAS_PENDING, P_FIRST, P_DONE, P_LAST_WORD, P_HAS_LAST, P_SIZE };
    enum { G_PHASE, G_FREE, G_BEGIN, G_VALUE, G_HEAD, G_HEAD2, G_TAIL, G_PENDING, G_PENDING_WORD, G_HAS_PENDING, G_SIZE };
    enum { O_PREV, O_AT, O_PENDING, O_PENDING_WORD, O_HAS_PENDING, O_NEXT_WORD, O_SPAN, O_WORD, O_SIZE };
    struct Change { bool some; double time; double value; };

    SwitchSchedule(int m, int n, int w, int g, double* places) : modes(m), pulses(n), words(w), groups(g), p(places) {
        words_at = TABLE;
        encoded_at = words_at + 3 * words;
        groups_at = encoded_at + (1 << words);
        modes_at = groups_at + words;
        pulse_at = modes_at + modes * (2 * pulses + 2);
        state_at = pulse_at + (groups > 0 ? 2 * words + 2 * groups + 2 : 0);
    }
    static double max(double a, double b) { return a < b ? b : a; }
    static double clamp(double v, double low, double high) { return v < low ? low : high < v ? high : v; }
    int raw_size() const { return R_CURSORS + 2 * pulses; }
    int parts_size() const { return raw_size() + P_SIZE; }
    int group(int g) const { return state_at + O_SIZE + g * (G_SIZE + parts_size()); }
    int scratch() const { return group(groups); }
    int source() const { return state_at + O_SIZE; }

    int level_word(double level) const {
        const int row = words_at + static_cast<int>(level + 1.0) * words;
        int word = 0;
        for (int k = 0; k < words; ++k) word |= (p[row + k] != 0.0 ? 1 : 0) << k;
        return word;
    }
    bool in_group(int k, int g) const { return p[groups_at + k] == static_cast<double>(g); }
    bool different(int a, int b, int g) const {
        for (int k = 0; k < words; ++k) if (in_group(k, g) && ((a >> k) & 1) != ((b >> k) & 1)) return true;
        return false;
    }
    bool active(int word, int g) const {
        for (int k = 0; k < words; ++k) if (in_group(k, g) && ((word >> k) & 1) != 0) return true;
        return false;
    }
    int assign(int target, int source, int g) const {
        for (int k = 0; k < words; ++k) if (in_group(k, g)) target = (target & ~(1 << k)) | (source & (1 << k));
        return target;
    }
    int place_word(int at) const {
        int word = 0;
        for (int k = 0; k < words; ++k) word |= (p[at + k] != 0.0 ? 1 : 0) << k;
        return word;
    }
    void put_word(int at, int word) { for (int k = 0; k < words; ++k) p[at + k] = static_cast<double>((word >> k) & 1); }
    double encoded(int word) const { return p[encoded_at + word]; }

    double level(double width, int mode, double y) const {
        if (width <= 0.0) return 0.0;
        const double pi = 3.141592653589793;
        const double half = 0.5 * pi * width;
        const int count = static_cast<int>(p[mode + 1]);
        for (int j = 0; j < count; ++j) {
            const double centre = p[mode + 2 + 2 * j], level = p[mode + 3 + 2 * j];
            double offset = std::remainder(y - centre, 2.0 * pi);
            if (offset == pi) offset = -pi;
            if (-half <= offset && offset < half) return level;
        }
        return 0.0;
    }
    int mode() const {
        const int size = 2 + 2 * pulses;
        for (int m = 0; m < modes; ++m) if (p[modes_at + m * size] == p[MODE]) return modes_at + m * size;
        return -1;
    }

    void raw_start(int r, double t, double last) {
        const double pi = 3.141592653589793;
        const double width_register = p[WIDTH], phase = p[PHASE], frequency = p[FREQUENCY];
        const int mode_at = mode();
        double angle = std::fmod(2.0 * pi * frequency * t, 2.0 * pi);
        if (angle < 0.0) angle += 2.0 * pi;
        const double omega = 2.0 * pi * frequency;
        double period = 1.0 / frequency;
        const double snap = p[SNAP] * period;
        const double width = clamp(width_register, 0.0, 1.0);
        const double first = 0.0;
        const double start = angle + omega * first - phase;
        const double level_now = level(width, mode_at, start + omega * snap);
        int count = 0;
        period = 2.0 * pi / omega;
        if (!(width <= 0.0 || last - snap <= first + snap)) {
            const double half = 0.5 * pi * width;
            const int pulse_count = static_cast<int>(p[mode_at + 1]);
            for (int j = 0; j < pulse_count; ++j) {
                const double centre = p[mode_at + 2 + 2 * j];
                const double bounds[2] = {centre - half, centre + half};
                for (double bound : bounds) {
                    double x = std::fmod(bound - start, 2.0 * pi);
                    if (x < 0.0) x += 2.0 * pi;
                    x /= omega;
                    if (x <= snap) x += period;
                    p[r + R_CURSORS + count] = x;
                    ++count;
                }
            }
        }
        const double values[R_CURSORS] = {angle, omega, snap, width, phase, period, last, level_now, static_cast<double>(count), static_cast<double>(mode_at)};
        for (int k = 0; k < R_CURSORS; ++k) p[r + k] = values[k];
    }
    Change raw_change(int r) {
        const double first = 0.0;
        const double snap = p[r + R_SNAP], last = p[r + R_LAST], period = p[r + R_PERIOD];
        for (;;) {
            int least = -1;
            const int count = static_cast<int>(p[r + R_COUNT]);
            for (int k = 0; k < count; ++k) {
                const double x = p[r + R_CURSORS + k];
                if (first + x <= last - snap && (least < 0 || x < p[r + R_CURSORS + least])) least = k;
            }
            if (least < 0) return {false, 0.0, 0.0};
            const double at = first + p[r + R_CURSORS + least];
            p[r + R_CURSORS + least] += period;
            const double theta = p[r + R_THETA], omega = p[r + R_OMEGA], width = p[r + R_WIDTH], phase = p[r + R_PHASE];
            const double after = level(width, static_cast<int>(p[r + R_MODE]), theta + omega * at - phase + omega * snap);
            if (after != p[r + R_LEVEL]) {
                p[r + R_LEVEL] = after;
                return {true, at, after};
            }
        }
    }

    void set_pending(int b, Change c) {
        p[b + P_HAS_PENDING] = c.some ? 1.0 : 0.0;
        if (c.some) { p[b + P_PENDING] = c.time; p[b + P_PENDING_LEVEL] = c.value; }
    }
    void parts_start(int q, double t, double last) {
        raw_start(q, t, last);
        const int b = q + raw_size();
        const double minimum = p[MINIMUM];
        double value = p[q + R_LEVEL];
        const double prev = 0.0;
        Change c = raw_change(q);
        while (c.some) { if (c.time - prev > minimum) break; value = c.value; c = raw_change(q); }
        p[b + P_PREV] = prev;
        p[b + P_CURSOR] = 0.0;
        p[b + P_VALUE] = value;
        set_pending(b, c);
        p[b + P_FIRST] = 1.0;
        p[b + P_DONE] = 0.0;
        p[b + P_HAS_LAST] = 0.0;
    }
    Change parts_next(int q) {
        const int b = q + raw_size();
        const double minimum = p[MINIMUM];
        if (p[b + P_FIRST] != 0.0) {
            p[b + P_FIRST] = 0.0;
            return {true, 0.0, static_cast<double>(level_word(p[b + P_VALUE]))};
        }
        if (p[b + P_DONE] != 0.0 || p[b + P_HAS_PENDING] == 0.0) return {false, 0.0, 0.0};
        const double boundary = p[b + P_PENDING];
        double value = p[b + P_PENDING_LEVEL];
        Change c = raw_change(q);
        while (c.some) { if (c.time - boundary > minimum) break; value = c.value; c = raw_change(q); }
        if (!c.some && !(p[q + R_LAST] - boundary > minimum)) { p[b + P_DONE] = 1.0; return {false, 0.0, 0.0}; }
        p[b + P_CURSOR] += boundary - p[b + P_PREV];
        p[b + P_PREV] = boundary;
        set_pending(b, c);
        return {true, p[b + P_CURSOR], static_cast<double>(level_word(value))};
    }
    Change distinct(int q, int g) {
        const int b = q + raw_size();
        for (;;) {
            const Change part = parts_next(q);
            if (!part.some) return part;
            const int word = static_cast<int>(part.value);
            if (p[b + P_HAS_LAST] == 0.0 || different(word, static_cast<int>(p[b + P_LAST_WORD]), g)) {
                p[b + P_LAST_WORD] = static_cast<double>(word);
                p[b + P_HAS_LAST] = 1.0;
                return part;
            }
        }
    }
    int word_at(int g, double t, double last, double time) {
        const int q = scratch();
        parts_start(q, t, last);
        int value = static_cast<int>(distinct(q, g).value);
        for (Change part = distinct(q, g); part.some; part = distinct(q, g)) {
            if (part.time > time) break;
            value = static_cast<int>(part.value);
        }
        return value;
    }

    Change group_next(int g, double span, double snap) {
        const int b = group(g);
        for (;;) {
            const int phase = static_cast<int>(p[b + G_PHASE]);
            if (phase == 0) {
                p[b + G_PHASE] = 1.0;
                if (p[b + G_HEAD] != 0.0) return {true, p[b + G_FREE], 0.0};
            } else if (phase == 1) {
                p[b + G_PHASE] = 2.0;
                if (p[b + G_HEAD2] != 0.0) return {true, p[b + G_BEGIN], p[b + G_VALUE]};
            } else if (phase == 2 && p[b + G_TAIL] != 0.0) {
                const Change part = distinct(b + G_SIZE, g);
                if (part.some && part.time < span - snap) {
                    if (part.time > p[b + G_BEGIN] + snap) return part;
                } else {
                    p[b + G_PHASE] = 3.0;
                    return {false, 0.0, 0.0};
                }
            } else {
                return {false, 0.0, 0.0};
            }
        }
    }
    void group_peek(int g, double span, double snap) {
        const int b = group(g);
        const Change c = group_next(g, span, snap);
        p[b + G_HAS_PENDING] = c.some ? 1.0 : 0.0;
        if (c.some) { p[b + G_PENDING] = c.time; p[b + G_PENDING_WORD] = c.value; }
    }
    Change source_next() {
        if (groups == 0) {
            const Change c = raw_change(source());
            return {c.some, c.time, c.some ? static_cast<double>(level_word(c.value)) : 0.0};
        }
        const int o = state_at;
        const double span = p[o + O_SPAN], snap = p[SNAP] * (1.0 / p[FREQUENCY]);
        int least = -1;
        for (int g = 0; g < groups; ++g) {
            const int b = group(g);
            if (p[b + G_HAS_PENDING] != 0.0 && (least < 0 || p[b + G_PENDING] < p[group(least) + G_PENDING])) least = g;
        }
        if (least < 0) return {false, 0.0, 0.0};
        const int b = group(least);
        const double time = p[b + G_PENDING];
        const int word = assign(static_cast<int>(p[o + O_WORD]), static_cast<int>(p[b + G_PENDING_WORD]), least);
        p[o + O_WORD] = static_cast<double>(word);
        group_peek(least, span, snap);
        return {true, time, static_cast<double>(word)};
    }

    void set_out_pending(Change c) {
        const int o = state_at;
        p[o + O_HAS_PENDING] = c.some ? 1.0 : 0.0;
        if (c.some) { p[o + O_PENDING] = c.time; p[o + O_PENDING_WORD] = c.value; }
    }
    Change produce() {
        const int o = state_at;
        const double minimum = p[MINIMUM];
        if (p[o + O_HAS_PENDING] == 0.0) return {false, 0.0, 0.0};
        const double boundary = p[o + O_PENDING];
        double value = p[o + O_PENDING_WORD];
        Change c = source_next();
        while (c.some) { if (c.time - boundary > minimum) break; value = c.value; c = source_next(); }
        set_out_pending(c);
        if (!c.some && !(p[o + O_SPAN] - boundary > minimum)) return {false, 0.0, 0.0};
        p[o + O_AT] += boundary - p[o + O_PREV];
        p[o + O_PREV] = boundary;
        return {true, p[o + O_AT], value};
    }

    void load() {
        const double width = p[WIDTH], phase = p[PHASE], frequency = p[FREQUENCY], mode_register = p[MODE];
        p[STOP] = 0.0;
        if (!(std::isfinite(width) && std::isfinite(phase) && std::isfinite(frequency) && frequency > 0.0 && std::isfinite(mode_register)
              && mode_register == std::trunc(mode_register))) {
            p[STOP] = 1.0;
            return;
        }
        if (mode() < 0) { p[STOP] = 2.0; return; }
        const double t = p[T], span = p[SPAN], minimum = p[MINIMUM], eps = p[EPS];
        const int o = state_at;
        p[o + O_SPAN] = span;
        p[o + O_PREV] = 0.0;
        p[o + O_AT] = t;
        int initial;
        if (groups == 0) {
            const int r = source();
            raw_start(r, t, span);
            initial = level_word(p[r + R_LEVEL]);
        } else {
            initial = pulse_load(t, span);
            if (initial < 0) {
                p[HELD] = encoded(0);
                p[NEXT] = HUGE_VAL;
                p[o + O_HAS_PENDING] = 0.0;
                return;
            }
        }
        p[o + O_WORD] = static_cast<double>(initial);
        int value = initial;
        Change c = source_next();
        while (c.some) { if (c.time - 0.0 > minimum) break; value = static_cast<int>(c.value); c = source_next(); }
        set_out_pending(c);
        int held = value;
        p[NEXT] = HUGE_VAL;
        for (Change s = produce(); s.some; s = produce()) {
            if (s.time <= t + eps) held = static_cast<int>(s.value);
            else { p[NEXT] = s.time; p[o + O_NEXT_WORD] = s.value; break; }
        }
        p[HELD] = encoded(held);
    }
    void advance(bool through) {
        const double t = p[T], eps = p[EPS];
        const int o = state_at;
        p[STOP] = 0.0;
        while (through ? p[NEXT] <= t + eps : std::abs(p[NEXT] - t) < eps) {
            p[HELD] = encoded(static_cast<int>(p[o + O_NEXT_WORD]));
            const Change s = produce();
            if (s.some) { p[NEXT] = s.time; p[o + O_NEXT_WORD] = s.value; }
            else p[NEXT] = HUGE_VAL;
        }
    }
    int pulse_load(double t, double span) {
        const int n = words, gs = groups, at = pulse_at;
        const int entry = at, next = at + n, remaining = at + 2 * n, next_remaining = at + 2 * n + gs, time = at + 2 * n + 2 * gs, restored = time + 1;
        if (p[time] != t) {
            if (p[restored] == 0.0) {
                for (int k = 0; k < n; ++k) p[entry + k] = p[next + k];
                for (int g = 0; g < gs; ++g) p[remaining + g] = p[next_remaining + g];
            }
            p[time] = t;
            p[restored] = 0.0;
        }
        if (p[ENABLED] == 0.0) {
            for (int k = 0; k < n; ++k) p[next + k] = 0.0;
            for (int g = 0; g < gs; ++g) p[next_remaining + g] = 0.0;
            return -1;
        }
        const double period = 1.0 / p[FREQUENCY];
        const double last = span + period;
        const double snap = p[SNAP] * period;
        const int entry_word = place_word(entry);
        int initial = 0, next_word = 0;
        for (int g = 0; g < gs; ++g) {
            const int b = group(g);
            const double free = active(entry_word, g) ? max(0.0, p[remaining + g]) * period : 0.0;
            initial = assign(initial, free > snap ? entry_word : 0, g);
            int after = 0;
            double left = 0.0;
            p[b + G_PHASE] = 0.0; p[b + G_HEAD] = 0.0; p[b + G_HEAD2] = 0.0; p[b + G_TAIL] = 0.0;
            p[b + G_FREE] = free;
            if (free >= span - snap) {
                after = free > span + snap ? entry_word : 0;
                left = max(0.0, (free - span) / period);
            } else {
                p[b + G_HEAD] = free > snap ? 1.0 : 0.0;
                const int q = scratch();
                parts_start(q, t, last);
                const Change p0 = distinct(q, g);
                double begin = HUGE_VAL;
                int value = 0;
                Change part = distinct(q, g);
                if (!part.some) { begin = free; value = static_cast<int>(p0.value); }
                else {
                    for (;;) {
                        if (active(static_cast<int>(part.value), g) && part.time >= free - snap) { begin = part.time; value = static_cast<int>(part.value); break; }
                        part = distinct(q, g);
                        if (!part.some) break;
                    }
                    if (free <= snap && active(static_cast<int>(p0.value), g)
                            && different(static_cast<int>(p0.value), word_at(g, t, last, period - snap), g)) {
                        begin = 0.0;
                        value = static_cast<int>(p0.value);
                    }
                    begin = max(free, begin);
                }
                if (begin < span - snap) {
                    if (begin <= snap) initial = assign(initial, value, g);
                    else p[b + G_HEAD2] = 1.0;
                    p[b + G_BEGIN] = begin;
                    p[b + G_VALUE] = static_cast<double>(value);
                    p[b + G_TAIL] = 1.0;
                    parts_start(b + G_SIZE, t, last);
                    distinct(b + G_SIZE, g);
                    after = word_at(g, t, last, span + snap);
                    if (active(after, g)) {
                        const int q2 = scratch();
                        parts_start(q2, t, last);
                        distinct(q2, g);
                        for (Change later = distinct(q2, g); later.some; later = distinct(q2, g)) {
                            if (later.time > span + snap) { left = (later.time - span) / period; break; }
                        }
                    }
                }
            }
            next_word = assign(next_word, after, g);
            p[next_remaining + g] = left;
        }
        put_word(next, next_word);
        for (int g = 0; g < gs; ++g) group_peek(g, span, snap);
        return initial;
    }
};
inline void switch_schedule(int modes, int pulses, int words, int groups, double* places) {
    SwitchSchedule s(modes, pulses, words, groups, places);
    if (places[SwitchSchedule::REQUEST] == 1.0) s.load(); else s.advance(places[SwitchSchedule::REQUEST] == 2.0);
}
