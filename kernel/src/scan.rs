//! A reading of the kernel's own sources: no math function whose result the standard library
//! leaves to the platform is called anywhere but through `libm`.
//!
//! The interpreter, the compiled code's helpers and the WebAssembly build give the same bits on
//! every machine because every sine, exponential and power is the same code (`libm`, a port of
//! one C library). The standard library's `f64::sin`, `powf`, `exp`, ... promise no such thing:
//! they call the platform's own library, which may round differently, and an engine decision or a
//! result that hangs on one is then not the same everywhere. What IEEE 754 fixes to the last bit
//! (`sqrt`, `abs`, `floor`, `ceil`, `trunc`, `mul_add`, the four operations) is allowed.

/// The methods of `f64` and `f32` whose precision the standard library does not specify.
const LEFT_TO_THE_PLATFORM: [&str; 31] = [
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sin_cos", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "exp", "exp2", "exp_m1", "ln", "ln_1p", "log", "log2", "log10", "powf", "powi", "cbrt", "hypot", "gamma", "ln_gamma", "erf", "erfc", "to_degrees",
];

/// The part of a source file that is the kernel itself: without comments, and without its tests
/// (a test module is the last thing in a file here).
fn kernel_part(text: &str) -> String {
    let end = text.find("#[cfg(test)]").unwrap_or(text.len());
    text[..end].lines().map(|line| line.split("//").next().unwrap()).collect::<Vec<_>>().join("\n")
}

/// The calls in `code` of a function left to the platform: as a method (`x.exp()`) or by its
/// path (`f64::exp`), with the line each is on.
fn calls(code: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    let word = |c: char| c.is_alphanumeric() || c == '_';
    for (number, line) in code.lines().enumerate() {
        for name in LEFT_TO_THE_PLATFORM {
            for (at, _) in line.match_indices(name) {
                let before = &line[..at];
                let after = &line[at + name.len()..];
                // the whole name, not a part of a longer one
                if before.chars().next_back().is_some_and(word) || after.chars().next().is_some_and(word) { continue; }
                let method = before.ends_with('.') && after.starts_with('(');
                let path = before.ends_with("f64::") || before.ends_with("f32::");
                if method || path { found.push((number + 1, name.to_string())); }
            }
        }
    }
    found
}

#[test]
fn the_scan_sees_what_it_looks_for() {
    assert_eq!(calls("let y = x.exp();"), vec![(1, "exp".to_string())]);
    assert_eq!(calls("un!(i, f64::sin)"), vec![(1, "sin".to_string())]);
    assert_eq!(calls("a\nlet (s, c) = angle.sin_cos();").len(), 1);
    assert_eq!(calls("best.min(value.powf(1.0 / j as f64))"), vec![(1, "powf".to_string())]);
    // through the one library, an exactly rounded function, a name that only contains one, a comment, a test
    assert!(calls("libm::exp(x) + x.sqrt() + f64::floor(x) + x.expand() + explain.exp").is_empty());
    assert!(calls(&kernel_part("let a = 1.0; // x.exp()\n#[cfg(test)]\nmod tests { fn f(x: f64) -> f64 { x.exp() } }")).is_empty());
}

#[test]
fn no_math_function_left_to_the_platform() {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    // every file of the library, and the program that runs models; the other programs measure or test
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&source).unwrap().map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "rs")).collect();
    files.push(source.join("bin").join("peslite-kernel.rs"));
    files.sort();
    assert!(files.len() > 10, "the sources are where they were: {}", source.display());
    let mut found = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        for (line, name) in calls(&kernel_part(&text)) {
            found.push(format!("{}:{line}: {name}", path.file_name().unwrap().to_string_lossy()));
        }
    }
    assert!(found.is_empty(), "math functions of the standard library, which may differ between platforms (use `libm`):\n{}", found.join("\n"));
}
