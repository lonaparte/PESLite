//! Gives the kernel a build mark: a hash of its sources. A prepared model carries the mark of the
//! kernel that prepared it and is only used by a kernel with the same mark.
use std::io::Read;

fn main() {
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    // (beside this script; one up for the package that builds part of them from its own directory)
    let root = ["src", "../src"].into_iter().find(|root| std::path::Path::new(root).is_dir()).unwrap();
    let mut pending = vec![std::path::PathBuf::from(root)];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() { pending.push(path); } else if path.extension().map(|e| e == "rs").unwrap_or(false) { files.push(path); }
        }
    }
    files.sort();
    // the command-line programs do not change what a prepared model means
    files.retain(|path| !path.components().any(|part| part.as_os_str() == "bin"));
    let mut hash: u64 = 0xcbf29ce484222325;
    for path in &files {
        let mut text = Vec::new();
        std::fs::File::open(path).unwrap().read_to_end(&mut text).unwrap();
        for byte in path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/").bytes().chain(text.into_iter()) {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=PESK_BUILD={hash:016x}");
    println!("cargo:rerun-if-changed={root}");
    // The switch-schedule routine in C++ (`cgen::SCHEDULE`): one file, which the exporter prints too. In PESLite it is
    // the package's (src/peslite/assembly, beside the exporter), in the lab beside the routine in Rust.
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let schedule = ["../src/peslite/assembly/switch_schedule.cpp", "src/schedule.cpp", "../src/schedule.cpp"]
        .into_iter().map(|path| manifest.join(path)).find(|path| path.is_file());
    if let Some(path) = schedule {
        println!("cargo:rustc-env=PESK_SWITCH_SCHEDULE={}", path.display());
        println!("cargo:rerun-if-changed={}", path.display());
    }
}
