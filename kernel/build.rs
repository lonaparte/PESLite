//! Gives the kernel a build mark: a hash of its sources. A prepared model carries the mark of the
//! kernel that prepared it and is only used by a kernel with the same mark.
use std::io::Read;

fn main() {
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    let mut pending = vec![std::path::PathBuf::from("src")];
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
        for byte in path.to_string_lossy().replace('\\', "/").bytes().chain(text.into_iter()) {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=PESK_BUILD={hash:016x}");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
}
