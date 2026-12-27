// Compile one C++ translation unit to a WASI module with Clang built as WebAssembly.

/** Run `clang++ ...flags program.cpp -o program.wasm` with @yowasp/clang; the module's bytes. */
export async function compileProgram(clang, source, flags) {
  const decoder = new TextDecoder();
  let messages = "";
  try {
    const files = await clang.runClang(
      ["clang++", ...flags, "program.cpp", "-o", "program.wasm"],
      { "program.cpp": source },
      { stderr: (bytes) => { if (bytes) messages += decoder.decode(bytes, { stream: true }); } },
    );
    if (!(files["program.wasm"] instanceof Uint8Array)) throw new Error("clang wrote no program");
    return files["program.wasm"];
  } catch (error) {
    throw new Error(`C++ compilation failed: ${messages.trim() || error.message}`);
  }
}
