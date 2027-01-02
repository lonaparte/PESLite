// A model through the browser's kernel under Node, for tests/test_kernel_runtime.py:
//   node kernel_node_run.mjs KERNEL.wasm MODEL OUT_DIR interpreter|generated [VALUES.json]
// (VALUES: { name: number } for the model's open parameters)
// writes OUT_DIR/<record>.f64 (raw doubles), as the native kernel's `run --out` does.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { open } from "../src/peslite/gui/web/kernel/kernel.mjs";

const [wasm, model, out, engine, values] = process.argv.slice(2);
const k = await open(readFileSync(wasm));
await k.prepare(readFileSync(model), { vectorize: true, values: values ? JSON.parse(readFileSync(values, "utf8")) : undefined });
k.engine = engine === "generated" ? 1 : 0;
await k.run();
mkdirSync(out, { recursive: true });
for (const [name, table] of Object.entries(k.tables())) {
  writeFileSync(join(out, name + ".f64"), new Uint8Array(table.data.buffer, table.data.byteOffset, table.data.byteLength));
}
