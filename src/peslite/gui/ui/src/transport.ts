/**
 * The shared frontend knows about messages, never HTTP or VS Code file APIs. This module is the
 * one place that knows which host serves the page; the frontend follows `features`, what the
 * host offers, and never asks which host it is.
 */
import { browserRuntime, ENGINE_HINT, ENGINES } from './browser';
import { channel, HostError } from './channel';
import type { Engine, Progress } from './browser';
export type { Engine, Progress } from './browser';
export type Operation =
  | 'tree' | 'file.read' | 'preview' | 'csv.read' | 'summary.read' | 'json.read'
  | 'debug.inspect'
  | 'preview.layout.load' | 'preview.layout.save' | 'preview.layout.clear'
  | 'run.command' | 'run.start' | 'run.stop' | 'run.status'
  | 'file.bytes' | 'file.zip'
  | 'workspace.active' | 'workspace.remember' | 'editor.reveal';

export type JsonObject = Record<string, unknown>;
export type ChangeEvent = { type: 'file.changed'; path: string; text: string };
export type TreeEntry = { path: string; name: string; directory: boolean };
export type TextFile = { path: string; text: string; version?: string };
export type PreviewResponse = {
  format: 'native' | 'legacy';
  model: import('../../preview/types.js').PESModel | null;
  diagnostics: import('../../preview/types.js').Diagnostic[];
  source?: string;
  /** Native text drawn for a .cir netlist; its diagnostics are reported on the netlist lines. */
  nativeSource?: string | null;
};
export type CsvResponse = {
  columns: string[]; rows: (number | string | null)[][];
  nextOffset: number; nextByteOffset: number; eof: boolean;
  /** Tells a later read from nextByteOffset whether the file is still the one read here. */
  mark?: string;
};
export type RunStatus = {
  running: boolean; exitCode: number | null; path: string; log: string;
  /** The directory of a simulation file's results, for a run of one. */
  results?: string | null;
};
export type DebugOperation = {
  kind: 'connect' | 'disconnect' | 'set'; source: string; target: string;
  path: string; value: unknown; scope?: string;
};
export type DebugPreview = {
  modelPath: string; modelText: string; preview: PreviewResponse;
  operations: DebugOperation[]; sources: string[]; probes: Record<string, string>;
  analyses: string[]; checks: string[]; watch: string[];
};
export type DebugFinding = {
  id: string; severity: string; subject: string; message: string;
  first_t?: number | null; since_t?: number | null;
};
export type DebugReport = {
  schema: 'peslite.debug/v1'; status: string;
  model: { path: string; sha256: string };
  findings: DebugFinding[];
  assessment: { verdict?: string; primary?: string | null } | null;
};

interface VSCodeAPI { postMessage(message: unknown): void }
declare const acquireVsCodeApi: undefined | (() => VSCodeAPI);
const vscode = typeof acquireVsCodeApi === 'function' ? acquireVsCodeApi() : null;
const extension = channel(message => vscode?.postMessage(message));
const listeners = new Set<(event: ChangeEvent) => void>();
const token = document.querySelector<HTMLMetaElement>('meta[name="peslite-token"]')?.content ?? '';
// The static web edition runs PESLite in this page's workers.
const runtime = !vscode &&
  document.querySelector<HTMLMetaElement>('meta[name="peslite-host"]')?.content === 'browser'
  ? browserRuntime() : null;

/** What the host serving this page offers. */
export const features: {
  files: 'page' | 'host';
  pageWorkspace: boolean;
  /** Ways a run may go, passed to run.start as `engine`; none where a run has one way. */
  engines: { id: Engine; label: string }[];
  engineHint: string;
  /** Downloads and compiles in progress; the listener gets null when there are none. */
  onProgress(listener: (progress: Progress | null) => void): () => void;
} = {
  files: vscode ? 'host' : 'page',
  pageWorkspace: !!runtime,
  engines: runtime ? ENGINES : [],
  engineHint: runtime ? ENGINE_HINT : '',
  onProgress: listener => runtime ? runtime.onProgress(listener) : () => {},
};

window.addEventListener('message', (event: MessageEvent) => {
  if (!vscode || typeof event.data !== 'object' || event.data === null) return;
  const message = event.data;
  if (message.type === 'file.changed' && typeof message.path === 'string') {
    listeners.forEach(listener => listener(message as ChangeEvent));
  } else if (typeof message.id === 'number') {
    extension.receive(message);
  }
});

export function subscribe(listener: (event: ChangeEvent) => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function request<T>(method: Operation, params: JsonObject = {}): Promise<T> {
  if (runtime) return runtime.request(method, params) as Promise<T>;
  if (vscode) return extension.send<T>(method, params);
  return fetch('/api', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-PESLite-Token': token },
    body: JSON.stringify({ method, params }),
    cache: 'no-store',
  }).then(async response => {
    const data: { ok: boolean; result?: T; error?: string } = await response.json();
    if (!data.ok) throw new HostError(data.error || 'Request failed', response.status);
    return data.result as T;
  });
}

export function closePreviewSession(): void {
  if (vscode || runtime) return;
  void fetch('/api', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-PESLite-Token': token },
    body: JSON.stringify({ method: 'preview.layout.clear', params: {} }),
    cache: 'no-store', keepalive: true,
  });
}
