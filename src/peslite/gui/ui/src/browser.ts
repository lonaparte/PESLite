/**
 * The host of the static web edition: PESLite runs in Web Workers of this page.
 *
 * A host worker answers the frontend's requests with the desktop GUI's own Python host and
 * keeps the workspace and the page's choices in the site's IndexedDB database. Runs go to a run
 * worker, which starts each run from an empty workspace, as the desktop GUI starts a new
 * command-line process; a project with Python addons gets a new worker for every run. The worker
 * starts on the first run and can be reused by later runs. Nothing is uploaded: the page only
 * downloads its own files.
 */
import { channel } from './channel.ts';
import type { JsonObject, RunStatus } from './transport';

export type Engine = 'auto' | 'wasm' | 'python';
/** How a run of this host may go; run.start takes the choice as `engine`. */
export const ENGINES: { id: Engine; label: string }[] = [
  { id: 'auto', label: 'Auto' },
  { id: 'wasm', label: 'C++ → WebAssembly' },
  { id: 'python', label: 'Python' },
];
export const ENGINE_HINT = 'Auto compiles a plain simulation file to WebAssembly (kept in this ' +
  'browser) and uses Python for everything else';
export type Progress = { stage: string; detail: string; done?: number; total?: number };
type Prepared = {
  argv: string[]; exportable: boolean; path: string; include: string[]; fresh: boolean;
  results: string | null;
};
type Snapshot = { files: Record<string, string>; outputs: string[] };

// The site builder names the directory of this build's workers.
const runtimeDirectory = document.querySelector<HTMLMetaElement>(
  'meta[name="peslite-runtime"]')?.content ?? 'app/';
const script = (name: string) => new URL(runtimeDirectory + name, document.baseURI);

const engineOf = (value: unknown): Engine =>
  value === 'wasm' || value === 'python' ? value : 'auto';

function transferables(value: unknown): Transferable[] {
  const found: Transferable[] = [];
  const visit = (item: unknown) => {
    if (item instanceof Uint8Array) found.push(item.buffer);
    else if (item && typeof item === 'object') Object.values(item).forEach(visit);
  };
  visit(value);
  return found;
}

export class BrowserRuntime {
  private host = new Worker(script('host-worker.mjs'), { type: 'module' });
  private requests = channel(request => this.host.postMessage(request, transferables(request.params)));
  private progressListeners = new Set<(progress: Progress | null) => void>();
  private spare: { worker: Worker; engine: Engine } | null = null;
  private current: Worker | null = null;
  // Whether the running worker may serve the next run (no project addons were imported).
  private reusable: Engine | null = null;
  private status: RunStatus = { running: false, exitCode: null, path: '', log: '', results: null };
  // Counts starts and stops: a start that waited for the host goes on only if it is the latest.
  private attempt = 0;
  private log = '';
  // The site's settings, through the host worker when it is ready.
  private logCharacters = Infinity;
  lastProgress: Progress | null = { stage: 'python', detail: 'Starting PESLite in your browser' };

  constructor() {
    this.host.onmessage = ({ data }: MessageEvent) => {
      if (data?.type === 'progress') {
        this.emit(data as Progress);
      } else if (data?.type === 'ready') {
        this.logCharacters = Number(data.logCharacters) || Infinity;
        this.emit(null);
      } else if (data?.type === 'failed') {
        this.lost(String(data.error));
      } else {
        this.requests.receive(data);
      }
    };
    this.host.onerror = (event: ErrorEvent) =>
      this.lost(event.message || 'the workspace worker failed to load');
  }

  private lost(reason: string): void {
    this.emit({ stage: 'error', detail: `PESLite could not start: ${reason}` });
    this.requests.fail(new Error(`PESLite could not start: ${reason}`));
  }

  onProgress(listener: (progress: Progress | null) => void): () => void {
    this.progressListeners.add(listener);
    listener(this.lastProgress);
    return () => this.progressListeners.delete(listener);
  }

  private emit(progress: Progress | null): void {
    // What went wrong stays in view: no later step takes its place.
    if (this.lastProgress?.stage === 'error') return;
    this.lastProgress = progress?.detail ? progress : null;
    this.progressListeners.forEach(listener => listener(this.lastProgress));
  }

  request(method: string, params: JsonObject): Promise<unknown> {
    if (method === 'run.start') return this.start(params);
    if (method === 'run.stop') return Promise.resolve(this.stop());
    if (method === 'run.status') return Promise.resolve(this.snapshot());
    return this.requests.send(method, params);
  }

  private snapshot(): RunStatus {
    return { ...this.status, log: this.log };
  }

  private append(line: string): void {
    this.log = (this.log + line + '\n').slice(-this.logCharacters);
  }

  private async start(params: JsonObject): Promise<RunStatus> {
    if (this.status.running) throw new Error('another simulation is already running');
    // Taken before the first wait: a second request meets this one.
    const attempt = ++this.attempt;
    this.log = '';
    this.status = { running: true, exitCode: null, path: String(params.path ?? ''), log: '', results: null };
    let prepared: Prepared;
    let snapshot: Snapshot;
    try {
      prepared = await this.requests.send<Prepared>('run.prepare', params);
      snapshot = await this.requests.send<Snapshot>('workspace.snapshot', { include: prepared.include });
    } catch (error) {
      if (attempt === this.attempt) this.status = { ...this.status, running: false };
      throw error;
    }
    if (attempt !== this.attempt) return this.snapshot();  // stopped meanwhile
    const engine = engineOf(params.engine);
    if (this.spare && this.spare.engine !== engine) {
      this.spare.worker.terminate();
      this.spare = null;
    }
    const worker = this.spare?.worker ?? new Worker(script('run-worker.mjs'), { type: 'module' });
    this.spare = null;
    this.current = worker;
    this.reusable = prepared.fresh ? null : engine;
    this.status = { ...this.status, path: prepared.path, results: prepared.results };
    // A run completes only after the workspace has acknowledged its last result batch.
    let pending = Promise.resolve();
    worker.onmessage = ({ data }: MessageEvent) => {
      pending = pending.then(() => this.receive(worker, data)).catch(error => {
        if (worker !== this.current) return;
        this.append(`error: ${data.type === 'output' ? 'results could not be written: ' : ''}${error.message}`);
        this.finish(worker, 1);
      });
    };
    worker.onerror = (event: ErrorEvent) => {
      event.preventDefault();
      this.append(`error: ${event.message || 'the run worker stopped unexpectedly'}`);
      this.finish(worker, 1);
    };
    worker.postMessage({
      type: 'run', argv: prepared.argv, path: prepared.path, files: snapshot.files,
      outputs: snapshot.outputs, engine, exportable: prepared.exportable,
    });
    return this.snapshot();
  }

  private async receive(worker: Worker, data: any): Promise<void> {
    if (worker !== this.current) return;
    if (data?.type === 'log') this.append(String(data.text));
    else if (data?.type === 'progress') this.emit(data as Progress);
    else if (data?.type === 'ready') this.emit(null);
    else if (data?.type === 'export') {
      // The workspace already has Python. Send its reply straight to the run worker.
      this.host.postMessage({method: 'run.export', params: {path: data.path}, port: data.port}, [data.port]);
    } else if (data?.type === 'output') {
      // Results arrive as the run writes them, as on the desktop, where they grow on disk.
      await this.requests.send('output.write', { appends: data.appends, deleted: data.deleted });
    } else if (data?.type === 'failed') {
      this.append(`error: Python could not start: ${data.error}`);
      this.finish(worker, 1);
    } else if (data?.type === 'done') {
      let exitCode = data.exitCode;
      if (data.finish) {
        // The workspace host reports a compiled run from its summary, as the command line does.
        const report = await this.requests.send<{ exitCode: number; log: string }>('run.finish', data.finish);
        if (worker !== this.current) return;
        this.append(report.log.trimEnd());
        exitCode = report.exitCode;
      }
      this.finish(worker, typeof exitCode === 'number' ? exitCode : 1, this.reusable);
    }
  }

  private finish(worker: Worker, exitCode: number, keep: Engine | null = null): void {
    if (worker !== this.current) return;
    this.current = null;
    if (keep && !this.spare) {
      worker.onmessage = worker.onerror = null;
      this.spare = {worker, engine: keep};
    } else {
      worker.terminate();
    }
    this.status = { ...this.status, running: false, exitCode };
    this.emit(null);
    // However the run ended, what it wrote stays in this browser.
    void this.requests.send('workspace.keep').catch(() => {});
  }

  private stop(): RunStatus | { stopping: boolean } {
    if (!this.status.running) return this.snapshot();
    this.attempt++;
    this.append('Stopped. The results written so far are kept.');
    if (this.current) this.finish(this.current, -15);
    else this.status = { ...this.status, running: false, exitCode: -15 };
    return { stopping: true };
  }
}

let runtime: BrowserRuntime | null = null;
export function browserRuntime(): BrowserRuntime {
  runtime ??= new BrowserRuntime();
  return runtime;
}
