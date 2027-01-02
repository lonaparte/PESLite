import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { connectionLabel, createPESPreview, emptyLayout, parsePES } from '../../preview/index.js';
import type {
  GraphEdge, GraphNode, PESModel, PreviewLayout, SourceLocation,
} from '../../preview/types.js';
import { closePreviewSession, features, request, subscribe } from './transport';
import type { Engine, Progress } from './transport';
import type {
  CsvResponse, DebugOperation, DebugPreview, DebugReport, PreviewResponse, RunStatus, TextFile,
  TreeEntry,
} from './transport';
import { Waveform } from './Waveform';
import { WaveformWorkspace } from './WaveformWorkspace';
import logo from './assets/logo-horizontal-shizhu-transparent.svg';
import darkLogo from './assets/logo-horizontal-lihua-transparent.svg';

const simulationFile = /\.(pes|cir)$/i;

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
function optionalNumber(value: string): number | undefined {
  return value.trim() ? Number(value) : undefined;
}
function debugReport(document: unknown): DebugReport | null {
  if (typeof document !== 'object' || document === null) return null;
  const candidate = document as Partial<DebugReport>;
  if (candidate.schema !== 'peslite.debug/v1' || !Array.isArray(candidate.findings)) return null;
  return document as DebugReport;
}
/** Save base64 data, as hosts send file contents, as a download. */
async function saveBytes(name: string, data: string, type = 'application/octet-stream'): Promise<void> {
  // The browser decodes the data off this thread.
  const url = URL.createObjectURL(await (await fetch(`data:${type};base64,${data}`)).blob());
  const link = document.createElement('a');
  link.href = url; link.download = name;
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
/** Rows of a CSV: from its start, or those after `data`, which a read before returned. */
async function readCsv(path: string, stride: number, data?: CsvResponse): Promise<CsvResponse> {
  const next = await request<CsvResponse>('csv.read', {
    path, stride, limit: 1200, offset: data?.nextOffset ?? 0,
    byteOffset: data?.nextByteOffset, mark: data?.mark,
  });
  return data ? { ...next, rows: [...data.rows, ...next.rows].slice(-8000) } : next;
}
/** The rows a followed CSV gained, or, after a new run started it over, the CSV from the start. */
async function follow(path: string, data: CsvResponse, stride: number): Promise<CsvResponse> {
  try {
    const next = await readCsv(path, stride, data);
    return next.nextByteOffset !== data.nextByteOffset ? next : data;
  } catch {
    return readCsv(path, stride).catch(() => data);
  }
}
function megabytes(bytes: number): string {
  return (bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0);
}

/** Downloads and compiles the host reports, such as the web edition's first visit. */
function ProgressStrip() {
  const [progress, setProgress] = useState<Progress | null>(null);
  useEffect(() => features.onProgress(setProgress), []);
  if (!progress?.detail) return null;
  const share = progress.total ? Math.min(1, (progress.done || 0) / progress.total) : null;
  const failed = progress.stage === 'error';
  return <div className={'progress-strip' + (failed ? ' failed' : '')} role={failed ? 'alert' : 'status'}>
    <span>{progress.stage === 'download' ? `Downloading ${progress.detail}` : progress.detail}
      {share !== null && ` · ${megabytes(progress.done || 0)} / ${megabytes(progress.total!)} MB`}</span>
    {share !== null && <span className="meter"><span style={{ width: `${share * 100}%` }} /></span>}
  </div>;
}

function FileTree({ directory, current, onOpen, stamp }: {
  directory: string; current: string; onOpen: (path: string) => void;
  stamp: number;
}) {
  const [entries, setEntries] = useState<TreeEntry[]>([]);
  const [expanded, setExpanded] = useState<string[]>([]);
  useEffect(() => {
    let mounted = true;
    request<{ files: TreeEntry[] }>('tree', { path: directory })
      .then(data => { if (mounted) setEntries(data.files); })
      .catch(() => { if (mounted) setEntries([]); });
    return () => { mounted = false; };
  }, [directory, stamp]);
  return <div className="tree-list">
    {entries.map(entry => <div key={entry.path}>
      <button title={entry.name} className={'tree-entry ' + (entry.path === current ? 'active' : '')}
        aria-expanded={entry.directory ? expanded.includes(entry.path) : undefined}
        onClick={() => entry.directory ? setExpanded(old => old.includes(entry.path)
          ? old.filter(item => item !== entry.path) : [...old, entry.path]) : onOpen(entry.path)}>
        <span aria-hidden="true">{entry.directory ? expanded.includes(entry.path) ? '▾' : '▸' : '◇'}</span>
        <span>{entry.name}</span>
      </button>
      {entry.directory && expanded.includes(entry.path) &&
        <FileTree directory={entry.path} current={current} onOpen={onOpen} stamp={stamp} />}
    </div>)}
  </div>;
}

function GraphPane({ text, path, response, operations, layout, onLayout, onSelect, onSource }: {
  text: string; path: string; response: PreviewResponse | null;
  operations?: DebugOperation[];
  layout: PreviewLayout; onLayout: (layout: PreviewLayout) => void;
  onSelect: (selection: Selection) => void;
  onSource: (location: SourceLocation) => void;
}) {
  const container = useRef<HTMLDivElement>(null);
  const preview = useRef<ReturnType<typeof createPESPreview> | null>(null);
  const callback = useRef({ onLayout, onSelect, onSource });
  callback.current = { onLayout, onSelect, onSource };
  useEffect(() => {
    if (!container.current) return;
    preview.current = createPESPreview(container.current, {
      onNodeSelect: (node, view) => callback.current?.onSelect({ entity: node, view }),
      onEdgeSelect: (edge, view) => callback.current?.onSelect({ entity: edge, view }),
      onSourceSelect: loc => callback.current?.onSource(loc),
      onLayoutChange: value => callback.current?.onLayout(value),
    });
    return () => { preview.current?.destroy(); preview.current = null; };
  }, []);
  useEffect(() => { preview.current?.setLayout(layout); }, [layout]);
  useEffect(() => {
    if (!preview.current || !response) return;
    if (response.format === 'legacy' || response.nativeSource === null) {
      if (response.model) preview.current.updateModel(response.model);
      else preview.current.updateModel({
        views: [], globals: [], timeline: [], events: [], defaultView: 'circuit',
        diagnostics: response.diagnostics,
      });
    } else {
      const parsed = parsePES(response.nativeSource ?? text);
      const model = operations?.length ? debugModel(parsed, operations) : parsed;
      const host = response.source === text ? response.diagnostics : [];
      const lines = new Set(model.diagnostics.map(item => item.range.start.line));
      preview.current.updateModel({
        ...model,
        diagnostics: [...model.diagnostics, ...host.filter(item => !lines.has(item.range.start.line))],
      });
    }
  }, [text, path, response, operations]);
  return <div className="graph-container" ref={container} />;
}

function debugModel(model: PESModel, operations: DebugOperation[]): PESModel {
  const views = model.views.map(view => ({ ...view, nodes: view.nodes.map(node => ({ ...node })),
    edges: view.edges.map(edge => ({ ...edge })) }));
  const controlViews = views.filter(view => view.name !== 'circuit');
  const endpoint = (written: string, preferred?: string) => {
    const explicit = controlViews.filter(view => written.startsWith(view.name + '.'))
      .sort((a, b) => b.name.length - a.name.length)[0];
    const view = explicit || controlViews.find(item => item.name === preferred)
      || (controlViews.length === 1 ? controlViews[0] : undefined);
    if (!view) return null;
    const local = explicit ? written.slice(view.name.length + 1) : written;
    const [node, ...port] = local.split('.');
    return { view, node, port: port.join('.') || undefined };
  };
  const setting = (operation: DebugOperation) => {
    if (operation.scope) {
      const view = controlViews.find(item => item.name === operation.scope);
      const local = operation.path.startsWith(operation.scope + '.') ?
        operation.path.slice(operation.scope.length + 1) : operation.path;
      const [name, ...field] = local.split('.');
      const node = view?.nodes.find(item => item.id === name);
      if (node) return { node, field: field.join('.') };
    }
    const matches = views.flatMap(view => view.nodes)
      .filter(node => node.definition?.path &&
        (operation.path === node.definition.path || operation.path.startsWith(node.definition.path + '.')))
      .sort((a, b) => b.definition!.path!.length - a.definition!.path!.length);
    const node = matches[0], path = node?.definition?.path;
    return node && path ? { node, field: operation.path.slice(path.length + 1) } : null;
  };
  operations.forEach((operation, index) => {
    if (operation.kind === 'set') {
      const target = setting(operation);
      if (target?.field) target.node.notes = [...(target.node.notes || []),
        `${target.field} = ${JSON.stringify(operation.value)}`];
      return;
    }
    const target = endpoint(operation.target, operation.scope);
    const source = endpoint(operation.source, target?.view.name ?? operation.scope);
    if (!source || !target || source.view !== target.view) return;
    const view = target.view;
    if (operation.kind === 'disconnect') {
      const edge = view.edges.find(item => item.from === source.node && item.to === target.node
        && item.fromPort === source.port && item.toPort === target.port);
      if (edge) edge.debug = 'disconnect';
      return;
    }
    if (!view.nodes.some(node => node.id === source.node)) {
      view.nodes.push({ id: source.node, name: source.node, type: 'Debug source', firstLine: 0,
        source: { start: { line: 1, column: 1 }, end: { line: 1, column: 1 } },
        ports: source.port ? [source.port] : [], notes: ['test signal of the debug plan'] });
    }
    view.edges.push({ id: `debug:${index}`, from: source.node, to: target.node,
      fromPort: source.port, toPort: target.port, directed: true, debug: 'connect', line: 1,
      source: { start: { line: 1, column: 1 }, end: { line: 1, column: 1 } } });
  });
  return { ...model, views };
}

type Selection = { entity: GraphNode | GraphEdge; view: string };

export function App() {
  const [path, setPath] = useState('');
  const [file, setFile] = useState<TextFile | null>(null);
  const [text, setText] = useState('');
  const [csv, setCsv] = useState<CsvResponse | null>(null);
  const [comparison, setComparison] = useState<{ path: string; data: CsvResponse } | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [summary, setSummary] = useState<{ summary: unknown; simulationFile: string | null } | null>(null);
  const [jsonDocument, setJsonDocument] = useState<unknown>(null);
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [debugPreview, setDebugPreview] = useState<DebugPreview | null>(null);
  const [layout, setLayout] = useState<PreviewLayout>(emptyLayout());
  const [selected, setSelected] = useState<Selection | null>(null);
  const [error, setError] = useState('');
  const [sourceLine, setLocation] = useState<(SourceLocation & { path: string }) | null>(null);
  const [stamp, setStamp] = useState(0);
  const [run, setRun] = useState<RunStatus | null>(null);
  const runningRef = useRef(false);
  runningRef.current = !!run?.running;
  const [stride, setStride] = useState(1);
  const [showOutput, setShowOutput] = useState(false);
  const [rightOpen, setRightOpen] = useState(true);
  const [rightTab, setRightTab] = useState<'waveforms' | 'properties'>('waveforms');
  const [rightWidth, setRightWidth] = useState(480);
  const [waveformTick, setWaveformTick] = useState(0);
  const bodyRef = useRef<HTMLDivElement>(null);
  const resizingRef = useRef<{ startX: number; startWidth: number } | null>(null);
  const [trustAddons, setTrustAddons] = useState(false);
  const [skipDebugEvents, setSkipDebugEvents] = useState(false);
  const [loopOptions, setLoopOptions] = useState({
    stage: '', at: '', period: '', step: '', periods: '', overshoot: '', settlingBand: '',
  });
  const [engine, setEngine] = useState<Engine>('auto');
  // On a phone the file list and the document take turns on the screen.
  const [filesOpen, setFilesOpen] = useState(true);
  const activePath = useRef(path);
  activePath.current = path;
  const kind = path.toLowerCase().endsWith('.csv') ? 'csv'
    : path.toLowerCase().endsWith('summary.json') ? 'summary'
    : path.toLowerCase().endsWith('.json') ? 'json'
    : simulationFile.test(path) ? 'pes'
    : path.toLowerCase().endsWith('.pesdbg') ? 'debug' : 'text';
  const isPes = !!path && kind === 'pes';
  const isDebug = !!path && kind === 'debug';
  const modelResultsDir = useMemo(() => {
    if (!isPes && !isDebug) return null;
    if (run?.path === path && run.results) return run.results;
    const base = path.split('/').pop() || '';
    const stem = base.replace(/\.(pes|cir|yaml|yml|pesdbg)$/i, '');
    return stem ? `output/${stem}` : null;
  }, [isPes, isDebug, path, run?.path, run?.results]);
  const report = debugReport(jsonDocument);
  const entity = selected?.entity;
  const status = run?.running ? 'Running' : run?.exitCode == null ? 'Ready'
    : run.exitCode === 0 ? 'Completed' : `Exit ${run.exitCode}`;
  const pageFiles = features.files === 'page';
  const fileRef = useRef(file);
  fileRef.current = file;

  // Counts opens: one that another overtook while it loaded is not shown.
  const opening = useRef(0);
  const open = useCallback(async (selectedPath: string) => {
    if (!selectedPath) return;
    const turn = ++opening.current;
    try {
      setError('');
      const extension = selectedPath.toLowerCase();
      let csvData = null, summaryData = null, document = null, content = null;
      let saved = emptyLayout();
      if (extension.endsWith('.csv')) {
        csvData = await readCsv(selectedPath, 1);
      } else if (extension.endsWith('summary.json')) {
        summaryData = await request<{ summary: unknown; simulationFile: string | null }>(
          'summary.read', { path: selectedPath });
      } else if (extension.endsWith('.json')) {
        document = (await request<{ document: unknown }>('json.read', { path: selectedPath })).document;
      } else {
        content = await request<TextFile>('file.read', { path: selectedPath });
        if (simulationFile.test(selectedPath)) {
          saved = (await request<{ layout: PreviewLayout }>('preview.layout.load', { path: selectedPath })).layout;
        }
      }
      if (turn !== opening.current) return;
      void request('workspace.remember', { path: selectedPath }).catch(() => {});
      setFilesOpen(false);
      setLocation(null); setPath(selectedPath); setSelected(null); setPreview(null); setDebugPreview(null);
      setShowOutput(false); setComparison(null); setStride(1);
      setCsv(csvData); setSummary(summaryData); setJsonDocument(document);
      setFile(content); setText(content?.text ?? ''); setLayout(saved);
    } catch (problem) { if (turn === opening.current) setError(message(problem)); }
  }, []);

  /** Shows what the open file holds now, including external changes. */
  const reload = useCallback(() => {
    const current = fileRef.current;
    if (!current) return;
    request<TextFile>('file.read', { path: current.path }).then(content => {
      if (fileRef.current === current && content.version !== current.version) {
        setFile(content); setText(content.text); setSelected(null);
      }
    }).catch(() => {});
  }, []);

  useEffect(() => {
    // The host names the document to show first and the engine chosen before, if it keeps them.
    void request<{ path: string; engine?: Engine }>('workspace.active').then(active => {
      if (features.engines.some(item => item.id === active.engine)) setEngine(active.engine!);
      return open(active.path);
    }).catch(problem => setError(message(problem)));
    return subscribe(event => {
      if (event.path === activePath.current) {
        setText(event.text); setSelected(null);
      }
    });
  }, [open]);

  useEffect(() => {
    // Other programs may change the open file (a folder of the user's): coming back to the page
    // shows what it holds now.
    if (!pageFiles) return;
    window.addEventListener('focus', reload);
    return () => window.removeEventListener('focus', reload);
  }, [pageFiles, reload]);

  useEffect(() => {
    window.addEventListener('pagehide', closePreviewSession);
    return () => window.removeEventListener('pagehide', closePreviewSession);
  }, []);

  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => {
      if (features.pageWorkspace && runningRef.current) {
        event.preventDefault(); event.returnValue = '';
      }
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, []);

  useEffect(() => {
    if (!isPes || !file) { setPreview(null); return; }
    let active = true;
    const timer = setTimeout(() => {
      request<PreviewResponse>('preview', { path, text, trustAddons })
        .then(result => { if (active) setPreview(result); })
        .catch(problem => { if (active) setError(message(problem)); });
    }, 260);
    return () => { active = false; clearTimeout(timer); };
  }, [isPes, file?.path, text, trustAddons]);

  useEffect(() => {
    if (!isDebug || !file) { setDebugPreview(null); return; }
    let active = true;
    const timer = setTimeout(() => {
      request<DebugPreview>('debug.inspect', { path, text, trustAddons })
        .then(result => {
          if (!active) return;
          setDebugPreview(result);
          return request<{ layout: PreviewLayout }>('preview.layout.load', {
            path: result.modelPath,
          }).then(saved => { if (active) setLayout(saved.layout); });
        })
        .catch(problem => { if (active) setError(message(problem)); });
    }, 260);
    return () => { active = false; clearTimeout(timer); };
  }, [isDebug, file?.path, text, trustAddons]);

  useEffect(() => {
    // An unchanged status keeps its object, so that only news draws the page again.
    const poll = () => request<RunStatus>('run.status').then(next => setRun(old =>
      old && JSON.stringify(old) === JSON.stringify(next) ? old : next)).catch(() => {});
    poll();
    // Follow a run closely, so that its end shows at once; otherwise look now and then.
    const timer = setInterval(poll, run?.running ? 400 : 1600);
    return () => clearInterval(timer);
  }, [run?.running]);

  useEffect(() => {
    // The file list follows a run's results as they appear, and shows them all at its end.
    setStamp(v => v + 1);
    setWaveformTick(v => v + 1);
    if (!run?.running) return;
    const timer = setInterval(() => setStamp(v => v + 1), 2000);
    return () => clearInterval(timer);
  }, [run?.running]);

  // Continue reading existing or growing files even when the simulator runs
  // in another process. Byte cursors avoid rescanning previously plotted rows.
  useEffect(() => {
    if (!path.toLowerCase().endsWith('.csv') || !csv || !autoRefresh) return;
    let active = true;
    const timer = setInterval(() => {
      void follow(path, csv, stride).then(next => {
        // Only if nothing else changed the view meanwhile.
        if (active && next !== csv) setCsv(current => current === csv ? next : current);
      });
    }, 1500);
    return () => { active = false; clearInterval(timer); };
  }, [path, csv?.nextByteOffset, csv?.nextOffset, stride, autoRefresh]);

  useEffect(() => {
    if (!comparison || !autoRefresh) return;
    let active = true;
    const timer = setInterval(() => {
      const previous = comparison;
      void follow(previous.path, previous.data, stride).then(next => {
        if (active && next !== previous.data) setComparison(current =>
          current === previous ? { path: previous.path, data: next } : current);
      });
    }, 1500);
    return () => { active = false; clearInterval(timer); };
  }, [comparison?.path, comparison?.data.nextByteOffset, comparison?.data.nextOffset,
      autoRefresh, stride]);

  async function loadCsv(more: boolean, nextStride = stride) {
    try {
      setCsv(await readCsv(path, nextStride, more && csv ? csv : undefined));
      setStride(nextStride);
      if (comparison) {
        setComparison({ path: comparison.path, data: await readCsv(comparison.path, nextStride) });
      }
    } catch (problem) { setError(message(problem)); }
  }

  async function compareCsv() {
    if (!csv) return;
    const candidate = window.prompt('CSV file to compare (workspace-relative path)',
      path.replace(/[^/]*$/, 'plant.csv'));
    if (!candidate) return;
    try {
      setComparison({ path: candidate, data: await readCsv(candidate, stride) });
      setError('');
    } catch (problem) { setError(message(problem)); }
  }

  /** Downloads a file, or with `archive` a directory as a ZIP archive of that name. */
  async function download(name: string, archive?: string) {
    try {
      const { data } = await request<{ data: string }>(archive ? 'file.zip' : 'file.bytes', { path: name });
      await saveBytes(archive ?? name.split('/').pop()!, data, archive ? 'application/zip' : undefined);
    } catch (problem) { setError(message(problem)); }
  }

  async function startRun(params: Record<string, unknown>) {
    const start = async (trusted: boolean) => {
      setRun(await request<RunStatus>('run.start', { ...params, trustAddons: trusted, engine }));
    };
    try {
      setError(''); setShowOutput(true);
      await start(trustAddons);
    } catch (problem) {
      if (message(problem).includes('explicit trust') && window.confirm(
        'PESaddons contains executable project Python. Trust this project and run it?')) {
        try { setTrustAddons(true); await start(true); }
        catch (retry) { setError(message(retry)); }
      } else setError(message(problem));
    }
  }

  async function execute() {
    if (isPes || isDebug) await startRun({ path });
  }

  function startResizeRight(event: ReactPointerEvent<HTMLDivElement>) {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    resizingRef.current = { startX: event.clientX, startWidth: rightWidth };
  }

  function moveResizeRight(event: ReactPointerEvent<HTMLDivElement>) {
    if (!resizingRef.current) return;
    const total = bodyRef.current?.clientWidth || window.innerWidth;
    const sidebarW = pageFiles ? 220 : 0;
    const maxW = Math.max(320, total - sidebarW - 340);
    const delta = resizingRef.current.startX - event.clientX;
    setRightWidth(Math.min(maxW, Math.max(260, Math.round(resizingRef.current.startWidth + delta))));
  }

  function endResizeRight(event: ReactPointerEvent<HTMLDivElement>) {
    if (!resizingRef.current) return;
    try { event.currentTarget.releasePointerCapture(event.pointerId); } catch { /* ignore */ }
    resizingRef.current = null;
  }

  function selectEntity(next: Selection) {
    setSelected(next);
    setRightOpen(true);
    setRightTab('properties');
  }

  async function reveal(location: SourceLocation, sourcePath = path) {
    if (pageFiles) {
      if (sourcePath !== path) await open(sourcePath);
      setLocation({ ...location, path: sourcePath });
    } else {
      try { await request('editor.reveal', { path: sourcePath, line: location.line, column: location.column }); }
      catch (problem) { setError(message(problem)); }
    }
  }

  return <div className="app">
    <header className="top-bar">
      <div className="identity">{pageFiles && <button className="files-toggle"
        aria-pressed={filesOpen} onClick={() => setFilesOpen(value => !value)}>☰ Files</button>}
        <picture>
          <source media="(prefers-color-scheme: dark)" srcSet={darkLogo} />
          <img className="logo" src={logo} alt="PESLite" height="25" />
        </picture></div>
      <div className="header-actions">
        {features.engines.length > 0 && <label className="engine" title={features.engineHint}>Engine
          <select value={engine} onChange={(event: { target: { value: string } }) => {
            const value = event.target.value as Engine;
            setEngine(value);
            void request('workspace.remember', { engine: value }).catch(() => {});
          }}>
            {features.engines.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select></label>}
        {(isPes || isDebug) && <button title="Load project-local Python addons only after explicit trust"
          onClick={() => { if (window.confirm('Allow this workspace to execute local PESaddons Python code during preview and simulation?')) setTrustAddons(true); }}
          disabled={trustAddons}>{trustAddons ? 'Addons trusted' : 'Trust addons'}</button>}
      </div>
    </header>
    <div className={'workspace-body' + (filesOpen ? ' files-open' : '')} ref={bodyRef}>
      {pageFiles && <aside className="sidebar">
        <div className="sidebar-title"><strong>Files</strong>
          <button onClick={() => setStamp(v => v + 1)} title="Refresh">↻</button></div>
        <FileTree directory="" current={path} onOpen={value => void open(value)}
          stamp={stamp} />
        {features.pageWorkspace && <div className="sidebar-footer">
          <button onClick={() => void download('', 'peslite-workspace.zip')}>Download workspace</button>
          <p className="hint">PESLite runs in this browser; your files and results stay here.</p>
        </div>}
      </aside>}
      <main className="content">
        <div className="document-bar">
          <h1>{path || 'File-backed simulation workspace'}</h1>
          <div className="document-actions">
            {(isPes || isDebug) && file && !rightOpen && (
              <button type="button" onClick={() => setRightOpen(true)}>Show panel</button>
            )}
            {pageFiles && !!path && <button onClick={() => void download(path)}>Download</button>}
          </div>
        </div>
        {error && <div className="error-bar" role="alert">{error}
          <button onClick={() => setError('')}>Dismiss</button></div>}
        {(isPes || isDebug) && file && <>
          <GraphPane
            path={debugPreview?.modelPath || path}
            text={debugPreview?.modelText || text}
            response={debugPreview?.preview || preview}
            operations={debugPreview?.operations}
            layout={layout} onLayout={value => {
              setLayout(value);
              request('preview.layout.save', {
                path: debugPreview?.modelPath || path, layout: value,
              })
                .catch(problem => setError(message(problem)));
            }} onSelect={selectEntity}
            onSource={location => void reveal(location, debugPreview?.modelPath || path)} />
        </>}
        {kind === 'text' && file && <section className="results"><pre>{text}</pre></section>}
        {!!path && kind === 'csv' && csv && <section className="results">
          <div className="result-controls">
            <label>Downsample <select value={stride} onChange={(event: { target: { value: string } }) => void loadCsv(false, Number(event.target.value))}>
              {[1, 10, 100, 1000].map(value => <option key={value} value={value}>1 in {value}</option>)}
            </select></label>
            <button onClick={() => void loadCsv(false)}>Refresh</button>
            <label><input type="checkbox" checked={autoRefresh}
              onChange={(event: { target: { checked: boolean } }) => setAutoRefresh(event.target.checked)} />Auto-refresh</label>
            <button disabled={csv.eof} onClick={() => void loadCsv(true)}>More rows</button>
            <button onClick={() => void compareCsv()}>Compare CSV</button>
            {comparison && <button onClick={() => setComparison(null)}>Remove comparison</button>}
          </div>
          <Waveform key={path} data={csv} comparison={comparison} />
        </section>}
        {!!path && kind === 'summary' && summary && <section className="results">
          <h3>Simulation summary</h3>
          {summary.simulationFile && <button onClick={() => void open(summary.simulationFile!)}>
            Open simulation.pes</button>}
          <pre>{JSON.stringify(summary.summary, null, 2)}</pre>
        </section>}
        {!!path && kind === 'json' && jsonDocument !== null && <section className="results">
          <div className="section-header"><h3>{report ? 'Debug report' : 'JSON document'}</h3>
            {report && <button disabled={!!run?.running} onClick={() => void startRun({
              path, action: 'loops', skipEvents: skipDebugEvents,
              loopOptions: {
                stage: loopOptions.stage.split(',').map(value => value.trim()).filter(Boolean),
                at: optionalNumber(loopOptions.at), period: optionalNumber(loopOptions.period),
                step: optionalNumber(loopOptions.step), periods: optionalNumber(loopOptions.periods),
                overshoot: optionalNumber(loopOptions.overshoot),
                settlingBand: optionalNumber(loopOptions.settlingBand),
              },
            })}>Test loops</button>}
          </div>
          {report && <>
            <p className="hint">Status: {report.status} · Assessment: {
              report.assessment?.verdict || 'not available'}</p>
            <label><input type="checkbox" checked={skipDebugEvents}
              onChange={(event: { target: { checked: boolean } }) =>
                setSkipDebugEvents(event.target.checked)} />Leave out case events after the operating point</label>
            <div className="result-controls">
              {([
                ['stage', 'Stages'], ['at', 'Time'], ['period', 'Period'], ['step', 'Step'],
                ['periods', 'Periods'], ['overshoot', 'Overshoot %'],
                ['settlingBand', 'Settling band'],
              ] as const).map(([name, label]) => <label key={name}>{label}
                <input value={loopOptions[name]} onChange={(event: { target: { value: string } }) =>
                  setLoopOptions(old => ({ ...old, [name]: event.target.value }))} />
              </label>)}
            </div>
            {report.findings.map(finding => <div className="debug-finding" key={finding.id}>
              <strong>{finding.severity} · {finding.subject}</strong>
              <span>{finding.message}</span>
              <button disabled={!!run?.running} onClick={() => void startRun({
                path, action: 'zoom', finding: finding.id,
              })}>Zoom</button>
            </div>)}
          </>}
          <pre>{JSON.stringify(jsonDocument, null, 2)}</pre>
        </section>}
        {!path && <p className="welcome">{pageFiles ? 'Select a simulation file' : 'Open a simulation file in the editor'} to inspect its circuit and run it. CSV and JSON results can be opened without rerunning.</p>}
        {run && (run.running || run.log || showOutput) && <section className="run-output">
          <div className="section-header"><h3>Simulation output</h3>
            <div className="document-actions">
              {(isPes || isDebug) && !run.running && run.exitCode === 0 && (!rightOpen || rightTab !== 'waveforms') && (
                <button type="button" onClick={() => { setRightOpen(true); setRightTab('waveforms'); }}>Waveforms</button>
              )}
              {pageFiles && !run.running && run.results && <button onClick={() =>
                void download(run.results!, `${run.results!.split('/').pop()}-results.zip`)}>
                Download results</button>}
              <button onClick={() => setShowOutput(!showOutput)}>{showOutput ? 'Hide' : 'Show'}</button>
            </div></div>
          {showOutput && <pre>{run.log || 'Starting PESLite...'}</pre>}
        </section>}
      </main>
      {(isPes || isDebug) && rightOpen && <>
        <div
          className="split-handle"
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize right panel"
          onPointerDown={startResizeRight}
          onPointerMove={moveResizeRight}
          onPointerUp={endResizeRight}
          onPointerCancel={endResizeRight}
        />
        <aside className="inspector" style={{ flexBasis: `${rightWidth}px` }}>
          <div className="inspector-header">
            <div className="inspector-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={rightTab === 'waveforms'}
                className={'inspector-tab' + (rightTab === 'waveforms' ? ' active' : '')}
                onClick={() => setRightTab('waveforms')}
              >Waveforms</button>
              <button
                type="button"
                role="tab"
                aria-selected={rightTab === 'properties'}
                className={'inspector-tab' + (rightTab === 'properties' ? ' active' : '')}
                onClick={() => setRightTab('properties')}
              >Properties{entity ? ' •' : ''}</button>
            </div>
            <button
              type="button"
              className="inspector-collapse"
              title="Collapse right panel"
              onClick={() => setRightOpen(false)}
            >⇥</button>
          </div>
          <div className="inspector-body">
            {rightTab === 'waveforms' ? (
              <WaveformWorkspace
                resultsDir={modelResultsDir}
                running={!!run?.running}
                refreshKey={waveformTick}
              />
            ) : (
              <div className="inspector-properties">
                {isDebug && debugPreview && <section>
                  <div className="section-header"><h3>Debug overlay · {debugPreview.modelPath}</h3></div>
                  <p>{debugPreview.operations.length} operations · {debugPreview.sources.length} sources · {Object.keys(debugPreview.probes).length} probes · {debugPreview.analyses.length} analyses · {debugPreview.checks.length} checks</p>
                </section>}
                <section className={entity ? 'properties' : 'properties empty'}>
                  <div className="section-header"><h3>Properties</h3>
                    {entity && <button onClick={() => { setSelected(null); setRightTab('waveforms'); }}>Close</button>}
                  </div>
                  {entity ? <>
                    <strong>{'name' in entity ? entity.name : connectionLabel(entity)}</strong>
                    <p>{'name' in entity ? entity.type || 'Component' : 'Connection'} · {selected?.view}</p>
                    {'definition' in entity && entity.definition?.parameters.length
                      ? <pre>{entity.definition.parameters.join('\n')}</pre> : null}
                  </> : <p>Select a component or connection in the diagram.</p>}
                </section>
              </div>
            )}
          </div>
          <div className="run-actions">
            {run?.running ? (
              <button className="stop-action" onClick={() =>
                request('run.stop').then(() => setShowOutput(true)).catch(problem => setError(message(problem)))}>Stop</button>
            ) : (
              <button className="primary" onClick={execute}>Run</button>
            )}
          </div>
        </aside>
      </>}
    </div>
    <footer className="status-bar">
      <span role="status">{status}{run?.path && ` · ${run.path}`}</span>
      <ProgressStrip />
      {sourceLine?.path === path && <span>Line {sourceLine.line}, column {sourceLine.column}</span>}
    </footer>
  </div>;
}
