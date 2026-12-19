import { useCallback, useEffect, useRef, useState } from 'react';
import { createPESPreview, emptyLayout, parsePES } from '../../preview/index.js';
import type {
  GraphEdge, GraphNode, PESModel, PreviewLayout, SourceLocation,
} from '../../preview/types.js';
import { closePreviewSession, request, subscribe, inVSCode } from './transport';
import type {
  CsvResponse, DebugOperation, DebugPreview, DebugReport, PreviewResponse, RunStatus, TextFile,
  TreeEntry,
} from './transport';
import { Waveform } from './Waveform';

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
function FileTree({ directory, current, onOpen, stamp }: {
  directory: string; current: string; onOpen: (path: string) => void; stamp: number;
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
      <button className={'tree-entry ' + (entry.path === current ? 'active' : '')}
        onClick={() => entry.directory ? setExpanded(old => old.includes(entry.path)
          ? old.filter(item => item !== entry.path) : [...old, entry.path]) : onOpen(entry.path)}>
        <span aria-hidden="true">{entry.directory ? expanded.includes(entry.path) ? '▾' : '▸' : '◇'}</span>
        {entry.name}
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
  onSelect: (node: GraphNode | GraphEdge, view: string, kind: 'node' | 'edge') => void;
  onSource: (location: SourceLocation) => void;
}) {
  const container = useRef<HTMLDivElement>(null);
  const preview = useRef<ReturnType<typeof createPESPreview> | null>(null);
  const callback = useRef({ onLayout, onSelect, onSource });
  callback.current = { onLayout, onSelect, onSource };
  useEffect(() => {
    if (!container.current) return;
    preview.current = createPESPreview(container.current, {
      onNodeSelect: (node, view) => callback.current?.onSelect(node, view, 'node'),
      onEdgeSelect: (edge, view) => callback.current?.onSelect(edge, view, 'edge'),
      onSourceSelect: loc => callback.current?.onSource(loc),
      onLayoutChange: value => callback.current?.onLayout(value),
    });
    return () => { preview.current?.destroy(); preview.current = null; };
  }, []);
  useEffect(() => { preview.current?.setLayout(layout); }, [layout]);
  useEffect(() => {
    if (!preview.current || !response) return;
    if (response.format === 'legacy') {
      if (response.model) preview.current.updateModel(response.model);
      else preview.current.updateModel({
        views: [], globals: [], timeline: [], events: [], defaultView: 'circuit',
        diagnostics: response.diagnostics,
      });
    } else {
      const parsed = parsePES(text);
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

type Selection = { name: string; id: string; view: string; kind: 'node' | 'edge' };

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
  const [stamp, setStamp] = useState(0);
  const [run, setRun] = useState<RunStatus | null>(null);
  const pendingRun = useRef(false);
  const [stride, setStride] = useState(1);
  const [showOutput, setShowOutput] = useState(false);
  const [trustAddons, setTrustAddons] = useState(false);
  const [skipDebugEvents, setSkipDebugEvents] = useState(false);
  const [loopOptions, setLoopOptions] = useState({
    stage: '', at: '', period: '', step: '', periods: '', overshoot: '', settlingBand: '',
  });
  const activePath = useRef(path);
  activePath.current = path;
  const kind = path.toLowerCase().endsWith('.csv') ? 'csv'
    : path.toLowerCase().endsWith('summary.json') ? 'summary'
    : path.toLowerCase().endsWith('.json') ? 'json'
    : path.toLowerCase().endsWith('.pes') ? 'pes'
    : path.toLowerCase().endsWith('.pesdbg') ? 'debug' : 'text';
  const isPes = !!path && kind === 'pes';
  const isDebug = !!path && kind === 'debug';
  const report = debugReport(jsonDocument);

  const open = useCallback(async (name: string) => {
    try {
      setError('');
      const selectedPath = name || (await request<{ path: string }>('workspace.active')).path;
      if (!selectedPath) return;
      setPath(selectedPath); setSelected(null); setPreview(null);
      setDebugPreview(null);
      setShowOutput(false); setComparison(null);
      if (selectedPath.endsWith('.csv')) {
        setCsv(await request<CsvResponse>('csv.read', {
          path: selectedPath, offset: 0, stride: 1, limit: 1200,
        }));
        setStride(1); setSummary(null); setJsonDocument(null); setFile(null); setText('');
        setLayout(emptyLayout());
      } else if (selectedPath.endsWith('summary.json')) {
        setSummary(await request<{ summary: unknown; simulationFile: string | null }>(
          'summary.read', { path: selectedPath }));
        setCsv(null); setJsonDocument(null); setFile(null); setText('');
        setLayout(emptyLayout());
      } else if (selectedPath.endsWith('.json')) {
        const result = await request<{ document: unknown }>('json.read', { path: selectedPath });
        setJsonDocument(result.document);
        setCsv(null); setSummary(null); setFile(null); setText('');
        setLayout(emptyLayout());
      } else {
        const [content, saved] = await Promise.all([
          request<TextFile>('file.read', { path: selectedPath }),
          selectedPath.toLowerCase().endsWith('.pes')
            ? request<{ layout: PreviewLayout }>('preview.layout.load', { path: selectedPath })
            : Promise.resolve({ layout: emptyLayout() }),
        ]);
        setFile(content); setText(content.text);
        setLayout(saved.layout);
        setCsv(null); setSummary(null); setJsonDocument(null);
      }
    } catch (problem) { setError(message(problem)); }
  }, []);

  useEffect(() => {
    if (inVSCode) void open('');
    return subscribe(event => {
      if (event.path === activePath.current) {
        setText(event.text);
      }
    });
  }, [open]);

  useEffect(() => {
    window.addEventListener('pagehide', closePreviewSession);
    return () => window.removeEventListener('pagehide', closePreviewSession);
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
    const poll = () => request<RunStatus>('run.status').then(setRun).catch(() => {});
    poll();
    const timer = setInterval(poll, 1600);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (pendingRun.current && run?.exitCode != null) setStamp(v => v + 1);
    pendingRun.current = !!run?.running;
  }, [run]);

  // Continue reading existing or growing files even when the simulator runs
  // in another process. Byte cursors avoid rescanning previously plotted rows.
  useEffect(() => {
    if (!path.toLowerCase().endsWith('.csv') || !csv || !autoRefresh) return;
    let active = true;
    const timer = setInterval(() => {
      request<CsvResponse>('csv.read', {
        path, offset: csv.nextOffset, byteOffset: csv.nextByteOffset,
        stride, limit: 1200,
      }).then(next => {
        if (!active) return;
        setCsv(current => current && current.nextByteOffset === csv.nextByteOffset &&
          current.nextOffset === csv.nextOffset &&
          (next.rows.length || next.nextByteOffset !== current.nextByteOffset)
          ? { ...next, rows: [...current.rows, ...next.rows].slice(-8000) } : current);
      }).catch(() => {});
    }, 1500);
    return () => { active = false; clearInterval(timer); };
  }, [path, csv?.nextByteOffset, csv?.nextOffset, stride, autoRefresh]);

  useEffect(() => {
    if (!comparison || !autoRefresh) return;
    let active = true;
    const timer = setInterval(() => {
      const previous = comparison;
      request<CsvResponse>('csv.read', {
        path: previous.path, offset: previous.data.nextOffset,
        byteOffset: previous.data.nextByteOffset, stride, limit: 1200,
      }).then(next => {
        if (!active) return;
        setComparison(current => current && current.path === previous.path &&
          current.data.nextByteOffset === previous.data.nextByteOffset &&
          (next.rows.length || next.nextByteOffset !== current.data.nextByteOffset)
          ? { path: current.path,
              data: { ...next, rows: [...current.data.rows, ...next.rows].slice(-8000) } }
          : current);
      }).catch(() => {});
    }, 1500);
    return () => { active = false; clearInterval(timer); };
  }, [comparison?.path, comparison?.data.nextByteOffset, comparison?.data.nextOffset,
      autoRefresh, stride]);

  async function loadCsv(more: boolean, nextStride = stride) {
    try {
      const response = await request<CsvResponse>('csv.read', {
        path, offset: more ? csv?.nextOffset || 0 : 0,
        byteOffset: more ? csv?.nextByteOffset : undefined,
        stride: nextStride, limit: 1200,
      });
      setCsv(more && csv ? { ...response, rows: [...csv.rows, ...response.rows].slice(-8000) }
        : response);
      setStride(nextStride);
      if (comparison) {
        const other = await request<CsvResponse>('csv.read', {
          path: comparison.path, offset: 0, limit: 1200, stride: nextStride,
        });
        setComparison({ path: comparison.path, data: other });
      }
    } catch (problem) { setError(message(problem)); }
  }

  async function compareCsv() {
    if (!csv) return;
    const candidate = window.prompt('CSV file to compare (workspace-relative path)',
      path.replace(/[^/]*$/, 'plant.csv'));
    if (!candidate) return;
    try {
      const other = await request<CsvResponse>('csv.read', {
        path: candidate, offset: 0, stride, limit: 1200,
      });
      setComparison({ path: candidate, data: other });
      setError('');
    } catch (problem) { setError(message(problem)); }
  }

  async function startRun(params: Record<string, unknown>) {
    const start = async (trusted: boolean) => {
      const status = await request<RunStatus>('run.start', { ...params, trustAddons: trusted });
      pendingRun.current = true;
      setRun(status);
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

  async function reveal(location: SourceLocation, sourcePath = path) {
    if (inVSCode) {
      try { await request('editor.reveal', { path: sourcePath, line: location.line, column: location.column }); }
      catch (problem) { setError(message(problem)); }
    }
  }

  return <div className="app">
    <header className="top-bar">
      <div className="identity"><span className="logo">P</span><strong>PESLite</strong><span>Workspace</span></div>
      <div className="header-actions">
        {(isPes || isDebug) && <><button title="Load project-local Python addons only after explicit trust"
          onClick={() => { if (window.confirm('Allow this workspace to execute local PESaddons Python code during preview and simulation?')) setTrustAddons(true); }}
          disabled={trustAddons}>{trustAddons ? 'Addons trusted' : 'Trust addons'}</button>
          <button onClick={execute} disabled={!!run?.running}>▶ Run</button>
          <button disabled={!run?.running} onClick={() =>
            request('run.stop').then(() => setShowOutput(true)).catch(problem => setError(message(problem)))}>■ Stop</button></>}
      </div>
    </header>
    <div className="workspace-body">
      {!inVSCode && <aside className="sidebar">
        <div className="sidebar-title"><strong>FILES</strong>
          <button onClick={() => setStamp(v => v + 1)} title="Refresh">↻</button></div>
        <FileTree directory="" current={path} onOpen={value => void open(value)} stamp={stamp} />
      </aside>}
      <main className="content">
        <div className="document-bar">
          <strong>{path || (inVSCode ? 'Select a .pes document in the editor' : 'Select a file')}</strong>
        </div>
        {error && <div className="error-bar" role="alert">{error}
          <button onClick={() => setError('')}>Dismiss</button></div>}
        {(isPes || isDebug) && file && <>
          <div className="editor-layout only-diagram">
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
              }} onSelect={(entity, view, selectedKind) => setSelected({
                name: selectedKind === 'node' ? (entity as GraphNode).name : entity.id,
                id: entity.id, view, kind: selectedKind,
              })}
              onSource={location => void reveal(location, debugPreview?.modelPath || path)} />
          </div>
          {isDebug && debugPreview && <section className="inspector">
            <div className="section-header"><h3>Debug overlay · {debugPreview.modelPath}</h3></div>
            <p className="hint">{debugPreview.operations.length} operations · {debugPreview.sources.length} sources · {Object.keys(debugPreview.probes).length} probes · {debugPreview.analyses.length} analyses · {debugPreview.checks.length} checks</p>
          </section>}
          {selected && <section className="inspector">
            <div className="section-header"><h3>{selected.name} · {selected.kind}</h3>
              <button onClick={() => setSelected(null)}>Close</button></div>
          </section>}
        </>}
        {!!path && kind === 'text' && file && !inVSCode && <section className="source-pane">
          <h3>File</h3>
          <pre>{text}</pre>
        </section>}
        {!!path && kind === 'csv' && csv && <section className="results">
          <div className="result-controls"><strong>{path}</strong>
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
        {!path && <div className="welcome"><h2>File-backed simulation workspace</h2>
          <p>Select a .pes file to inspect its circuit and run it. CSV and JSON results can be opened without rerunning.</p></div>}
        {run && (run.running || run.log || showOutput) && <section className="run-output">
          <div className="section-header"><h3>CLI · {run.running ? 'running' : `exit ${run.exitCode ?? '—'}`}</h3>
            <button onClick={() => setShowOutput(!showOutput)}>{showOutput ? 'Hide' : 'Show'}</button></div>
          {showOutput && <pre>{run.log || 'Starting PESLite...'}</pre>}
        </section>}
      </main>
    </div>
  </div>;
}
