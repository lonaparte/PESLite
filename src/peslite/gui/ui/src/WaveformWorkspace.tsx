import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent, type WheelEvent } from 'react';
import { onThemeChange } from '../../preview/index.js';
import { request, type CsvResponse, type TreeEntry } from './transport';

const numeric = (value: number | string | null): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

export type SignalEntry = {
  id: string;
  group: string;
  label: string;
  times: (number | null)[];
  values: (number | null)[];
};

type PlotDefinition = {
  id: string;
  title: string;
  signalIds: string[];
};

const PALETTE_TOKENS = ['accent', 'info', 'success', 'warning', 'error', 'text-secondary'] as const;

function parseCsvSignals(group: string, data: CsvResponse): SignalEntry[] {
  const timeIndex = data.columns.findIndex(name => /^(t|time|time_s)$/i.test(name));
  const tCol = timeIndex < 0 ? 0 : timeIndex;
  const times = data.rows.map(row => numeric(row[tCol]));
  return data.columns.flatMap((name, index) => (index === tCol ? [] : [{
    id: `${group}:${name}`,
    group,
    label: name,
    times,
    values: data.rows.map(row => numeric(row[index])),
  }]));
}

function sampleAt(signal: SignalEntry, targetTime: number): number | null {
  let bestIndex = -1;
  let bestDelta = Infinity;
  for (let i = 0; i < signal.times.length; i++) {
    const t = signal.times[i];
    if (t === null) continue;
    const d = Math.abs(t - targetTime);
    if (d < bestDelta) {
      bestDelta = d;
      bestIndex = i;
    }
  }
  return bestIndex < 0 ? null : signal.values[bestIndex];
}

function PlotCanvas({
  plot,
  active,
  signals,
  extent,
  xRange,
  hoverTime,
  onActivate,
  onClose,
  onRemoveSignal,
  onZoom,
  onResetZoom,
  onHoverTime,
}: {
  plot: PlotDefinition;
  active: boolean;
  signals: SignalEntry[];
  extent: [number, number];
  xRange: [number, number];
  hoverTime: number | null;
  onActivate: () => void;
  onClose: () => void;
  onRemoveSignal: (signalId: string) => void;
  onZoom: (next: [number, number]) => void;
  onResetZoom: () => void;
  onHoverTime: (t: number | null) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dragRef = useRef<{ x: number; domain: [number, number] } | null>(null);
  const [themeTick, setThemeTick] = useState(0);

  useEffect(() => onThemeChange(() => setThemeTick(v => v + 1)), []);

  useEffect(() => {
    const element = canvasRef.current;
    if (!element) return;
    function paint() {
      if (!element) return;
      const width = Math.max(280, element.clientWidth || 720);
      const height = 224;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      element.width = Math.floor(width * ratio);
      element.height = Math.floor(height * ratio);
      const ctx = element.getContext('2d');
      if (!ctx) return;
      ctx.scale(ratio, ratio);

      const style = getComputedStyle(element);
      const color = (name: string) => style.getPropertyValue(`--pes-${name}`).trim() || '#888';
      ctx.fillStyle = color('surface-content');
      ctx.fillRect(0, 0, width, height);

      const box = { left: 60, top: 14, right: width - 16, bottom: height - 30 };
      let lower = Infinity;
      let upper = -Infinity;
      for (const sig of signals) {
        for (let i = 0; i < sig.times.length; i++) {
          const t = sig.times[i];
          const y = sig.values[i];
          if (t !== null && y !== null && t >= xRange[0] && t <= xRange[1]) {
            if (y < lower) lower = y;
            if (y > upper) upper = y;
          }
        }
      }
      let minY = lower === Infinity ? -1 : lower;
      let maxY = upper === Infinity ? 1 : upper;
      if (minY === maxY) {
        const pad = Math.abs(minY) * 0.1 || 1;
        minY -= pad;
        maxY += pad;
      } else {
        const pad = (maxY - minY) * 0.06;
        minY -= pad;
        maxY += pad;
      }

      const tx = (t: number) => box.left + (t - xRange[0]) / (xRange[1] - xRange[0] || 1) * (box.right - box.left);
      const ty = (y: number) => box.bottom - (y - minY) / (maxY - minY) * (box.bottom - box.top);

      // Grid & axes
      ctx.strokeStyle = color('border');
      ctx.fillStyle = color('text-secondary');
      ctx.font = '11px system-ui';
      ctx.lineWidth = 1;
      ctx.textAlign = 'right';
      for (let i = 0; i <= 4; i++) {
        const y = box.top + i * (box.bottom - box.top) / 4;
        ctx.beginPath();
        ctx.moveTo(box.left, y);
        ctx.lineTo(box.right, y);
        ctx.stroke();
        ctx.fillText((maxY - i * (maxY - minY) / 4).toPrecision(4), box.left - 8, y + 4);
      }
      ctx.textAlign = 'center';
      const xTicks = width < 480 ? 3 : 5;
      for (let i = 0; i <= xTicks; i++) {
        const x = box.left + i * (box.right - box.left) / xTicks;
        ctx.fillText((xRange[0] + i * (xRange[1] - xRange[0]) / xTicks).toPrecision(4), x, height - 10);
      }

      // Traces
      ctx.save();
      ctx.beginPath();
      ctx.rect(box.left, box.top, box.right - box.left, box.bottom - box.top);
      ctx.clip();
      signals.forEach((sig, index) => {
        ctx.strokeStyle = color(PALETTE_TOKENS[index % PALETTE_TOKENS.length]);
        ctx.setLineDash(Math.floor(index / PALETTE_TOKENS.length) % 2 ? [6, 3] : []);
        ctx.lineWidth = 1.65;
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < sig.times.length; i++) {
          const t = sig.times[i];
          const y = sig.values[i];
          if (t === null || y === null) {
            started = false;
            continue;
          }
          if (t < xRange[0] && i + 1 < sig.times.length && (sig.times[i + 1] ?? -Infinity) < xRange[0]) continue;
          const x = tx(t);
          const py = ty(y);
          if (!started) {
            ctx.moveTo(x, py);
            started = true;
          } else {
            ctx.lineTo(x, py);
          }
          if (t > xRange[1]) break;
        }
        ctx.stroke();
      });
      ctx.setLineDash([]);

      // Synchronized hover crosshair
      if (hoverTime !== null && hoverTime >= xRange[0] && hoverTime <= xRange[1]) {
        const cx = tx(hoverTime);
        ctx.strokeStyle = color('text-secondary');
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx, box.top);
        ctx.lineTo(cx, box.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();
    }

    paint();
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(paint) : null;
    observer?.observe(element);
    return () => observer?.disconnect();
  }, [signals, xRange, hoverTime, themeTick]);

  function onWheel(event: WheelEvent<HTMLCanvasElement>) {
    event.preventDefault();
    const rect = event.currentTarget.getBoundingClientRect();
    const boxLeft = 60;
    const boxWidth = Math.max(1, rect.width - 76);
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left - boxLeft) / boxWidth));
    const focus = xRange[0] + ratio * (xRange[1] - xRange[0]);
    const factor = event.deltaY < 0 ? 0.8 : 1.25;
    const span = Math.max((extent[1] - extent[0]) * 1e-6, (xRange[1] - xRange[0]) * factor);
    const nextStart = Math.max(extent[0], focus - ratio * span);
    const nextEnd = Math.min(extent[1], nextStart + span);
    onZoom(nextEnd - nextStart >= (extent[1] - extent[0]) * 0.999 ? extent : [nextStart, nextEnd]);
  }

  function onPointerDown(event: PointerEvent<HTMLCanvasElement>) {
    onActivate();
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = { x: event.clientX, domain: xRange };
  }

  function onPointerMove(event: PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const boxLeft = 60;
    const boxWidth = Math.max(1, rect.width - 76);
    if (dragRef.current) {
      const [start, end] = dragRef.current.domain;
      const shift = (event.clientX - dragRef.current.x) / boxWidth * (end - start);
      const nextStart = Math.max(extent[0], Math.min(extent[1] - (end - start), start - shift));
      onZoom([nextStart, nextStart + (end - start)]);
      return;
    }
    const ratio = (event.clientX - rect.left - boxLeft) / boxWidth;
    if (ratio < 0 || ratio > 1) {
      onHoverTime(null);
      return;
    }
    onHoverTime(xRange[0] + ratio * (xRange[1] - xRange[0]));
  }

  function onPointerUp(event: PointerEvent<HTMLCanvasElement>) {
    if (dragRef.current) {
      try { event.currentTarget.releasePointerCapture(event.pointerId); } catch { /* ignore */ }
      dragRef.current = null;
    }
  }

  return (
    <div className={'wf-plot' + (active ? ' active' : '')} onClick={onActivate}>
      <div className="wf-plot-header">
        <div className="wf-plot-title">
          <strong>{plot.title}</strong>
          {hoverTime !== null && <span className="wf-hover-t">t = {hoverTime.toPrecision(5)} s</span>}
        </div>
        <div className="wf-plot-chips">
          {signals.map((sig, index) => {
            const val = hoverTime !== null ? sampleAt(sig, hoverTime) : null;
            return (
              <span className="wf-chip" key={sig.id}>
                <i className="wf-swatch" style={{ background: `var(--pes-${PALETTE_TOKENS[index % PALETTE_TOKENS.length]})` }} />
                <span>{sig.group}.{sig.label}</span>
                {val !== null && <code>{val.toPrecision(4)}</code>}
                <button
                  type="button"
                  className="wf-chip-remove"
                  title="Remove signal from this plot"
                  onClick={e => { e.stopPropagation(); onRemoveSignal(sig.id); }}
                >×</button>
              </span>
            );
          })}
        </div>
        <button
          type="button"
          className="wf-plot-close"
          title="Close plot"
          onClick={e => { e.stopPropagation(); onClose(); }}
        >×</button>
      </div>
      {signals.length === 0 ? (
        <div className="wf-plot-empty">Select signals from the left sidebar to plot them here.</div>
      ) : (
        <canvas
          ref={canvasRef}
          className="wf-canvas"
          onWheel={onWheel}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerLeave={() => { dragRef.current = null; onHoverTime(null); }}
          onDoubleClick={onResetZoom}
        />
      )}
    </div>
  );
}

export function WaveformWorkspace({
  resultsDir,
  running,
  refreshKey,
}: {
  resultsDir: string | null;
  running: boolean;
  refreshKey: number;
}) {
  const [signals, setSignals] = useState<SignalEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState('');
  const [stride, setStride] = useState(1);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [query, setQuery] = useState('');
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [plots, setPlots] = useState<PlotDefinition[]>([]);
  const [activePlotId, setActivePlotId] = useState('');
  const [domain, setDomain] = useState<[number, number] | null>(null);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const nextPlotNum = useRef(1);
  const initializedDir = useRef<string | null>(null);

  const loadAll = useCallback(async (dir: string | null, nextStride: number) => {
    if (!dir) {
      setSignals([]);
      return;
    }
    setLoading(true);
    try {
      const { files } = await request<{ files: TreeEntry[] }>('tree', { path: dir });
      const csvFiles = files
        .filter(e => !e.directory && e.name.toLowerCase().endsWith('.csv'))
        .sort((a, b) => a.name.localeCompare(b.name));
      const loaded = await Promise.all(
        csvFiles.map(async entry => {
          const data = await request<CsvResponse>('csv.read', {
            path: entry.path, offset: 0, limit: 1200, stride: nextStride,
          });
          const group = entry.name.replace(/\.csv$/i, '');
          return parseCsvSignals(group, data);
        }),
      );
      const flat = loaded.flat();
      setSignals(flat);
      setLoadError('');

      // Seed default stacked plots once per result directory
      if (flat.length > 0 && initializedDir.current !== dir) {
        initializedDir.current = dir;
        const byGroup = new Map<string, SignalEntry[]>();
        for (const sig of flat) {
          const list = byGroup.get(sig.group) ?? [];
          list.push(sig);
          byGroup.set(sig.group, list);
        }
        const preferred = ['plant', 'states'].filter(g => byGroup.has(g));
        const groupsToSeed = preferred.length > 0 ? preferred : [...byGroup.keys()].slice(0, 2);
        const seeded: PlotDefinition[] = groupsToSeed.map((g, idx) => ({
          id: `plot-${idx + 1}`,
          title: `Plot ${idx + 1} (${g})`,
          signalIds: (byGroup.get(g) ?? []).slice(0, 3).map(s => s.id),
        }));
        nextPlotNum.current = seeded.length + 1;
        setPlots(seeded);
        setActivePlotId(seeded[0]?.id ?? '');
        setDomain(null);
      }
    } catch (err) {
      setSignals([]);
      const msg = err instanceof Error ? err.message : String(err);
      setLoadError(/not found|no such|does not exist/i.test(msg) ? '' : msg);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll(resultsDir, stride);
  }, [resultsDir, stride, refreshKey, loadAll]);

  useEffect(() => {
    if (!running || !autoRefresh || !resultsDir) return;
    const timer = setInterval(() => void loadAll(resultsDir, stride), 1500);
    return () => clearInterval(timer);
  }, [running, autoRefresh, resultsDir, stride, loadAll]);

  const signalMap = useMemo(() => new Map(signals.map(s => [s.id, s])), [signals]);

  const groups = useMemo(() => {
    const map = new Map<string, SignalEntry[]>();
    for (const sig of signals) {
      const list = map.get(sig.group) ?? [];
      list.push(sig);
      map.set(sig.group, list);
    }
    const q = query.trim().toLowerCase();
    return [...map.entries()]
      .map(([name, items]) => ({
        name,
        items: q
          ? (name.toLowerCase().includes(q)
            ? items
            : items.filter(s => s.label.toLowerCase().includes(q) || s.id.toLowerCase().includes(q)))
          : items,
      }))
      .filter(g => g.items.length > 0);
  }, [signals, query]);

  const extent = useMemo<[number, number]>(() => {
    let start = Infinity;
    let end = -Infinity;
    for (const sig of signals) {
      for (const t of sig.times) {
        if (t !== null) {
          if (t < start) start = t;
          if (t > end) end = t;
        }
      }
    }
    return start === Infinity ? [0, 1] : [start, end];
  }, [signals]);

  const xRange: [number, number] = domain ?? extent;

  const activePlot = plots.find(p => p.id === activePlotId) ?? plots[0] ?? null;
  const activeSignalSet = useMemo(() => new Set(activePlot?.signalIds ?? []), [activePlot]);
  const allAssignedSet = useMemo(() => new Set(plots.flatMap(p => p.signalIds)), [plots]);

  function addPlot() {
    const num = nextPlotNum.current++;
    const id = `plot-${num}`;
    setPlots(prev => [...prev, { id, title: `Plot ${num}`, signalIds: [] }]);
    setActivePlotId(id);
  }

  function closePlot(plotId: string) {
    setPlots(prev => {
      const next = prev.filter(p => p.id !== plotId);
      if (activePlotId === plotId) setActivePlotId(next[0]?.id ?? '');
      return next;
    });
  }

  function toggleSignal(signalId: string) {
    if (!activePlot) {
      const num = nextPlotNum.current++;
      const id = `plot-${num}`;
      setPlots([{ id, title: `Plot ${num}`, signalIds: [signalId] }]);
      setActivePlotId(id);
      return;
    }
    setPlots(prev => prev.map(p => {
      if (p.id !== activePlot.id) return p;
      const exists = p.signalIds.includes(signalId);
      return {
        ...p,
        signalIds: exists ? p.signalIds.filter(id => id !== signalId) : [...p.signalIds, signalId],
      };
    }));
  }

  function removeSignalFromPlot(plotId: string, signalId: string) {
    setPlots(prev => prev.map(p => (
      p.id === plotId ? { ...p, signalIds: p.signalIds.filter(id => id !== signalId) } : p
    )));
  }

  if (signals.length === 0) {
    return (
      <section className="wf-workspace wf-empty-state">
        <p className="hint">
          {loading
            ? 'Loading simulation waveforms...'
            : loadError || 'No waveform results found for this model yet. Click "Run" to generate waveforms.'}
        </p>
        {resultsDir && !loading && (
          <button type="button" onClick={() => void loadAll(resultsDir, stride)}>Refresh</button>
        )}
      </section>
    );
  }

  return (
    <section className="wf-workspace">
      <div className="wf-toolbar">
        <button type="button" onClick={addPlot}>+ Add plot</button>
        <button type="button" onClick={() => setDomain(null)} disabled={!domain}>Reset zoom</button>
        <label>
          Downsample{' '}
          <select value={stride} onChange={e => setStride(Number(e.target.value))}>
            {[1, 10, 100, 1000].map(v => <option key={v} value={v}>1 in {v}</option>)}
          </select>
        </label>
        <button type="button" onClick={() => void loadAll(resultsDir, stride)} disabled={loading}>
          {loading ? 'Loading...' : 'Refresh'}
        </button>
        <label className="wf-auto">
          <input type="checkbox" checked={autoRefresh} onChange={e => setAutoRefresh(e.target.checked)} />
          Auto
        </label>
      </div>

      <div className="wf-split">
        <aside className="wf-sidebar">
          <div className="wf-sidebar-head">
            <strong>Signals ({signals.length})</strong>
            <span className="wf-target-badge">{activePlot ? `→ ${activePlot.title}` : 'No active plot'}</span>
          </div>
          <input
            type="search"
            className="wf-search"
            placeholder="Filter signals..."
            value={query}
            onChange={e => setQuery(e.target.value)}
          />
          <div className="wf-groups">
            {groups.map(group => {
              const isCollapsed = !query.trim() && !!collapsed[group.name];
              return (
                <div className="wf-group" key={group.name}>
                  <button
                    type="button"
                    className="wf-group-toggle"
                    onClick={() => setCollapsed(prev => ({ ...prev, [group.name]: !prev[group.name] }))}
                  >
                    <span>{isCollapsed ? '▸' : '▾'} {group.name}</span>
                    <span className="wf-group-count">{group.items.length}</span>
                  </button>
                  {!isCollapsed && (
                    <div className="wf-group-list">
                      {group.items.map(sig => {
                        const inActive = activeSignalSet.has(sig.id);
                        const inAny = allAssignedSet.has(sig.id);
                        return (
                          <button
                            type="button"
                            key={sig.id}
                            className={'wf-signal-item' + (inActive ? ' in-active' : inAny ? ' assigned' : '')}
                            onClick={() => toggleSignal(sig.id)}
                            title={sig.id}
                          >
                            <span className="wf-signal-mark">{inActive ? '✓' : inAny ? '•' : '+'}</span>
                            <span className="wf-signal-name">{sig.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </aside>

        <div className="wf-plots">
          {plots.length === 0 ? (
            <div className="wf-plot-empty">
              No plots open. Click <strong>+ Add plot</strong> or click any signal on the left.
            </div>
          ) : (
            plots.map(plot => (
              <PlotCanvas
                key={plot.id}
                plot={plot}
                active={activePlot?.id === plot.id}
                signals={plot.signalIds.map(id => signalMap.get(id)).filter((s): s is SignalEntry => !!s)}
                extent={extent}
                xRange={xRange}
                hoverTime={hoverTime}
                onActivate={() => setActivePlotId(plot.id)}
                onClose={() => closePlot(plot.id)}
                onRemoveSignal={sigId => removeSignalFromPlot(plot.id, sigId)}
                onZoom={setDomain}
                onResetZoom={() => setDomain(null)}
                onHoverTime={setHoverTime}
              />
            ))
          )}
        </div>
      </div>
    </section>
  );
}
