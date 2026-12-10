/** Information shown for a schematic block or connection while Ctrl is held. */
import { segmentAt } from './timeline.js';
import type { GraphEdge, GraphNode, GraphView, PESModel } from './types.js';

export interface InfoRow { label: string; value: string }
export interface ComponentInfo {
  title: string;
  rows: InfoRow[];
  parameters: string[];
  omitted: number;
}

export const INFO_PARAMETER_LINES = 12;

function formatTime(value: number): string { return Number(value.toPrecision(5)).toString(); }
function endpoint(id: string, port?: string): string { return port ? `${id}.${port}` : id; }
function inactiveAt(model: PESModel, time: number): Set<string> {
  return new Set(model.timeline[segmentAt(model.timeline, time)]?.disconnected || []);
}
function status(edge: GraphEdge, inactive: ReadonlySet<string>, time: number): string {
  if (edge.debug === 'connect') return 'added by the debug plan';
  if (edge.debug === 'disconnect') return 'removed by the debug plan';
  if (inactive.has(edge.id) || inactive.has(edge.from) || inactive.has(edge.to)) {
    return `inactive at t = ${formatTime(time)} s`;
  }
  return 'active';
}
function limited(parameters: readonly string[]): Pick<ComponentInfo, 'parameters' | 'omitted'> {
  return { parameters: parameters.slice(0, INFO_PARAMETER_LINES),
    omitted: Math.max(0, parameters.length - INFO_PARAMETER_LINES) };
}

export function connectionLabel(edge: GraphEdge): string {
  return `${endpoint(edge.from, edge.fromPort)} ${edge.directed ? '→' : '—'} ` +
    endpoint(edge.to, edge.toPort);
}

export function nodeInfo(model: PESModel, view: GraphView, node: GraphNode,
                         time: number): ComponentInfo {
  const rows: InfoRow[] = [];
  const add = (label: string, values: readonly string[]) => {
    if (values.length) rows.push({ label, value: values.join(', ') });
  };
  add('Type', [node.type || ''].filter(Boolean));
  add('Controller', [node.controllerType || ''].filter(Boolean));
  add('View', [view.name === 'circuit' ? 'circuit' : `@${view.name}`]);
  const nested = model.views.find(item => item !== view && item.name === node.name);
  add('Loops', nested ? nested.nodes.map(item => item.type ? `${item.name} (${item.type})` : item.name) : []);
  add('Ports', node.ports);

  const inactive = inactiveAt(model, time);
  const note = (edge: GraphEdge) => {
    const state = status(edge, inactive, time);
    return state === 'active' ? '' : ` (${state})`;
  };
  const inputs: string[] = [], outputs: string[] = [], linked: string[] = [];
  for (const edge of view.edges) {
    if (edge.directed && edge.to === node.id) {
      inputs.push(`${endpoint(edge.from, edge.fromPort)}${edge.toPort ? ` → ${edge.toPort}` : ''}` +
        note(edge));
    } else if (edge.directed && edge.from === node.id) {
      outputs.push(`${edge.fromPort ? `${edge.fromPort} → ` : ''}${endpoint(edge.to, edge.toPort)}` +
        note(edge));
    } else if (!edge.directed && (edge.from === node.id || edge.to === node.id)) {
      linked.push((edge.from === node.id ? endpoint(edge.to, edge.toPort) :
        endpoint(edge.from, edge.fromPort)) + note(edge));
    }
  }
  add('Inputs', inputs);
  add('Outputs', outputs);
  add('Connected to', linked);
  add('Events', model.events.filter(event => event.target === node.name)
    .map(event => `${event.type} at ${formatTime(event.time)} s`));
  if (model.timeline.length && (inactive.has(node.id) || inactive.has(node.name))) {
    add('Status', [`disconnected at t = ${formatTime(time)} s`]);
  }
  add('Debug', node.notes || []);
  if (node.definition?.path) add('Definition', [node.definition.path]);
  const line = node.definition?.range.start.line || node.firstLine;
  if (line > 0) add('Source', [`line ${line}`]);
  return { title: node.name, rows, ...limited(node.definition?.parameters || []) };
}

export function edgeInfo(model: PESModel, view: GraphView, edge: GraphEdge,
                         time: number): ComponentInfo {
  const rows: InfoRow[] = [
    { label: 'Kind', value: edge.directed ? 'signal' : 'connection' },
    { label: 'From', value: endpoint(edge.from, edge.fromPort) },
    { label: 'To', value: endpoint(edge.to, edge.toPort) },
    { label: 'View', value: view.name === 'circuit' ? 'circuit' : `@${view.name}` },
    { label: 'Status', value: status(edge, inactiveAt(model, time), time) },
  ];
  if (edge.debug !== 'connect') rows.push({ label: 'Source', value: `line ${edge.line}` });
  return { title: connectionLabel(edge), rows, parameters: [], omitted: 0 };
}
