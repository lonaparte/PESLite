# Graphical Interface

The PESLite graphical user interface browses, previews and runs simulation files. The `.pes` file
remains the authoritative model: the interface reads the source, and visual operations never write
model changes back to it.

## Install and open

Install the GUI distribution directly or as part of `peslite-full`; the complete installation
matrix is listed in [Getting Started](Getting-Started.md#install).

```bash
python -m pip install peslite-gui
peslite-gui --root path/to/workspace
```

The interface always runs in a browser. The command opens it automatically; `--no-browser` keeps
the service running and prints its address for manual access, and `--port` selects the loopback
port:

```bash
peslite-gui --root path/to/workspace --port 8765 --no-browser
```

The host listens only on the local loopback interface.

## VS Code

The same workbench is packaged as `peslite-workspace.vsix`. Install it with
`code --install-extension peslite-workspace.vsix`, select a Python environment containing PESLite
through `peslite.pythonPath`, then use **PESLite: Preview File** from the Explorer. The extension
uses VS Code's text editor and keeps unsaved changes, undo and redo under VS Code's control; it
does not contain Python or a numerical runtime.

## Web edition

The static site runs the bundled examples in your browser. Select a file and press **Run**.
**Auto** tries to compile the exported C++ to WebAssembly and falls back to Python if export or
compilation fails. Select **Python** to run directly in Pyodide or **C++ → WebAssembly** to
require compilation for eligible simulations. Debug plans and projects with local addons use Python.

The first run downloads the required tools. The browser stores results and compiled programs
locally. Download results before clearing site data.

To build the site from a checkout, install Node.js and the Python `build` package, then run

```bash
python packages/web_site.py site
```

Serve the resulting directory over HTTPS or on localhost.

## Workbench

The workbench combines a workspace explorer, graphical preview, simulation controls and result
views. Selecting a file loads its source-derived preview. Source changes are made with a text
editor and appear after the file or preview is refreshed.

The preview provides:

- tabs for the circuit and detailed Unit or subsystem views;
- collapsible groups, named ports and orthogonal connections;
- source navigation from displayed objects and source-located diagnostics;
- component and connection details while Ctrl (or Command on macOS) is held over them;
- zoom, pan and fit controls;
- an event timeline that shows connect and disconnect states at the selected time.

A `.pesdbg` file opens the referenced model with its added and removed control connections overlaid;
running it uses the same source and report format as [`peslite debug`](Debugging.md).
Opening a debug `report.json` shows its findings and can start the same accepted-step zoom or
inside-out loop-test commands exposed by the CLI.

The information card follows the pointer, or the keyboard focus when using Tab, and shows the
definition path, parameters, ports, connections, events and active debug overrides. Releasing
the modifier or moving away closes it.

Simulation-file and view notation is defined in
[Simulation Files](Simulation-Files.md#interface-views).

## Rendering

The preview uses one browser-side rendering pipeline:

1. The current text buffer is parsed into source-located views, objects, connections, groups,
   events and diagnostics.
2. Automatic layout assigns positions to objects and nested groups.
3. The router selects connection sides and produces orthogonal paths.
4. The renderer draws the resulting graph as SVG and updates it when the source, active view or
   event time changes.

Parsing, layout, routing and timeline calculations are independent of the DOM renderer. Incomplete
input therefore produces a partial preview with diagnostics instead of rewriting the source. The
same renderer is used by the local workbench and can be embedded by another host without changing
the simulation format.

## Layout state

The initial arrangement is automatic. Dragging an object or group records an offset from that
arrangement, with grid snapping and nearby alignment. These offsets are presentation state: they
do not modify the `.pes` file.

The local host keeps layout offsets in a temporary cache keyed by the file's workspace-relative
path. Closing the page or host removes the cache. **Fit** changes only the viewport, while
**Reset layout** discards the offsets and restores automatic placement.

## Validation boundary

The browser and Python host apply the same native syntax boundaries and report source-located
structural errors without running a simulation. Numerical validation and resolved parameter checks
remain the responsibility of `peslite inspect` and `peslite run`.
