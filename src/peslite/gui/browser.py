"""Workspace host for the static web edition, where PESLite runs in the visitor's browser.

The web edition serves the same frontend as ``peslite-gui`` from static files. Python runs in
Pyodide inside two Web Workers: one answers the frontend's file and preview requests through
:class:`BrowserHost`, the other runs simulations. A run uses the normal command line, or the
exported C++ simulator compiled to WebAssembly in the browser (see ``web/``). Nothing here
spawns processes or opens sockets, and nothing is sent anywhere: the workspace is the visitor's
own browser storage.
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import PurePosixPath
from typing import Any

from .. import cli
from ..defaults import DEFAULT_OUTPUT_DIRECTORY
from ..solver.simulation import result_files
from .host import Host, answer, results_directory, run_options
from .workspace import MODEL_SUFFIXES, WorkspaceError


class BrowserHost(Host):
    """Answer every frontend request except runs, which the page sends to a run worker, and
    prepare those runs: their command line and the files they read and may replace."""

    def dispatch(self, method: str, params: dict[str, Any]) -> dict | list:
        if not isinstance(params, dict):
            raise WorkspaceError("request parameters must be an object")
        name = params.get("path", "")
        if method == "run.prepare":
            return self.prepare(name, params)
        if method == "run.export":
            run = self.runs.plan(name)
            if run.results is None:
                raise WorkspaceError("select a simulation file to export")
            log = io.StringIO()
            with redirect_stdout(log), redirect_stderr(log):
                prepared = prepare_export(run.arguments[0])
            return {**prepared, "printed": log.getvalue().splitlines()}
        if method == "run.finish":
            return self.finish(name, params.get("seconds"), params.get("detail"))
        if method == "workspace.snapshot":
            include = params.get("include") or []
            if not isinstance(include, list) or any(not isinstance(item, str) for item in include):
                raise WorkspaceError("snapshot directories must be a list of paths")
            return self.snapshot(include)
        if method in {"run.start", "run.stop", "run.status"}:
            raise WorkspaceError("runs are handled by the page's run worker")
        return super().dispatch(method, params)

    def snapshot(self, include: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
        """The workspace as a run starts from it, by workspace path.

        ``files`` holds the text of every file a run may read: those outside the results, and
        the results in the directories of ``include`` (a debug report that a debug action
        continues from). ``outputs`` names the other results, which a run may replace or delete.
        """
        results = self.files.root / DEFAULT_OUTPUT_DIRECTORY
        kept = [self.files.path(item, suffixes=None) for item in include]
        files: dict[str, str] = {}
        outputs: list[str] = []
        for path in self.files.walk(self.files.root):
            name = path.relative_to(self.files.root).as_posix()
            if path.is_relative_to(results) and not any(path.is_relative_to(item) for item in kept):
                outputs.append(name)
            else:
                files[name] = self.files.read(name)["text"]
        return {"files": files, "outputs": outputs}

    # ------------------------------------------------------------- runs
    def prepare(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        """Validate a run exactly as the desktop host does and return its CLI arguments."""
        run = self.runs.plan(name, **run_options(params))
        return {
            "argv": run.arguments, "path": name, "results": run.results,
            # Only a plain simulation file can run as an exported program; debug plans and
            # actions, and models with project addons, always use the Python engine.
            "exportable": run.results is not None and not run.addons,
            # A debug action continues from its report's directory, so the run needs it.
            "include": [PurePosixPath(name).parent.as_posix()] if params.get("action") else [],
            # Project addons are imported by the run: only a fresh interpreter sees an edited one.
            "fresh": run.addons,
        }

    def finish(self, name: str, seconds: Any, detail: Any) -> dict[str, Any]:
        """Report an exported program's run of a case as the command line reports a run: from
        the summary in its results, with the exit status and what the command line prints."""
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not isinstance(detail, str)):
            raise WorkspaceError("run.finish requires the run's seconds and how it ran")
        results = results_directory(self.files.path(name, suffixes=MODEL_SUFFIXES))
        log = io.StringIO()
        with redirect_stdout(log), redirect_stderr(log):
            try:
                summary = self.files.summary(f"{results}/summary.json")["summary"]
                if not isinstance(summary, dict):
                    raise WorkspaceError("the summary is not an object")
                code = cli.report_run(summary, seconds, results, detail)
            except (ValueError, TypeError) as exc:
                print(f"error: {results} holds no summary of the run: {exc}")
                code = 1
        return {"exitCode": code, "log": log.getvalue()}


def answer_json(host: Host, method: str, params_json: str) -> str:
    """Answer one request of the page's worker, JSON text in and out."""
    return json.dumps(answer(host, method, json.loads(params_json)), allow_nan=False)


# ----------------------------------------------------------------- run worker helpers
def run_cli(argv: list[str]) -> int:
    """Run the command line in this interpreter and return its exit status."""
    try:
        status = cli.main(list(argv))
    except SystemExit as exc:  # argparse errors and explicit exits
        code = exc.code
        status = code if isinstance(code, int) else (0 if code is None else 1)
    return int(status or 0)


def prepare_export(config: str) -> dict[str, Any]:
    """Export one simulation file as ``peslite export CONFIG common`` does, for WebAssembly.

    Returns the C++ source, a digest of its structure (the source with the defaults of run-time
    parameters left out, as the native build cache keys it), the parameter assignments that
    restore those defaults, the results directory of a run in the workspace and the results
    there that a run of the command line removes before it starts.
    """
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as directory:
        _, arguments = cli.export_arguments([config, "common", "--out", directory])
        path, p, name, result = cli.export_case(arguments)
        identity, assignments = result.build_inputs()
        source = result.files[0].read_text("utf-8")
    return {
        "source": source,
        "structure": hashlib.sha256(identity).hexdigest(),
        "assignments": assignments.decode("utf-8"),
        "out": results_directory(path),
        "cleared": result_files(p, name),
        "seconds": time.perf_counter() - started,
    }
