"""Small file/command contract shared by local Web and VS Code hosts.

The browser-only SVG renderer has no dependency on this module. The optional
legacy-YAML function addon is imported only for legacy buffers; new @circuit
syntax is parsed by the renderer itself. Nothing here changes the simulator.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any, Mapping

from .preview_cache import PreviewLayoutCache
from .workspace import Workspace, WorkspaceError


def _debug_model(workspace: Workspace, path: Path, plan: Any) -> tuple[Path, str]:
    """Resolve a plan's model inside the selected workspace."""
    if not plan.model:
        raise WorkspaceError("the debug plan must name its simulation model")
    model = Path(plan.model).expanduser()
    if not model.is_absolute():
        model = path.parent / model
    model = model.resolve()
    if not model.is_relative_to(workspace.root) or model.suffix != ".pes":
        raise WorkspaceError("the debug model must be a .pes file inside the workspace")
    return model, model.relative_to(workspace.root).as_posix()


def _native_preview(text: str, path: Path) -> dict[str, Any]:
    """Return diagnostics from the numerical parser; the browser renders the interface."""
    from ..assembly.syntax import SimulationFileError, parse_native_text
    diagnostics = []
    try:
        parse_native_text(text, path)
    except SimulationFileError as exc:
        line, column = exc.line or 1, exc.column or 1
        diagnostics.append({
            "severity": "error", "message": exc.message,
            "range": {"start": {"line": line, "column": column},
                      "end": {"line": line, "column": column + 1}},
        })
    return {"format": "native", "model": None,
            "diagnostics": diagnostics, "source": text}


class SimulationProcess:
    """Launch the existing PESLite CLI, with bounded output and cancellation."""

    def __init__(self, workspace: Workspace, python: str = sys.executable):
        self.workspace = workspace
        self.python = python
        self.process: subprocess.Popen | None = None
        self.path = ""
        self.log: deque[str] = deque(maxlen=300)
        self._lock = threading.RLock()

    def command(self, name: str, *, trust_addons: bool = False,
                action: str | None = None, finding: str | None = None,
                skip_events: bool = False,
                loop_options: Mapping[str, Any] | None = None) -> list[str]:
        """Validate one run request and return its CLI command."""
        suffixes = {".json"} if action is not None else {".pes", ".pesdbg"}
        path = self.workspace.path(name, suffixes=suffixes)
        if not path.is_file():
            raise WorkspaceError("select an existing simulation, debug plan, or debug report")
        model = path
        command = [self.python, "-m", "peslite.cli"]
        if action is not None:
            if action not in {"zoom", "loops"}:
                raise WorkspaceError(f"unknown debug run action: {action}")
            report = self.workspace.json_document(name)["document"]
            if (not isinstance(report, dict) or report.get("schema") != "peslite.debug/v1"
                    or path.name != "report.json"):
                raise WorkspaceError("debug actions require a PESLite debug report")
            model = Path(report.get("model", {}).get("path", "")).resolve()
            if (not model.is_relative_to(self.workspace.root) or model.suffix != ".pes"
                    or not model.is_file()):
                raise WorkspaceError("the debug report model is outside the workspace")
            expected = self.workspace.root / "output" / model.stem / "debug" / path.parent.name
            if path.parent != expected:
                raise WorkspaceError("the report is not in this model's debug history")
            model_name = model.relative_to(self.workspace.root).as_posix()
            command.extend(("debug", action, str(model), path.parent.name))
            if action == "zoom" and finding:
                if not isinstance(finding, str):
                    raise WorkspaceError("the debug finding must be text")
                command.extend(("--finding", finding))
            if action == "loops" and skip_events:
                command.append("--skip-events")
            if action == "loops":
                if loop_options is not None and not isinstance(loop_options, Mapping):
                    raise WorkspaceError("loop options must be a mapping")
                options = dict(loop_options or {})
                stages = options.pop("stage", ())
                if isinstance(stages, str):
                    stages = (stages,)
                if not isinstance(stages, (list, tuple)) \
                        or any(not isinstance(stage, str) or not stage for stage in stages):
                    raise WorkspaceError("loop stages must be nonempty text")
                for stage in stages:
                    command.extend(("--stage", stage))
                flags = {
                    "at": "--at", "period": "--period", "step": "--step",
                    "periods": "--periods", "overshoot": "--overshoot",
                    "settlingBand": "--settling-band",
                }
                unknown = set(options) - set(flags)
                if unknown:
                    raise WorkspaceError(f"unknown loop options: {sorted(unknown)}")
                for key, flag in flags.items():
                    value = options.get(key)
                    if value is not None:
                        command.extend((flag, str(value)))
        elif path.suffix == ".pesdbg":
            from ..addons.functions.debug import read_debug_plan
            plan = read_debug_plan(path)
            model, model_name = _debug_model(self.workspace, path, plan)
            command.extend(("debug", str(model), "--plan", str(path)))
        else:
            model_name = name
            command.append(str(path))
        if self.workspace.has_project_addons(model_name) and not trust_addons:
            raise WorkspaceError("project-local PESaddons execute Python code; explicit trust is required")
        return command

    def start(self, name: str, *, trust_addons: bool = False,
              action: str | None = None, finding: str | None = None,
              skip_events: bool = False,
              loop_options: Mapping[str, Any] | None = None) -> dict:
        command = self.command(name, trust_addons=trust_addons, action=action,
                               finding=finding, skip_events=skip_events,
                               loop_options=loop_options)
        with self._lock:
            if self.process is not None and self.process.poll() is None:
                raise WorkspaceError("another simulation is already running")
            self.log.clear()
            self.path = name
            # Use the normal CLI, its default output directory and addon discovery.
            self.process = subprocess.Popen(
                command,
                cwd=self.workspace.root, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1,
            )
            threading.Thread(target=self._collect, args=(self.process,), daemon=True).start()
        return self.status()

    def _collect(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            with self._lock:
                self.log.append(line[-2000:])
        process.stdout.close()
        process.wait()

    def status(self) -> dict:
        with self._lock:
            process = self.process
            return {"running": bool(process is not None and process.poll() is None),
                    "exitCode": process.poll() if process else None,
                    "path": self.path, "log": "".join(self.log)[-30000:]}

    def stop(self) -> dict:
        with self._lock:
            if self.process is None or self.process.poll() is not None:
                return self.status()
            self.process.terminate()
        return {"stopping": True}


class Host:
    """Dispatch transport-neutral, workspace-scoped GUI requests."""

    def __init__(self, root: str | Path, *, python: str = sys.executable):
        self.files = Workspace(root)
        self.runs = SimulationProcess(self.files, python)
        self.preview_cache = PreviewLayoutCache()

    def close(self) -> None:
        self.preview_cache.close()

    def dispatch(self, method: str, params: dict[str, Any]) -> dict | list:
        if not isinstance(params, dict):
            raise WorkspaceError("request parameters must be an object")
        name = params.get("path", "")
        if method == "tree":
            return {"files": self.files.tree(name)}
        if method == "file.read":
            return self.files.read(name)
        if method == "csv.read":
            return self.files.csv(name, offset=int(params.get("offset", 0)),
                                  stride=int(params.get("stride", 1)),
                                  limit=int(params.get("limit", 1000)),
                                  byte_offset=(int(params["byteOffset"])
                                               if params.get("byteOffset") is not None else None))
        if method == "summary.read":
            return self.files.summary(name)
        if method == "json.read":
            return self.files.json_document(name)
        if method == "debug.inspect":
            target = self.files.path(name, suffixes={".pesdbg"})
            text = params.get("text")
            if not isinstance(text, str):
                raise WorkspaceError("debug inspection requires source text")
            from ..addons.functions.debug import parse_debug_text, prepare_debug
            plan = parse_debug_text(text, target)
            model, model_name = _debug_model(self.files, target, plan)
            if self.files.has_project_addons(model_name):
                if params.get("trustAddons") is not True:
                    raise WorkspaceError(
                        "project-local PESaddons execute Python code; explicit trust is required"
                    )
                from ..assembly.addons import register_project
                register_project(model)
            from ..assembly.syntax import _load_case
            configured, _interface = _load_case(model)
            prepared = prepare_debug(configured, plan, directory=target.parent)
            source = self.files.read(model_name)["text"]
            return {
                "modelPath": model_name, "modelText": source,
                "preview": _native_preview(source, model),
                "operations": [
                    {"kind": item.kind, "source": item.source, "target": item.target,
                     "path": item.path, "value": item.value, "scope": item.scope}
                    for item in plan.operations
                ],
                "sources": list(plan.sources), "probes": dict(plan.probes),
                "analyses": list(plan.analyses), "checks": list(plan.checks),
                "watch": list(prepared.watch),
            }
        if method in {"preview.layout.load", "preview.layout.save"}:
            target = self.files.path(name, suffixes={".pes"})
            if not target.is_file():
                raise WorkspaceError("preview layout requires an existing .pes file")
            if method == "preview.layout.load":
                return {"layout": self.preview_cache.load(name)}
            return {"layout": self.preview_cache.save(name, params.get("layout"))}
        if method == "preview.layout.clear":
            self.preview_cache.clear()
            return {"cleared": True}
        if method == "preview":
            target = self.files.path(name, suffixes={".pes"})
            text = params.get("text")
            if not isinstance(text, str):
                raise WorkspaceError("preview requires source text")
            from ..assembly.syntax import is_native_source
            if is_native_source(text):
                return _native_preview(text, target)
            if params.get("trustAddons") is True and self.files.has_project_addons(name):
                from ..assembly.addons import register_project
                # A workspace may place PESaddons next to a nested model or at
                # the workspace root. Both locations require the same approval.
                if (self.files.root / "PESaddons").is_dir():
                    register_project(self.files.root / "workspace.pes")
                register_project(target)
            from .legacy_yaml import preview as legacy_yaml_preview
            return legacy_yaml_preview(text, target)
        if method == "run.command":
            return {"command": self.runs.command(
                name, trust_addons=params.get("trustAddons") is True,
                action=params.get("action"), finding=params.get("finding"),
                skip_events=params.get("skipEvents") is True,
                loop_options=params.get("loopOptions"),
            )}
        if method == "run.start":
            return self.runs.start(
                name, trust_addons=params.get("trustAddons") is True,
                action=params.get("action"), finding=params.get("finding"),
                skip_events=params.get("skipEvents") is True,
                loop_options=params.get("loopOptions"),
            )
        if method == "run.stop":
            return self.runs.stop()
        if method == "run.status":
            return self.runs.status()
        raise WorkspaceError(f"unknown GUI operation: {method}")


def invoke(root: str | Path, request: dict[str, Any]) -> dict:
    """One-shot JSON bridge used by the VS Code extension host process."""
    try:
        host = Host(root)
        try:
            result = host.dispatch(request["method"], request.get("params") or {})
        finally:
            host.close()
        return {"ok": True, "result": result}
    except (WorkspaceError, KeyError, ValueError, OSError, TypeError) as exc:
        return {"ok": False, "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    """Run one JSON request on stdin; do not alter the existing JSON-lines service."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m peslite.gui.host")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise WorkspaceError("request must be a JSON object")
        response = invoke(args.root, request)
    except (ValueError, OSError, TypeError) as exc:
        response = {"ok": False, "error": str(exc)}
    print(json.dumps(response, allow_nan=False))
    return 0 if response["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
