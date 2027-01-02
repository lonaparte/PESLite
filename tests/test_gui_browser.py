"""The static web edition: its workspace host, run helpers and site builder."""

import importlib.util
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from peslite.gui.browser import BrowserHost, answer_json, prepare_export
from peslite.gui.host import LOG_CHARACTERS
from peslite.gui.workspace import MAX_FILE_SIZE, WorkspaceError

pytestmark = pytest.mark.ui

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src/peslite/gui/web"
BUCK = ROOT / "examples/demos/buck-demo.pes"


@pytest.fixture
def host(tmp_path):
    shutil.copy(BUCK, tmp_path / "buck.pes")
    (tmp_path / "debug").mkdir()
    (tmp_path / "debug/plan.pesdbg").write_text("model: ../buck.pes\n", encoding="utf-8")
    (tmp_path / "output/buck").mkdir(parents=True)
    (tmp_path / "output/buck/plant.csv").write_text("t,v\n0,1\n", encoding="utf-8")
    (tmp_path / "output/buck/summary.json").write_text("{}", encoding="utf-8")
    browser = BrowserHost(tmp_path)
    yield browser
    browser.close()


def test_a_project_with_addons_runs_them_only_after_trust_never_compiled(host, tmp_path):
    (tmp_path / "PESaddons/control").mkdir(parents=True)
    (tmp_path / "PESaddons/control/loop.py").write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="explicit trust"):
        host.dispatch("run.prepare", {"path": "buck.pes"})
    with pytest.raises(WorkspaceError, match="explicit trust"):
        host.dispatch("run.export", {"path": "buck.pes", "trustAddons": True})
    prepared = host.dispatch("run.prepare", {"path": "buck.pes", "trustAddons": True})
    assert prepared["exportable"] is False
    # Every run of such a project gets a new interpreter, which imports the addons as saved.
    assert prepared["fresh"] is True
    assert "PESaddons/control/loop.py" in host.dispatch("workspace.snapshot", {})["files"]
    # A run imports the addons beside its own model only: no other model needs them.
    (tmp_path / "nested").mkdir()
    shutil.copy(BUCK, tmp_path / "nested/buck.pes")
    nested = host.dispatch("run.prepare", {"path": "nested/buck.pes"})
    assert nested["exportable"] is True and nested["fresh"] is False


def test_runs_are_prepared_as_the_desktop_host_would_start_them(host, tmp_path):
    plain = host.dispatch("run.prepare", {"path": "buck.pes"})
    assert plain == {"argv": [str(tmp_path / "buck.pes")], "exportable": True, "path": "buck.pes",
                     "results": "output/buck", "include": [], "fresh": False}
    debug = host.dispatch("run.prepare", {"path": "debug/plan.pesdbg"})
    assert debug["argv"][:3] == ["debug", str(tmp_path / "buck.pes"), "--plan"]
    assert debug["exportable"] is False and debug["results"] is None
    # A file type is the same in either case of its letters, as everywhere in the workspace.
    shutil.copy(BUCK, tmp_path / "UPPER.PES")
    (tmp_path / "debug/PLAN.PESDBG").write_text("model: ../buck.pes\n", encoding="utf-8")
    assert host.dispatch("run.prepare", {"path": "UPPER.PES"})["exportable"] is True
    assert host.dispatch("run.prepare", {"path": "debug/PLAN.PESDBG"})["argv"][0] == "debug"
    with pytest.raises(WorkspaceError, match="page's run worker"):
        host.dispatch("run.start", {"path": "buck.pes"})


def test_a_run_snapshot_holds_sources_and_names_the_results_it_may_replace(host, tmp_path):
    # A run reads what the page handles: a table beside a model, but no file of another kind.
    (tmp_path / "debug/reference.csv").write_text("t,v\n0,1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not a source", encoding="utf-8")
    snapshot = host.dispatch("workspace.snapshot", {})
    assert set(snapshot["files"]) == {"buck.pes", "debug/plan.pesdbg", "debug/reference.csv"}
    assert snapshot["outputs"] == ["output/buck/plant.csv", "output/buck/summary.json"]
    report = host.dispatch("workspace.snapshot", {"include": ["output/buck"]})
    assert report["files"]["output/buck/plant.csv"] == "t,v\n0,1\n"
    assert report["outputs"] == []
    with pytest.raises(WorkspaceError):
        host.dispatch("workspace.snapshot", {"include": "output"})
    # A run never starts from a file that is not the one in the workspace.
    (tmp_path / "debug/reference.csv").write_bytes(b"t,v\n0,\xff\n")
    with pytest.raises(WorkspaceError, match="debug/reference.csv is not UTF-8"):
        host.dispatch("workspace.snapshot", {})
    with open(tmp_path / "debug/reference.csv", "wb") as handle:
        handle.truncate(MAX_FILE_SIZE + 1)
    with pytest.raises(WorkspaceError, match="debug/reference.csv is not a file of at most 4 MiB"):
        host.dispatch("workspace.snapshot", {})


def test_requests_answer_with_the_http_hosts_error_contract(host, monkeypatch, capsys):
    ok = json.loads(answer_json(host, "file.read", '{"path": "buck.pes"}'))
    assert ok["ok"] and ok["result"]["path"] == "buck.pes"
    rejected = json.loads(answer_json(host, "file.read", '{"path": "../x.pes"}'))
    assert rejected == {"ok": False, "status": 400,
                        "error": "absolute, hidden or parent-directory paths are forbidden"}
    for method in ("file.write", "file.create", "file.delete", "file.rename"):
        refused = json.loads(answer_json(host, method, '{"path":"buck.pes","text":"changed"}'))
        assert not refused["ok"] and refused["status"] == 400
    assert (host.files.root / "buck.pes").read_bytes() == BUCK.read_bytes()
    # Nothing of an unexpected failure reaches the page.
    monkeypatch.setattr(host.files, "tree", lambda name: 1 / 0)
    assert json.loads(answer_json(host, "tree", "{}")) == {
        "ok": False, "status": 500, "error": "internal frontend error"}
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_webassembly_runs_export_like_the_command_line_and_report_like_a_run(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(BUCK, tmp_path / "buck.pes")
    host = BrowserHost(tmp_path)
    try:
        prepared = host.dispatch("run.export", {"path": "buck.pes"})
    finally:
        host.close()
    printed = "\n".join(prepared["printed"])
    assert "warning: common keeps detected structure-sensitive parameters constant" in printed
    assert "converter -- output -- load" in prepared["source"]
    assert "units.converter.pwm.f_sw=20000.0\n" in prepared["assignments"]
    assert prepared["out"] == "output/buck"
    # The export itself is not kept: the page keeps the program compiled from it.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["buck.pes"]
    # A WebAssembly run removes the results a run of the command line would remove first.
    assert {"plant.csv", "summary.json", "ctrl.converter.csv"} <= set(prepared["cleared"])
    # Values that run-time parameters restore are not part of the program's structure.
    text = (tmp_path / "buck.pes").read_text("utf-8")
    (tmp_path / "buck.pes").write_text(text.replace("t_end: 0.03", "t_end: 0.05"), "utf-8")
    again = prepare_export("buck.pes")
    assert again["structure"] == prepared["structure"]
    assert "simulation.t_end=0.05\n" in again["assignments"]
    # A value compiled into the program, such as an initial state, is a new structure.
    (tmp_path / "buck.pes").write_text(text.replace("c: 470.0e-6", "c: 330.0e-6"), "utf-8")
    assert prepare_export("buck.pes")["structure"] != prepared["structure"]
    # What cannot be exported says why, for the page to run the case in Python instead.
    (tmp_path / "buck.pes").write_text(text.replace("t_end: 0.03", "t_end: -1"), "utf-8")
    with pytest.raises(ValueError, match="t_end"):
        prepare_export("buck.pes")


def test_a_webassembly_run_is_reported_from_its_summary_as_the_command_line_reports_a_run(host, tmp_path):
    summary = tmp_path / "output/buck/summary.json"
    summary.write_text(json.dumps({
        "status": "stopped", "t_stop": 0.03, "tripped": 1, "stop_reason": None,
        "converter.trip_cause": "overcurrent", "converter.alarms": ["undervoltage"],
    }), encoding="utf-8")
    finish = {"path": "buck.pes", "seconds": 0.25, "detail": "WebAssembly, compiled in 12.5 s"}
    assert host.dispatch("run.finish", finish) == {"exitCode": 0, "log": (
        "warning: converter: tripped: overcurrent\n"
        "warning: converter: undervoltage\n"
        "Stopped: t = 0.03 s, wall = 0.2 s, WebAssembly, compiled in 12.5 s, tripped, "
        "output = output/buck\n")}
    summary.write_text(json.dumps({"status": "diverged", "t_stop": 0.01}), encoding="utf-8")
    assert host.dispatch("run.finish", finish)["exitCode"] == 4
    # A run that left no summary a report can be made from has failed, in one line.
    for broken in ('{"status": "completed"', "[]", '{"t_stop": null}'):
        summary.write_text(broken, encoding="utf-8")
        reply = host.dispatch("run.finish", finish)
        assert reply["exitCode"] == 1
        assert reply["log"].startswith("error: output/buck holds no summary of the run: ")
        assert reply["log"].count("\n") == 1
    summary.unlink()
    assert host.dispatch("run.finish", finish)["exitCode"] == 1
    for wrong in ({**finish, "seconds": "0.25"}, {**finish, "detail": None},
                  {**finish, "path": "debug/plan.pesdbg"}):
        with pytest.raises(WorkspaceError):
            host.dispatch("run.finish", wrong)


def test_browser_run_waits_for_result_writes_and_reports_failures(tmp_path):
    node = shutil.which("node")
    if not node or subprocess.run([node, "--experimental-transform-types", "--version"],
                                  capture_output=True).returncode:
        pytest.skip("Node.js with TypeScript support is required for the browser runtime")
    check = tmp_path / "writes.mjs"
    check.write_text(f"""
import assert from "node:assert/strict";
import {{ setImmediate }} from "node:timers/promises";
globalThis.document = {{ baseURI: "http://localhost/", querySelector: () => null }};
const workers = [];
globalThis.Worker = class {{
  constructor() {{ workers.push(this); }}
  postMessage({{ id, method }}) {{
    if (method === "output.write") this.write = id;
    else if (method) this.onmessage({{data: {{id, ok: true, result: {{}}}}}});
  }}
  terminate() {{}}
}};
const {{ BrowserRuntime }} = await import({json.dumps((WEB.parent / "ui/src/browser.ts").as_uri())});
const runtime = new BrowserRuntime();
for (const ok of [false, true]) {{
  await runtime.request("run.start", {{ path: "test.pes" }});
  const host = workers[0], run = workers.at(-1);
  run.onmessage({{data: {{type: "output", appends: {{}}, deleted: []}}}});
  run.onmessage({{data: {{type: "done", exitCode: 0}}}});
  await setImmediate();
  assert.equal((await runtime.request("run.status", {{}})).running, true);
  host.onmessage({{data: {{id: host.write, ok, error: "write failed"}}}});
  await setImmediate();
  const status = await runtime.request("run.status", {{}});
  assert.equal(status.exitCode, ok ? 0 : 1);
  assert.equal(status.log.includes("write failed"), !ok);
}}
""", encoding="utf-8")
    subprocess.run([node, "--experimental-transform-types", str(check)], check=True, timeout=30)


def test_results_reach_the_workspace_in_batches_while_a_run_writes_them(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to check the run worker's result stream")
    check = tmp_path / "stream.mjs"
    check.write_text(f"""
import assert from "node:assert/strict";
import {{ ResultStream }} from {json.dumps((WEB / "stream.mjs").as_uri())};
const batches = [];
const stream = new ResultStream((batch) => batches.push(batch), 500);
const text = (data) => new TextDecoder().decode(data);
const file = (path, identity, content) => [path, identity, `${{identity}}:${{content}}`,
  content.length, (start) => new TextEncoder().encode(content.slice(start))];
const plant = "output/buck/plant.csv";

// The first batch carries whole files and the results the run removed before it started.
stream.send([file(plant, 1, "t,v\\n0,1\\n")], ["output/buck/summary.json"], 0);
assert.deepEqual(batches[0].deleted, ["output/buck/summary.json"]);
assert.equal(batches[0].appends[plant].offset, 0);
assert.equal(text(batches[0].appends[plant].data), "t,v\\n0,1\\n");
assert.ok(!stream.due(499) && stream.due(500));
// A growing CSV sends its new bytes alone; nothing changed, nothing is sent.
stream.send([file(plant, 1, "t,v\\n0,1\\n1,2\\n")], ["output/buck/summary.json"], 500);
assert.equal(batches.length, 2);
assert.deepEqual(batches[1].deleted, []);
assert.equal(batches[1].appends[plant].offset, 8);
assert.equal(text(batches[1].appends[plant].data), "1,2\\n");
stream.send([file(plant, 1, "t,v\\n0,1\\n1,2\\n")], [], 1000);
assert.equal(batches.length, 2);
// A CSV made anew, and any other file that changed, go whole; a result that went is removed.
const summary = "output/buck/summary.json";
stream.send([file(plant, 2, "t,v\\n0,1\\n1,2\\n2,3\\n"), file(summary, 1, "{{}}")], [], 1500);
assert.equal(batches[2].appends[plant].offset, 0);
assert.equal(batches[2].appends[summary].offset, 0);
stream.send([file(summary, 1, "{{ }}")], [], 2000);
assert.equal(text(batches[3].appends[summary].data), "{{ }}");
assert.deepEqual(batches[3].deleted, [plant]);
stream.send([file(summary, 1, "{{ }}")], [], 2500);
assert.equal(batches.length, 4);
""", encoding="utf-8")
    subprocess.run([node, str(check)], check=True, timeout=60)


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "packages"))
    spec = importlib.util.spec_from_file_location("web_site", ROOT / "packages/web_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # What Pyodide has built is looked up in its distribution; here it has what PESLite needs.
    monkeypatch.setattr(module, "pyodide_packages",
                        lambda url: {"numpy", "scipy", "pyyaml", "matplotlib"})
    return module


def test_the_settings_name_official_sources_and_every_limit(builder, tmp_path):
    settings = builder.load_settings()
    origins = builder.sources(settings)
    assert set(origins) == {"pyodide", "clang", "wasiShim"}
    assert all(url.startswith("https://") and "{" not in url for url in origins.values())
    assert settings["sources"]["python-index"] == "https://pypi.org/simple"
    assert settings["python"] == {"install": "peslite-gui", "on-demand": ["matplotlib"]}
    assert settings["browser"]["compiled-programs-mib"] == 256
    # Every setting must be given and usable, and none may be added by mistake.
    text = builder.SETTINGS.read_text("utf-8")
    for setting, broken in (
            ("results-interval-ms = 500", ""),
            ("[browser]", "[extra]\nkey = 1\n[browser]"),
            ("compiled-programs-mib = 256", 'compiled-programs-mib = "256"'),
            ("compiled-programs-mib = 256", "compiled-programs-mib = true"),
            ("results-interval-ms = 500", "results-interval-ms = 0"),
            ('database = "peslite"', 'database = ""'),
            ('"https://pypi.org/simple"', '"http://pypi.org/simple"'),
            ("pyodide/v{version}/full/", "pyodide/v{version}/full"),
            ("pyodide/v{version}/full/", "pyodide/v{release}/full/"),
            ("clang@{version}", "clang@{}"),
            ('install = "peslite-gui"', 'install = "peslite-web"'),
            ('on-demand = ["matplotlib"]', 'on-demand = "matplotlib"'),
            ('on-demand = ["matplotlib"]', 'on-demand = ["pandas"]'),
            ("[sources]", "[sources")):
        assert setting in text
        (tmp_path / "settings.toml").write_text(text.replace(setting, broken), "utf-8")
        with pytest.raises(SystemExit, match="settings.toml: "):
            builder.load_settings(tmp_path / "settings.toml")
    with pytest.raises(SystemExit, match="missing.toml: "):
        builder.load_settings(tmp_path / "missing.toml")


def test_the_browser_loads_the_gui_distribution_with_the_chain_it_declares(
        builder, tmp_path, monkeypatch):
    settings = builder.load_settings()
    chain, packages = builder.distributions.dependencies("peslite-gui")
    assert chain == ["peslite-core", "peslite", "peslite-gui"]
    assert packages == ["numpy", "scipy", "pyyaml", "matplotlib"]
    version = builder._project_version()
    wheel = "https://files.example/{}-{}-py3-none-any.whl".format
    monkeypatch.setattr(builder, "_released", lambda name, release, index:
                        None if name == "peslite" else wheel(name, release))
    with pytest.raises(SystemExit, match="no wheel of peslite "):
        builder.requirements(settings, "pypi", chain, tmp_path)
    # A release is loaded from the wheels the index names, with no lookup in the browser.
    monkeypatch.setattr(builder, "_released", lambda name, release, index: wheel(name, release))
    assert builder.requirements(settings, "pypi", chain, tmp_path) == [
        wheel(name, version) for name in chain]
    # Wheels of this checkout are built once each, by the builder of the releases.
    built = []
    monkeypatch.setattr(builder.distributions, "build",
                        lambda output, **options: built.append((output, options)))
    assert builder.requirements(settings, "source", chain, tmp_path) == []
    assert built == [(tmp_path, {"names": chain, "sdist": False})]


INDEX = ('<head><meta name="peslite-token" content="__PESLITE_TOKEN__">'
         "<title>PESLite Workspace</title></head><body><div id=\"root\"></div></body>")


def test_the_site_builder_writes_a_static_site_that_downloads_the_rest(builder, tmp_path, monkeypatch):
    assert LOG_CHARACTERS == 30000
    dates = iter(range(1990, 2030))

    def wheels(settings, peslite, chain, target):
        """Wheels as a build writes them: the same members, at the time of the build."""
        names = []
        for name in chain:
            names.append(f"{name}/{name.replace('-', '_')}-1.0-py3-none-any.whl")
            (target / name).mkdir()
            with zipfile.ZipFile(target / names[-1], "w") as archive:
                archive.writestr(zipfile.ZipInfo("peslite/gui/web_dist/index.html",
                                                 (next(dates), 1, 1, 0, 0, 0)), INDEX)
        return names

    monkeypatch.setattr(builder, "requirements", wheels)
    settings = builder.load_settings()
    site = tmp_path / "site"
    info = builder.build(site, settings)
    html = (site / "index.html").read_text("utf-8")
    assert '<meta name="peslite-host" content="browser">' in html
    assert f'<meta name="peslite-runtime" content="{info["app"]}/">' in html
    assert "__PESLITE_TOKEN__" not in html and "in your browser</title>" in html
    assert "<noscript>" in html
    # Only the page, its workers, the wheels and the demos: the rest is downloaded.
    assert sorted(path.name for path in site.iterdir()) == sorted(
        [".nojekyll", "index.html", info["app"], "version.json"])
    app = site / info["app"]
    assert {path.name for path in app.glob("*.mjs")} == {
        "config.mjs", *(path.name for path in WEB.glob("*.mjs"))}
    for asset in (WEB / "kernel").iterdir():
        assert (app / "kernel" / asset.name).read_bytes() == asset.read_bytes()
    # The settings reach the workers as constants; a worker resolves what its build serves.
    config = dict(line.removeprefix("export const ").removesuffix(";").split(" = ", 1)
                  for line in (app / "config.mjs").read_text("utf-8").splitlines()[1:])
    config = {key: json.loads(value) for key, value in config.items()}
    origins = builder.sources(settings)
    assert config == {
        **origins, "version": info["app"].removeprefix("app-"), "demos": "./examples/",
        "requirements": ["peslite-core/peslite_core-1.0-py3-none-any.whl",
                         "peslite/peslite-1.0-py3-none-any.whl",
                         "peslite-gui/peslite_gui-1.0-py3-none-any.whl"],
        "packages": ["numpy", "scipy", "pyyaml"], "onDemand": ["matplotlib"], "results": "output",
        "toolchain": config["toolchain"], "database": "peslite", "openFirst": "demos/buck-demo.pes",
        "compiledProgramsBytes": 256 * 1024 * 1024, "resultsIntervalMs": 500,
        "logCharacters": LOG_CHARACTERS,
    }
    assert all((app / name).is_file() for name in config["requirements"])
    version = json.loads((site / "version.json").read_text("utf-8"))
    assert version["sources"] == origins and version["python"]["from"] == "source"
    manifest = json.loads((app / "examples/manifest.json").read_text("utf-8"))
    assert {"demos/buck-demo.pes", "demos/gfl-demo.cir", "demos/gfl-demo.pes",
            "debug_examples/gfl-debug-demo.pesdbg",
            "templates/template.pes"} <= set(manifest["files"])
    assert all(Path(name).suffix in (".pes", ".cir", ".pesdbg") for name in manifest["files"])
    assert all((app / "examples" / name).is_file() for name in manifest["files"])
    # The runtime names exactly the meta elements and request names the frontend uses.
    frontend = (ROOT / "src/peslite/gui/ui/src/browser.ts").read_text("utf-8")
    assert 'meta[name="peslite-runtime"]' in frontend
    worker = (WEB / "host-worker.mjs").read_text("utf-8")
    assert '"workspace.active"' in worker and '"workspace.remember"' in worker
    assert 'meta[name="peslite-host"]' in (ROOT / "src/peslite/gui/ui/src/transport.ts").read_text("utf-8")
    # The browser keeps nothing outside the site's one database.
    for path in [*WEB.glob("*.mjs"), *(ROOT / "src/peslite/gui/ui/src").glob("*.ts*")]:
        text = path.read_text("utf-8")
        assert "localStorage" not in text and "IDBFS" not in text, path.name
        assert path.name == "storage.mjs" or "indexedDB." not in text, path.name
    # The same inputs give the same build directory, whenever their wheels were built.
    assert builder.build(site, settings)["app"] == info["app"]
    link = tmp_path / "linked-site"
    try:
        link.symlink_to(site, target_is_directory=True)
    except OSError:
        pass  # Some hosts disallow symlinks.
    else:
        with pytest.raises(SystemExit, match="is not a site"):
            builder.main([str(link)])
    version = json.loads((site / "version.json").read_text("utf-8"))

    # A release from the index is served with the frontend as this checkout built it.
    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    monkeypatch.setattr(builder, "FRONTEND", web_dist)
    release = ["https://files.example/peslite_gui-1.0-py3-none-any.whl"]
    monkeypatch.setattr(builder, "requirements", lambda *arguments: release)
    with pytest.raises(SystemExit, match="frontend is not built"):
        builder.build(site, settings, "pypi")
    (web_dist / "index.html").write_text(INDEX.replace("<title>", "<title>Not "), "utf-8")
    with pytest.raises(SystemExit, match="PESLite Workspace"):
        builder.build(site, settings, "pypi")
    # A build that fails leaves the site that was there.
    assert json.loads((site / "version.json").read_text("utf-8")) == version
    (web_dist / "index.html").write_text(INDEX, "utf-8")
    released = builder.build(site, settings, "pypi")
    assert released["python"] == {"from": "pypi", "install": release}
    assert not list((site / released["app"]).glob("**/*.whl"))
    # A dependency that Pyodide has not built would fail in every visitor's browser.
    monkeypatch.setattr(builder, "pyodide_packages", lambda url: {"numpy", "scipy", "pyyaml"})
    with pytest.raises(SystemExit, match="has no build of matplotlib"):
        builder.build(site, settings, "pypi")


def test_the_site_builder_replaces_nothing_but_a_site(builder, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "requirements", lambda *arguments: 1 / 0)
    settings = builder.load_settings()
    (tmp_path / "work/notes").mkdir(parents=True)
    (tmp_path / "work/version.json").write_text("{}", encoding="utf-8")
    for out in (tmp_path / "work", ROOT, ROOT.parent):
        with pytest.raises(SystemExit, match="is not a site"):
            builder.build(out, settings)
    assert (tmp_path / "work/notes").is_dir()
