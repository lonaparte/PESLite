"""File-backed GUI checks: workspace paths and bounded reads, previews and run commands."""

import io
import json

import pytest

from peslite.gui import workspace

pytestmark = pytest.mark.ui


def test_traversal_symlinks_hidden_and_disallowed_suffix(tmp_path):
    backend = workspace.Workspace(tmp_path)
    (tmp_path / "case.pes").write_text("simulation: {}")
    (tmp_path / "link.pes").symlink_to(tmp_path / "case.pes")
    for path in ("../wrong.pes", "..//wrong.pes", ".git/config.pes",
                 "/tmp/absolute.pes", "link.pes", "sub/../../wrong.pes",
                 "unsupported.py", "dir\\escape.pes"):
        with pytest.raises(workspace.WorkspaceError):
            backend.path(path)


def test_bounded_csv_windows_and_summary(tmp_path):
    backend = workspace.Workspace(tmp_path)
    (tmp_path / "plant.csv").write_text("t,v,i\n0,1,2\n1,NaN,\n2,3,4\n3,5,6\n")
    first = backend.csv("plant.csv", limit=2)
    assert first["rows"] == [[0, 1, 2], [1, None, None]]
    assert first["nextOffset"] == 2
    second = backend.csv("plant.csv", offset=first["nextOffset"], limit=2)
    assert second["rows"] == [[2, 3, 4], [3, 5, 6]]
    assert backend.csv("plant.csv", stride=2)["rows"] == [[0, 1, 2], [2, 3, 4]]
    (tmp_path / "simulation.pes").write_text("base: {}")
    (tmp_path / "summary.json").write_text(json.dumps({"ok": True}))
    assert backend.summary("summary.json") == {
        "summary": {"ok": True}, "simulationFile": "simulation.pes",
    }
    (tmp_path / "report.json").write_text(json.dumps({"schema": "peslite.debug/v1"}))
    assert backend.json_document("report.json") == {
        "document": {"schema": "peslite.debug/v1"},
    }


def test_csv_window_on_file_growth(tmp_path):
    table = tmp_path / 'states.csv'
    table.write_text('t,a\n0,1\n1,NaN\n')
    backend = workspace.Workspace(tmp_path)
    first = backend.csv('states.csv', limit=10)
    assert first['eof'] and first['rows'] == [[0, 1], [1, None]]
    with table.open('a') as out:
        out.write('2,3\n3,4\n')
    second = backend.csv('states.csv', offset=first['nextOffset'], limit=10)
    assert second['rows'] == [[2, 3], [3, 4]]


def test_native_host_preview_does_not_execute_addons(tmp_path):
    from peslite.gui.host import Host, WorkspaceError

    (tmp_path / 'PESaddons').mkdir()
    (tmp_path / 'model.pes').write_text('@circuit\nA -- B\n')
    api = Host(tmp_path)
    text = '# comment\n\n@circuit\nA -- B\n'
    response = api.dispatch('preview', {'path': 'model.pes', 'text': text})
    assert response['format'] == 'native' and response['source'] == text
    assert response['diagnostics'][0]['message'] == 'top level must be a mapping'
    with pytest.raises(WorkspaceError, match='trust'):
        api.dispatch('run.start', {'path': 'model.pes'})


def test_netlist_preview_preserves_the_source_and_reuses_the_run_path(tmp_path):
    from conftest import EXAMPLES
    from peslite.assembly.syntax import parse_native_text, read_simulation_file
    from peslite.gui.host import Host, WorkspaceError
    from peslite.gui.service import discover_cases

    model = tmp_path / "model.cir"
    text = (EXAMPLES / "gfl-example2.cir").read_text()
    model.write_text(text)
    host = Host(tmp_path)
    try:
        assert discover_cases(tmp_path)["model"] == model
        assert host.dispatch("file.read", {"path": model.name})["text"] == text
        response = host.dispatch("preview", {"path": model.name, "text": text})
        assert response["source"] == text and not response["diagnostics"]
        assert parse_native_text(response["nativeSource"]) == read_simulation_file(model)
        bad = host.dispatch("preview", {"path": model.name, "text": "test\nQ1 a b c\n"})
        assert bad["diagnostics"][0]["range"]["start"]["line"] == 2
        assert host.dispatch("run.command", {"path": model.name})["command"][-1] == str(model)
        (tmp_path / "PESaddons").mkdir()
        with pytest.raises(WorkspaceError, match="trust"):
            host.dispatch("run.command", {"path": model.name})
        assert model.read_text() == text
    finally:
        host.close()


def test_native_preview_detection_does_not_depend_on_section_order(tmp_path):
    from peslite.gui.host import Host

    text = 'base: {s_base: 1}\n@circuit\nA -- B\nsimulation: {t_end: 1}\n'
    (tmp_path / 'model.pes').write_text(text)
    response = Host(tmp_path).dispatch('preview', {'path': 'model.pes', 'text': text})
    assert response == {
        'format': 'native', 'model': None, 'diagnostics': [], 'source': text,
    }


def test_debug_plan_is_a_workspace_file_and_previews_its_model(tmp_path):
    from shutil import copyfile
    from conftest import EXAMPLES
    from peslite.gui.host import Host

    copyfile(EXAMPLES / "gfl-example.pes", tmp_path / "case.pes")
    text = (
        "model: case.pes\n\n@debug\n"
        "Test: constant\n  value: 0.1\n\n"
        "@vsc\n- CurrentLoop.u_dq -> ThreePhaseModulation.u_dq\n"
        "+ Test.out -> ThreePhaseModulation.u_dq\n\n"
        "@probe\neffective: vsc.ThreePhaseModulation.u_dq\n"
    )
    (tmp_path / "control.pesdbg").write_text(text, encoding="utf-8")
    report = tmp_path / "output/case/debug/261120T1030-000/report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"schema": "peslite.debug/v1", "status": "passed"}))
    host = Host(tmp_path)
    try:
        assert "control.pesdbg" in {entry["name"] for entry in host.dispatch("tree", {})["files"]}
        result = host.dispatch("debug.inspect", {"path": "control.pesdbg", "text": text})
        command = host.dispatch("run.command", {"path": "control.pesdbg"})["command"]
        saved = host.dispatch("json.read", {
            "path": "output/case/debug/261120T1030-000/report.json",
        })
    finally:
        host.close()

    assert command[1:] == ["-m", "peslite.cli", "debug", str(tmp_path / "case.pes"),
                           "--plan", str(tmp_path / "control.pesdbg")]
    assert result["modelPath"] == "case.pes"
    assert result["preview"]["format"] == "native"
    assert [operation["kind"] for operation in result["operations"]] == [
        "disconnect", "connect",
    ]
    assert {operation["scope"] for operation in result["operations"]} == {"vsc"}
    assert result["watch"] == ["vsc.effective.re", "vsc.effective.im", "vsc.effective.abs"]
    assert saved["document"]["status"] == "passed"


def test_debug_report_actions_reuse_the_cli_debug_commands(tmp_path):
    from shutil import copyfile
    from conftest import EXAMPLES
    from peslite.gui.host import Host

    copyfile(EXAMPLES / "buck-example.pes", tmp_path / "case.pes")
    report = tmp_path / "output/case/debug/261120T1030-000/report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({
        "schema": "peslite.debug/v1",
        "model": {"path": str(tmp_path / "case.pes"), "sha256": "unused-by-host"},
        "status": "failed", "findings": [], "assessment": None,
    }), encoding="utf-8")
    host = Host(tmp_path)
    relative = report.relative_to(tmp_path).as_posix()
    try:
        zoom = host.dispatch("run.command", {
            "path": relative, "action": "zoom", "finding": "finding-1",
        })["command"]
        loops = host.dispatch("run.command", {
            "path": relative, "action": "loops", "skipEvents": True,
            "loopOptions": {
                "stage": ["converter.DCVoltageControl.voltage"],
                "at": 0.1, "period": 0.02, "periods": 80,
                "overshoot": 10.0, "settlingBand": 0.01,
            },
        })["command"]
    finally:
        host.close()

    common = [host.runs.python, "-m", "peslite.cli"]
    assert zoom == [*common, "debug", "zoom", str(tmp_path / "case.pes"),
                    "261120T1030-000", "--finding", "finding-1"]
    assert loops == [*common, "debug", "loops", str(tmp_path / "case.pes"),
                     "261120T1030-000", "--skip-events",
                     "--stage", "converter.DCVoltageControl.voltage",
                     "--at", "0.1", "--period", "0.02", "--periods", "80",
                     "--overshoot", "10.0", "--settling-band", "0.01"]

    misplaced = tmp_path / "other/debug/261120T1030-000/report.json"
    misplaced.parent.mkdir(parents=True)
    misplaced.write_text(report.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="this model's debug history"):
        host.runs.command(misplaced.relative_to(tmp_path).as_posix(), action="zoom")


def test_csv_byte_cursor_tails_without_rescanning_and_skips_partial_rows(tmp_path):
    file = tmp_path / 'plant.csv'
    file.write_bytes(b't,signal\n0,5\n1,NaN\n2,')
    backend = workspace.Workspace(tmp_path)
    first = backend.csv('plant.csv', limit=100)
    assert first['rows'] == [[0, 5], [1, None]]
    assert first['nextOffset'] == 2
    assert first['eof']
    assert first['nextByteOffset'] == len(b't,signal\n0,5\n1,NaN\n')
    with file.open('ab') as handle:
        handle.write(b'3\n3,4\n')
    second = backend.csv('plant.csv', byte_offset=first['nextByteOffset'],
                         offset=first['nextOffset'], limit=100)
    assert second['rows'] == [[2, 3], [3, 4]]
    assert second['nextOffset'] == 4
    assert second['nextByteOffset'] == file.stat().st_size
    with pytest.raises(workspace.FileConflict):
        backend.csv('plant.csv', byte_offset=file.stat().st_size + 1)


def test_csv_cursor_mark_tells_a_file_that_was_started_over(tmp_path):
    from peslite.gui.host import Host

    file = tmp_path / 'plant.csv'
    file.write_bytes(b't,signal\n0,5\n1,6\n')
    host = Host(tmp_path)
    first = host.dispatch('csv.read', {'path': 'plant.csv'})
    cursor = {'path': 'plant.csv', 'offset': first['nextOffset'],
              'byteOffset': first['nextByteOffset'], 'mark': first['mark']}
    with file.open('ab') as handle:
        handle.write(b'2,7\n')
    second = host.dispatch('csv.read', cursor)
    assert second['rows'] == [[2, 7]] and second['mark'] != first['mark']
    # A new run wrote as many bytes as the page had read of the last one.
    file.write_bytes(b't,signal\n0,8\n1,9\n')
    assert host.dispatch('csv.read', {**cursor, 'mark': None})['rows'] == []
    with pytest.raises(workspace.FileConflict, match='restart reading from the beginning'):
        host.dispatch('csv.read', cursor)
    file.write_bytes(b'')
    assert host.dispatch('csv.read', {'path': 'plant.csv'})['mark'] == workspace._mark(io.BytesIO(), 0)


def test_large_csv_windows_scan_a_bounded_number_of_records(tmp_path):
    csv_file = tmp_path / 'states.csv'
    csv_file.write_text('t,v\n' + ''.join(f'{n},{n*2}\n' for n in range(40000)))
    backend = workspace.Workspace(tmp_path)
    first = backend.csv('states.csv', stride=1000, limit=100)
    assert first['rows'] == [[float(i * 1000), float(i * 2000)] for i in range(20)]
    assert first['nextOffset'] == workspace.MAX_SCANNED_ROWS
    assert not first['eof']
    second = backend.csv('states.csv', offset=first['nextOffset'],
                         byte_offset=first['nextByteOffset'], stride=1000, limit=100)
    assert second['rows'] == [[float(i * 1000), float(i * 2000)] for i in range(20, 40)]
    assert second['eof']
