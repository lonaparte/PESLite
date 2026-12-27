"""The desktop GUI host: loopback HTTP security, its requests and the page's file operations."""

import base64
import http.client
import io
import json
import os
import threading
import zipfile

import pytest

from peslite.gui.host import Host
from peslite.gui.web_service import LocalServer
from peslite.gui.workspace import MAX_DOWNLOAD, WorkspaceError


pytestmark = pytest.mark.ui


def test_local_http_requires_origin_token_for_every_request(tmp_path):
    assets = tmp_path / 'assets'
    assets.mkdir()
    (assets / 'index.html').write_text('<meta content="__PESLITE_TOKEN__">')
    server = LocalServer(0, tmp_path, assets=assets)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        assert server.server_address[0] == '127.0.0.1'
        base = f'127.0.0.1:{server.server_port}'
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port)
        connection.request('GET', '/', headers={'Host': base})
        index = connection.getresponse()
        assert index.status == 200 and server.token in index.read().decode()

        def send(payload, *, token=server.token, origin=None):
            headers = {'Host': base, 'Content-Type': 'application/json',
                       'X-PESLite-Token': token}
            if origin:
                headers['Origin'] = origin
            connection.request('POST', '/api', body=json.dumps(payload), headers=headers)
            reply = connection.getresponse()
            return reply.status, json.loads(reply.read())

        (tmp_path / 'model.pes').write_text('@circuit\nA -- B\n')
        status, read = send({'method': 'file.read', 'params': {'path': 'model.pes'}})
        write = {'method': 'file.write', 'params': {
            'path': 'model.pes', 'text': 'changed', 'version': read['result']['version']}}
        assert send(write, token='bad')[0] == 403
        assert send(write, origin='https://example.com')[0] == 403
        assert (tmp_path / 'model.pes').read_text() == '@circuit\nA -- B\n'
        assert send(write)[0] == 400
        assert (tmp_path / 'model.pes').read_text() == '@circuit\nA -- B\n'
        status, _ = send({'method': 'file.read', 'params': {'path': '../wrong.pes'}})
        assert status == 400
        assert send({'method': 'file.list'})[0] == send(['file.read'])[0] == 400
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


def test_run_reports_process_start_failure_without_executing_a_model(tmp_path):
    from peslite.gui.host import Host

    (tmp_path / 'case.pes').write_text('base: {s_base: 1}\n')
    host = Host(tmp_path, python='/nonexistent-peslite-python')
    try:
        host.dispatch('run.start', { 'path': 'case.pes' })
    except OSError as exc:
        assert 'nonexistent-peslite-python' in str(exc)
    else:
        raise AssertionError('The host must reject a missing Python interpreter')
    # The page reads a run's results where the status says the command line writes them.
    assert host.dispatch('run.status', {}) == {
        'running': False, 'exitCode': None, 'path': 'case.pes', 'results': 'output/case', 'log': ''}


def test_web_host_exposes_bounded_csv_byte_cursor(tmp_path):
    from peslite.gui.host import Host

    csv_path = tmp_path / 'energy.csv'
    csv_path.write_text('t,total\n0,10\n1,NaN\n2,12\n')
    host = Host(tmp_path)
    first = host.dispatch('csv.read', {'path': 'energy.csv', 'limit': 2})
    assert first['rows'] == [[0, 10], [1, None]]
    assert first['nextByteOffset'] > 0
    tail = host.dispatch('csv.read', {'path': 'energy.csv',
                  'offset': first['nextOffset'], 'byteOffset': first['nextByteOffset']})
    assert tail['rows'] == [[2, 12]]


def test_gui_host_starts_at_the_file_list_and_keeps_no_page_choices(tmp_path):
    from peslite.gui.host import Host

    host = Host(tmp_path)
    assert host.dispatch("workspace.active", {}) == {"path": ""}
    assert host.dispatch("workspace.remember", {"path": "a.pes", "engine": "python"}) == {}
    assert host.dispatch("workspace.active", {}) == {"path": ""}


@pytest.mark.parametrize("method", [
    "editor.applyPatch", "parameter.patch", "component.add", "component.remove",
    "connection.rewire", "file.create", "file.write", "file.delete", "file.rename",
])
def test_visual_operations_never_write_the_model(tmp_path, method):
    host = Host(tmp_path)
    with pytest.raises(WorkspaceError, match="unknown GUI operation"):
        host.dispatch(method, {})


def test_downloads_are_base64_files_and_bounded_zip_archives_of_workspace_files(tmp_path):
    host = Host(tmp_path)
    (tmp_path / "buck.pes").write_text("simulation: {}\n", encoding="utf-8")
    (tmp_path / "output/buck").mkdir(parents=True)
    (tmp_path / "output/buck/plant.csv").write_text("t,v\n0,1\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/config").write_text("hidden", encoding="utf-8")
    data = base64.b64decode(host.dispatch("file.bytes", {"path": "buck.pes"})["data"])
    assert data == (tmp_path / "buck.pes").read_bytes()
    # An archive holds what the page shows, whatever the dates of the files.
    (tmp_path / "output/buck/figure.pdf").write_text("unlisted", encoding="utf-8")
    os.utime(tmp_path / "buck.pes", (0, 0))
    data = base64.b64decode(host.dispatch("file.zip", {"path": ""})["data"])
    assert set(zipfile.ZipFile(io.BytesIO(data)).namelist()) == {
        "buck.pes", "output/buck/plant.csv"}
    data = base64.b64decode(host.dispatch("file.zip", {"path": "output/buck"})["data"])
    assert set(zipfile.ZipFile(io.BytesIO(data)).namelist()) == {"buck/plant.csv"}
    with open(tmp_path / "output/buck/large.csv", "wb") as handle:
        handle.truncate(MAX_DOWNLOAD)
    with pytest.raises(WorkspaceError, match="64 MiB"):
        host.dispatch("file.zip", {"path": ""})
