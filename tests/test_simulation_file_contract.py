"""Bundled simulation-file discovery and packaging."""

import pytest
from conftest import EXAMPLES
from peslite.assembly.syntax import read_simulation_file
from peslite import cli
from peslite.cli import _config_path

pytestmark = pytest.mark.static


def test_bundled_examples_have_a_circuit_view():
    paths = {path.name: path for path in EXAMPLES.iterdir() if path.is_file()}
    # .pes examples are named *-example.pes; .cir netlist examples use their own names
    assert paths and all(name.endswith(("-example.pes", ".cir")) for name in paths)
    for path in paths.values():
        assert path.is_file()
        parameters, interface = read_simulation_file(path)
        assert parameters
        assert interface.startswith("@circuit")


def test_command_line_finds_bundled_pes_files():
    found = _config_path("gfl-example")
    assert found == (EXAMPLES / "gfl-example.pes").resolve()
    assert _config_path("gfl-example.pes") == found
    assert _config_path(None) == found


def test_suffix_inference_prefers_native_files_and_ignores_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "local.yaml").write_text("base: {s_base: 1}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        _config_path("local")
    netlist = tmp_path / "local.cir"
    netlist.touch()
    assert _config_path("local") == netlist.resolve()
    native = tmp_path / "local.pes"
    native.write_text("@circuit\n\nbase: {s_base: 1}\n", encoding="utf-8")
    assert _config_path("local") == native.resolve()


def test_installed_package_finds_examples_in_its_data_directory(tmp_path, monkeypatch):
    installed = tmp_path / "installed"
    examples = installed / "share" / "peslite" / "examples"
    examples.mkdir(parents=True)

    class Distribution:
        @staticmethod
        def locate_file(_entry):
            return installed

    fake_module = tmp_path / "package" / "peslite" / "cli.py"
    monkeypatch.setattr(cli, "__file__", str(fake_module))
    monkeypatch.setattr(cli, "distribution", lambda _name: Distribution())
    assert cli._example_configs_dir() == examples
