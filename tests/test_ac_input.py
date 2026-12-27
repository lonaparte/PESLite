"""Single-phase AC sources use the ordinary network and converter power port."""

import math

import numpy as np
import pytest

import peslite
from peslite.assembly.syntax import ConfigError, from_dict
from peslite.assembly.elements import compile_network
from peslite.components.source import ACCurrentSource, ACVoltageSource, DCCurrentSource


def _rectifier_tree(source_bus="rectifier.power"):
    return {
        "base": {"s_base": 1000.0, "v_ll_rms": 230.0, "f0": 50.0},
        "sources": {"line": {
            "bus": source_bus, "l": 1.0e-3, "r": 0.2, "v": 325.0,
        }},
        "units": {"rectifier": {
            "type": "dc_converter",
            "dclink": {
                "vdc_ref": 400.0,
                "capacitor": {"c": 1.0e-3},
                "source": {"type": "none"},
            },
            "bridge": {
                "type": "full_bridge", "model": "switching",
                "upper_controlled": False, "lower_controlled": False,
            },
        }},
        "simulation": {
            "t_end": 10.0e-6,
            "solver": {"dt": 0.1e-6, "linearisations": 0},
        },
    }


def test_ac_source_representation_follows_the_connected_phase_count():
    angle = lambda _t: 0.3
    single = ACVoltageSource(2.0 * math.pi * 50.0, 325.0, angle, phases=1)
    three = ACVoltageSource(2.0 * math.pi * 50.0, 325.0, angle, phases=3)

    for source in (single, three):
        source.set_outputs(1.0e-3)
    assert isinstance(single.output.voltage, float)
    assert isinstance(three.output.voltage, complex)
    assert single.output.voltage == pytest.approx(three.output.voltage.real)


def test_ac_current_source_representation_follows_the_connected_phase_count():
    angle = lambda _t: 0.3
    single = ACCurrentSource(2.0 * math.pi * 50.0, 10.0, angle, phases=1)
    three = ACCurrentSource(2.0 * math.pi * 50.0, 10.0, angle, phases=3)

    for source in (single, three):
        source.set_outputs(1.0e-3)
        assert compile_network(source) is not None
    assert isinstance(single.output.current, float)
    assert isinstance(three.output.current, complex)
    assert single.output.current == pytest.approx(three.output.current.real)


def test_dc_current_source_uses_the_common_current_source_network():
    source = DCCurrentSource(12.0)

    assert source.current == source.output.current == 12.0
    assert compile_network(source) is not None
    assert source.set_parameters(current=-3.0)
    assert source.output.current == -3.0


def test_single_phase_source_connects_directly_to_converter_power_port(tmp_path):
    simulation = peslite.Simulation(from_dict(_rectifier_tree()))
    source = simulation.system.sources["line"]

    assert source.phases == 1
    assert source.branch.phases == 1
    result = simulation.run(out_dir=tmp_path)
    assert result.t[-1] == pytest.approx(10.0e-6)


def _charging_rectifier(form="device"):
    tree = _rectifier_tree()
    tree["units"]["rectifier"]["dclink"]["vdc_ref"] = 200.0
    tree["simulation"].update(
        t_end=0.003, solver={"dt": 1e-6, "linearisations": 0, "circuit_model": form},
        output={"period": 5e-5, "signals": True, "precision": 17},
        progress={"enable": False},
    )
    return from_dict(tree)


def test_rectifier_charges_and_turns_off_across_circuit_models(tmp_path):
    traces = []
    for form in ("device", "nodal", "statewise"):
        peslite.Simulation(_charging_rectifier(form)).run(out_dir=tmp_path / form)
        traces.append(np.loadtxt(tmp_path / form / "states.csv", delimiter=",", skiprows=1))
    for trace in traces[1:]:
        np.testing.assert_allclose(trace, traces[0], atol=1e-9, rtol=1e-10)
    time, current, voltage = traces[0][:, :3].T
    assert time[-1] == pytest.approx(0.003)
    assert current.max() > 0 and current[-1] == pytest.approx(0)
    assert voltage[-1] > voltage[0]
    np.testing.assert_allclose(voltage[-3:], voltage[-1], rtol=1e-12)


@pytest.mark.long
def test_single_phase_source_cpp_export_matches_python(tmp_path):
    from test_cpp_export import _compiler, _run_generated

    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    _source, cpp_out, python_out = _run_generated(_charging_rectifier(), tmp_path / "rectifier", compiler)
    for filename in ("states.csv", "plant.csv"):
        np.testing.assert_allclose(
            np.loadtxt(cpp_out / filename, delimiter=",", skiprows=1),
            np.loadtxt(python_out / filename, delimiter=",", skiprows=1),
            atol=1e-9, rtol=1e-10,
        )


@pytest.mark.long
def test_independent_rectifiers_export_additive_mode_tables(tmp_path):
    """Independent device clusters add native table entries instead of multiplying them."""
    from test_cpp_export import _compiler, _final_csv, _run_generated

    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++17 compiler installed")
    tree = {
        "base": {"s_base": 1000.0, "v_ll_rms": 230.0, "f0": 50.0},
        "buses": {"ac": {"phases": 1, "c": 20.0e-6}},
        "sources": {"line": {"bus": "ac", "l": 0.5e-3, "r": 0.2, "v": 325.0}},
        "units": {f"rectifier{index}": {
            "type": "dc_converter", "bus": "ac",
            "filter": {"l_f": (0.4 + 0.1 * index) * 1.0e-3, "r_f": 0.05},
            "dclink": {
                "vdc_ref": 300.0, "capacitor": {"c": 1.0e-3},
                "source": {"type": "current", "i": 2.0 + index},
            },
            "bridge": {
                "type": "full_bridge", "model": "switching",
                "upper_controlled": False, "lower_controlled": False,
            },
        } for index in range(3)},
        "simulation": {
            "t_end": 6.0e-3,
            "solver": {"dt": 1.0e-6, "linearisations": 0},
            "output": {"period": 1.0e-4},
        },
    }
    source, cpp_out, python_out = _run_generated(
        from_dict(tree), tmp_path / "rectifiers", compiler
    )
    generated = source.read_text(encoding="utf-8")
    # Each rectifier owns one variable mode. The unswitched supply owns none.
    assert f"const std::array<std::size_t, {len(tree['units'])}>& mode" in generated
    assert _final_csv(cpp_out / "states.csv") == pytest.approx(
        _final_csv(python_out / "states.csv"), rel=1.0e-9, abs=1.0e-10
    )


def test_single_phase_source_can_connect_to_any_scalar_unit_port():
    simulation = peslite.Simulation(from_dict(_rectifier_tree("rectifier.dc")))
    assert simulation.system.sources["line"].phases == 1


def test_dc_converter_power_port_accepts_a_dc_network():
    tree = _rectifier_tree()
    tree.pop("sources")
    tree["units"]["rectifier"]["bridge"].update(
        upper_controlled=True, lower_controlled=True
    )
    tree["units"]["rectifier"]["pwm"] = {"f_sw": 20.0e3}
    tree["units"]["rectifier"]["ctrl"] = {
        "type": "open_loop",
        "loops": {"DutyModulation": {}},
        "references": {"duty": 0.5},
    }
    tree["elements"] = {
        "battery": {
            "type": "voltage_source", "bus": "rectifier.power", "v": 200.0, "r": 1.0,
        },
    }
    simulation = peslite.Simulation(from_dict(tree))
    assert simulation.system.named_elements["battery"].port is not None


def test_scalar_sources_connect_through_passive_branches_without_domain_tags():
    tree = _rectifier_tree()
    tree["sources"]["line"]["bus"] = "ac"
    tree["buses"] = {
        "ac": {"phases": 1, "c": 1.0e-3},
        "dc": {"phases": 1, "c": 1.0e-3},
    }
    tree["branches"] = {
        "tie": {"bus1": "ac", "bus2": "dc", "l": 1.0e-3},
    }
    tree["elements"] = {
        "battery": {"type": "voltage_source", "bus": "dc", "v": 200.0, "r": 1.0},
    }
    simulation = peslite.Simulation(from_dict(tree))
    assert simulation.system.branches["tie"].phases == 1


def test_dc_link_rejects_ac_source_fields():
    tree = _rectifier_tree()
    source = tree["units"]["rectifier"]["dclink"]["source"]
    source.update(type="ac_voltage", v=325.0, f=50.0)
    with pytest.raises(ConfigError, match="ac_voltage|unknown key"):
        from_dict(tree)
