"""Component switching, retuning and registered circuit elements."""

from dataclasses import field
from unittest.mock import patch

import numpy as np
import pytest

import peslite
from conftest import EXAMPLES
from peslite.assembly.syntax import ConfigError, from_dict, read_tree, to_dict
from peslite.components import RLBranch, SeriesRLC
from peslite.assembly.elements import ELEMENT_TYPES, Element
from peslite.solver import netlist as nl


def _tree():
    return read_tree(EXAMPLES / "gfl-example.pes")


def _load(tree, name="load", **values):
    tree["elements"] = {
        name: {"type": "series_rlc", "bus": "pcc", "x_pu": 0.5, "r_pu": 2.0, **values}
    }
    return tree


def _line(tree):
    tree["buses"]["remote"] = {"c_pu": 0.02, "r_d_pu": 0.5}
    tree.setdefault("branches", {})["line"] = {
        "bus1": "pcc", "bus2": "remote", "x_pu": 0.1, "r_pu": 0.01,
    }
    return tree


def _measurement(p, t):
    return peslite.ADCSample(t=t, values={
        "u_g": 0j,
        "i_c": 0j,
        "u_dc": p.unit("vsc").dclink.vdc_ref,
    })


class _PassiveShunt(Element):
    """Test element without switching or retuning support."""

    class Params:
        bus: str = field(metadata={"connection": True, "runtime": False})
        r: float = field(metadata={"quantity": "resistance"})
        l: float = field(metadata={"quantity": "inductance", "aliases": ("x_pu",)})

    type = "test_passive_shunt"

    def __init__(self, name, cfg, buses, p):
        self.name, self.cfg = name, cfg
        self.branch = RLBranch(L=cfg.l, R=cfg.r)

    def subsystems(self):
        return {f"{self.name}.branch": self.branch}

    def connections(self):
        return {}

    def port_bindings(self):
        return ((self.cfg.bus, self.branch.port1),)


def test_builtin_load_is_typed_scaled_built_and_written(tmp_path):
    p = from_dict(_load(_tree()))
    cfg = p.elements["load"]
    assert (cfg.r, cfg.l) == pytest.approx(
        (2.0 * p.base.z_base, 0.5 * p.base.z_base / p.base.w0)
    )
    assert to_dict(p)["elements"]["load"]["type"] == "series_rlc"
    assert from_dict(to_dict(p)).elements == p.elements
    assert not hasattr(peslite, "register_component_type")

    system = peslite.System(p)
    branch = system.named_elements["load"]
    assert any(getattr(subsystem, "component", subsystem) is branch
               for subsystem in system.model.subsystems)
    assert "load.i" in system.model.get_state()

    quick = p.replace(**{
        "events.connect_vsc.t": 0.0,
        "events.connect_vsc.ramp": 0.0,
        "simulation.t_end": 2e-4,
        "simulation.energy_check": "off",
    })
    result = peslite.Simulation(quick).run(out_dir=tmp_path)
    assert "load.i.re" in result.states


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"type": "unknown"}, "Define it in an imported component module"),
        ({"bus": "nowhere"}, "elements.load.bus: unknown bus"),
        ({"x_pu": -0.1}, "elements.load.l: must be >= 0"),
        ({"r_pu": float("inf")}, "elements.load.r: must be a finite number"),
    ],
)
def test_builtin_element_parameters_are_checked(change, message):
    tree = _load(_tree())
    tree["elements"]["load"].update(change)
    with pytest.raises(ConfigError, match=message):
        from_dict(tree)


def test_element_names_are_section_scoped_and_registrations_are_checked():
    tree = _load(_tree(), name="pcc")
    params = from_dict(tree)
    system = peslite.System(params)
    signals = system.signals(params.simulation.initial.t)

    assert "pcc" in params.buses and "pcc" in params.elements
    assert "elements.pcc" in system.model.names
    assert {"pcc.u", "pcc.i"} <= set(signals)

    class NoType(Element):
        class Params:
            bus: str = field(metadata={"connection": True, "runtime": False})

    assert "NoType" not in ELEMENT_TYPES
    with pytest.raises(ValueError, match="already registered"):
        class DuplicatePassiveShunt(Element):
            type = _PassiveShunt.type
            Params = _PassiveShunt.Params


def test_system_checks_optional_custom_element_operations():
    tree = _tree()
    tree["elements"] = {"shunt": {
        "type": "test_passive_shunt", "bus": "pcc", "r_pu": 2.0, "x_pu": 0.5,
    }}
    tree["events"]["off"] = {"type": "disconnect", "target": "shunt", "t": 0.4}
    p = from_dict(tree)
    with pytest.raises(ConfigError, match="has no breakers and no connect"):
        peslite.Simulation(p)

    tree["events"].pop("off")
    tree["events"]["retune"] = {
        "type": "set", "t": 0.4, "set": {"elements.shunt.r_pu": 1.0},
    }
    p = from_dict(tree)
    with pytest.raises(ConfigError, match=r"elements\.shunt has no retune"):
        peslite.Simulation(p)


def test_system_switches_units_sources_and_loads():
    tree = _line(_load(_tree()))
    tree["units"]["vsc"]["bridge"] = {"model": "pwm_averaging"}
    tree["events"]["connect_vsc"].update(t=0.0, ramp=0.0)
    tree["events"].update({
        "unit_off": {"type": "disconnect", "target": "vsc", "t": 0.1},
        "unit_on": {"type": "connect", "target": "vsc", "t": 0.2, "ramp": 0.1},
        "grid_off": {"type": "disconnect", "target": "grid", "t": 0.1},
        "grid_on": {"type": "connect", "target": "grid", "t": 0.2},
        "load_off": {"type": "disconnect", "target": "load", "t": 0.1},
        "load_on": {"type": "connect", "target": "load", "t": 0.2},
        "line_off": {"type": "disconnect", "target": "line", "t": 0.1},
        "line_on": {"type": "connect", "target": "line", "t": 0.2},
    })
    p = from_dict(tree)
    system = peslite.System(p)
    system.check_events(p)

    assert type(system.named_elements["load"]) is SeriesRLC
    assert isinstance(system.sources["grid"].branch, RLBranch)
    assert isinstance(system.branches["line"], RLBranch)
    assert isinstance(system.units["vsc"].branch_f, RLBranch)

    for name, branch in (("grid", system.sources["grid"].branch),
                         ("load", system.named_elements["load"]),
                         ("line", system.branches["line"])):
        branch.state.i = 2 + 3j
        system.switch(name, False, 0.1)
        assert branch.breaker_open
        system.switch(name, True, 0.2)
        assert not branch.breaker_open

    unit = system.units["vsc"]
    source = unit.dclink.source
    system.switch("vsc", False, 0.1)
    assert unit.branch_f.breaker_open and unit.dclink(0.15, unit.dclink.u_ref) == 0.0
    cc = unit.ctrl.graph.nodes["CurrentLoop"]
    dvc = unit.ctrl.graph.nodes["DCVoltageControl"]
    cc.pi.integral, dvc.pi.integral = 0.2 + 0.1j, 0.3
    unit.ctrl(0.15, _measurement(p, 0.15))
    assert not unit.ctrl.startup.active
    assert cc.pi.integral == 0.2 + 0.1j and dvc.pi.integral == 0.3

    system.switch("vsc", True, 0.2, 0.1)
    assert unit.breaker and unit.branch_f.breaker_open  # gates stay blocked until a PWM load enables them
    assert 0.0 < unit.dclink(0.25, unit.dclink.u_ref) < source.current
    unit.trip(0.25, "test")
    system.switch("vsc", True, 0.3)
    assert unit.tripped and unit.branch_f.breaker_open


def test_system_applies_retunes_and_control_loops_keep_their_state():
    tree = _line(_load(_tree()))
    tree["units"]["vsc"]["bridge"] = {"model": "pwm_averaging"}
    tree["units"]["vsc"]["ctrl"]["loops"]["DCVoltageControl"]["antiwindup"] = 0
    tree["events"]["connect_vsc"].update(t=0.0, ramp=0.0)
    tree["events"]["retune"] = {"type": "set", "t": 0.001, "set": {
        "buses.pcc.c_pu": 0.03,
        "buses.pcc.r_d_pu": 0.25,
        "sources.grid.x_pu": 0.8,
        "sources.grid.r_pu": 0.08,
        "sources.grid.v_pu": 0.9,
        "sources.grid.f": 51.0,
        "sources.grid.angle": 0.1,
        "branches.line.x_pu": 0.2,
        "branches.line.r_pu": 0.02,
        "elements.load.r_pu": 1.0,
        "units.vsc.dclink.source.i_pu": 0.5,
        "units.vsc.ctrl.references.p_ref_pu": 0.4,
        "units.vsc.ctrl.loops.SRFPLL.kp_pu": 10.0,
        "units.vsc.ctrl.loops.DCVoltageControl.kp": 0.4,
        "units.vsc.protection.hold": 0.01,
        "units.vsc.protection.rocof.window": 0.2,
    }}
    p = from_dict(tree)
    change = next(change for change in p.changes if change.event == "retune")
    system = peslite.System(p)
    system.check_events(p)

    bus = system.buses["pcc"]
    source = system.sources["grid"]
    line = system.branches["line"]
    load = system.named_elements["load"]
    unit = system.units["vsc"]
    bus.state.u_C = 3 + 4j
    source.branch.state.i = 5 + 6j
    line.state.i = 6 + 7j
    load.state.i = 7 + 8j
    old_pll = unit.ctrl.graph.nodes["SRFPLL"]
    old_pll.set_state({"theta": 1.2, "integral_pu": 0.3})
    old_dvc = unit.ctrl.graph.nodes["DCVoltageControl"]
    old_dvc.pi.integral, old_dvc.n_updates, old_dvc.n_limit_exceeded = 0.2, 5, 2
    old_dvc.first_limit_t = 4e-4
    system.model.energy_balance(change.t, system.model.get_initial_values())  # compiles the audit
    system.apply(change)
    current = change.params
    assert bus.state.u_C == 3 + 4j
    assert (bus.C, bus.R_d) == (current.buses["pcc"].c, current.buses["pcc"].r_d)
    assert source.branch.state.i == 5 + 6j
    assert (source.branch.L, source.branch.R, source.voltage) == pytest.approx(
        (current.sources["grid"].l, current.sources["grid"].r,
         current.sources["grid"].v)
    )
    assert source.phase(change.t) == pytest.approx(0.1)
    assert source.phase(change.t + 0.001) == pytest.approx(0.1 + 2 * np.pi * 0.001)
    assert line.state.i == 6 + 7j
    assert (line.L, line.R) == (current.branches["line"].l, current.branches["line"].r)
    assert load.state.i == 7 + 8j and load.R == current.elements["load"].r
    assert unit.dclink.source.current == current.unit("vsc").dclink.source.i
    assert unit.protection.cfg.hold == 0.01
    assert unit.protection._rocof_window == pytest.approx(0.2)
    assert unit.ctrl.graph.nodes["SRFPLL"] is old_pll  # queued until the next controller update

    unit.ctrl(change.t, _measurement(p, change.t))
    pll = unit.ctrl.graph.nodes["SRFPLL"]
    assert pll is not old_pll and pll.kp == 10.0
    # The retuned loop first takes over the old state, then performs this interrupt's update.
    assert pll.pi.integral == pytest.approx(0.3)
    assert pll.get_state()["theta"] == pytest.approx(
        1.2 + pll.cfg.period * (pll.w0 + pll.ki * 0.3)
    )
    dvc = unit.ctrl.graph.nodes["DCVoltageControl"]
    assert dvc is not old_dvc and dvc.cfg.kp == 0.4 and dvc.kp == -0.4
    assert dvc.pi.integral == 0.2
    assert (dvc.n_updates, dvc.n_limit_exceeded, dvc.first_limit_t) == (6, 3, 4e-4)
    assert unit.ctrl.graph.references["p_ref_pu"] == 0.4

    specs = system.model.energy_specs
    assert specs["pcc"].storage[0].value == current.buses["pcc"].c
    assert specs["grid.branch"].storage[0].value == current.sources["grid"].l
    assert specs["line"].storage[0].value == current.branches["line"].l
    assert specs["load"].storage[0].value == current.elements["load"].l
    audit = system.model.energy_balance(change.t, system.model.get_initial_values())
    stored = next(entry.energy for entry in audit.subsystems if entry.name == "pcc")
    assert stored == pytest.approx(0.5 * bus.power_scale * current.buses["pcc"].c * 25.0)


def test_parameter_events_rebuild_only_changed_network_declarations(monkeypatch):
    tree = _tree()
    tree["units"]["vsc"]["bridge"] = {"model": "pwm_averaging"}
    tree["events"] = {
        "reference": {"type": "set", "t": 1e-4, "set": {
            "units.vsc.ctrl.references.p_ref_pu": 0.4,
        }},
        "voltage": {"type": "set", "t": 2e-4, "set": {
            "sources.grid.v_pu": 0.9,
        }},
        "supply": {"type": "set", "t": 3e-4, "set": {
            "units.vsc.dclink.source.i_pu": 0.5,
        }},
        "impedance": {"type": "set", "t": 4e-4, "set": {
            "sources.grid.x_pu": 0.8,
        }},
    }
    p = from_dict(tree)
    system = peslite.System(p)
    circuit, calls = system.circuits[0], []
    original = type(circuit).build

    def counted(instance):
        calls.append(instance)
        return original(instance)

    monkeypatch.setattr(type(circuit), "build", counted)
    changes = {change.event: change for change in p.changes}
    specs = system.model.energy_specs
    for name in ("reference", "voltage", "supply"):
        system.apply(changes[name])
        assert not calls
        assert system.model.energy_specs is specs

    system.apply(changes["impedance"])
    assert calls == [circuit]
    assert system.model.energy_specs is not specs


def test_numeric_network_event_recompiles_device_equations():
    tree = _tree()
    tree["units"]["vsc"]["bridge"] = {"model": "pwm_averaging"}
    tree["events"] = {"impedance": {"type": "set", "t": 4e-4, "set": {
        "sources.grid.x_pu": 0.8,
    }}}
    p = from_dict(tree)
    system = peslite.System(p)
    circuit, = system.circuits
    old_netlist = circuit.netlist
    old_equations = old_netlist._scalar_function(old_netlist.topology())
    system.apply(p.changes[0])

    new_netlist = circuit.netlist
    new_equations = new_netlist._scalar_function(new_netlist.topology())
    assert new_netlist is not old_netlist
    assert new_equations is not old_equations
    assert system.sources["grid"].branch.L == p.changes[0].params.sources["grid"].l
    rebuilt = peslite.System(p.changes[0].params)
    y = system.model.get_initial_values()
    np.testing.assert_allclose(
        system.model.rhs(p.changes[0].t, y),
        rebuilt.model.rhs(p.changes[0].t, y),
        rtol=1e-12, atol=1e-12,
    )


@pytest.mark.parametrize("model", ["pwm_averaging", "averaging"])
def test_controller_retune_preserves_states_and_prepares_flow_once(tmp_path, model):
    tree = _tree()
    tree["units"]["vsc"]["bridge"] = {"model": model}
    tree["events"]["connect_vsc"].update(t=0.0, ramp=0.0)
    tree["events"]["retune"] = {"type": "set", "t": 1e-4, "set": {
        "units.vsc.ctrl.loops.SRFPLL.kp_pu": 10.0,
        "units.vsc.ctrl.loops.DCVoltageControl.kp": 0.4,
        "units.vsc.ctrl.references.iq_ref_pu": 0.1,
    }}
    tree["simulation"].update(t_end=2e-4, energy_check="off")
    tree["simulation"]["progress"] = {"enable": 0}
    simulation = peslite.Simulation(from_dict(tree))
    graph = simulation.unit().ctrl.graph

    with patch.object(graph, "_prepare_flow", wraps=graph._prepare_flow) as prepare:
        result = simulation.run(out_dir=tmp_path)

    assert prepare.call_count == int(graph.continuous)
    assert graph.nodes["SRFPLL"].kp == 10.0
    assert graph.nodes["DCVoltageControl"].kp == -0.4
    assert all(np.isfinite(values[-1]) for values in result.states.values())


def test_branch_can_switch_without_any_scheduled_event():
    system = peslite.System(from_dict({
        "base": _tree()["base"],
        "buses": {"bus": {"phases": 1, "c": 1e-3}},
        "branches": {"line": {"bus1": "bus", "bus2": "ground", "r": 10.0, "l": 1e-3}},
        "simulation": {"t_end": 1e-3},
    }))
    for connected in (True, False, True):
        system.switch("line", connected, 0.0)
        system.reconcile_circuits(0.0)
        derivative = system.model.rhs_list(0.0, [10.0, 0.0])
        assert derivative[1] == pytest.approx(10000.0 if connected else 0.0)
