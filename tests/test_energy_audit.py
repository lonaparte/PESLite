"""Post-run energy closure uses the public streamed energy table."""

import pytest

import peslite
from peslite.addons.functions.online_analysis import energy_closure
from peslite.assembly.syntax import read_initial
from conftest import EXAMPLES


def test_energy_probes_restore_held_inputs_before_rectifier_startup(tmp_path):
    sim = peslite.Simulation(peslite.load(EXAMPLES / "wpt-load-example.pes", **{
        "simulation.t_end": 1e-6, "simulation.output.period": 1e-7,
    }))
    primary = sim.unit("charger.primary")
    assert primary.bridge.input.q == 0.0
    result = sim.run(out_dir=tmp_path)
    assert result.plant["charger.secondary.u_g"][0] == pytest.approx(0.0)


@pytest.mark.parametrize("example", ["buck", "buck-boost"])
@pytest.mark.parametrize("model", ["device", "statewise", "nodal"])
def test_restart_during_freewheeling_is_independent_of_energy_probes(example, model, tmp_path):
    params = peslite.load(EXAMPLES / f"{example}-example.pes", **{
        "units.converter.bridge.model": "switching",
        "units.converter.pwm.pattern_sync": "pulse",
        "simulation.solver.circuit_model": model,
        "simulation.t_end": 500e-6, "simulation.output.states": True,
    })
    full = peslite.Simulation(params).run(out_dir=tmp_path / "full")
    first = params.replace(**{"simulation.t_end": 430e-6})
    peslite.Simulation(first).run(out_dir=tmp_path / "first")
    initial = read_initial(tmp_path / "first/states.csv")
    for mode in ("warn", "off"):
        restart = params.replace(**{"simulation.initial": initial, "simulation.energy_check": mode})
        resumed = peslite.Simulation(restart).run(out_dir=tmp_path / mode)
        assert resumed.final_states() == pytest.approx(full.final_states(), rel=1e-10, abs=1e-11)
    assert (tmp_path / "warn/states.csv").read_bytes() == (tmp_path / "off/states.csv").read_bytes()


def test_energy_probe_restores_nonzero_command_on_failure(monkeypatch):
    sim = peslite.Simulation(peslite.load(EXAMPLES / "buck-example.pes"))
    model = sim.system.model
    unit = sim.unit()
    model.set_zoh_input(unit.zoh, 0.25)

    def fail(*args):
        raise RuntimeError("interrupted audit")

    monkeypatch.setattr(model, "rhs", fail)
    with pytest.raises(RuntimeError, match="interrupted audit"):
        model.ph_report(zoh={unit.zoh: 0.7})
    model.sync(0.0, model.get_initial_values())
    assert unit.bridge.input.q == 0.25


def test_energy_closure_of_open_loop_buck(tmp_path):
    params = peslite.load(EXAMPLES / "buck-open-loop-example.pes", **{
        "simulation.t_end": 2.0e-3,
        "simulation.output.energy": True,
        "simulation.solver.phs_check_step": 1,
    })
    result = peslite.Simulation(params).run(out_dir=tmp_path)
    closure = energy_closure(result)

    assert closure["supplied"] > 0.0
    assert closure["dissipated"] > 0.0
    assert abs(closure["relative"]) < 1.0e-4


def test_energy_closure_uses_accepted_steps_instead_of_rounded_csv_rows(tmp_path):
    params = peslite.load(EXAMPLES / "buck-open-loop-example.pes", **{
        "simulation.t_end": 5.0e-4,
        "simulation.output.energy": True,
        "simulation.output.period": 2.0e-4,
        "simulation.output.precision": 2,
        "simulation.solver.phs_check_step": 1,
    })
    result = peslite.Simulation(params).run(out_dir=tmp_path)

    assert energy_closure(result) == result.summary["energy_closure"]
    assert abs(energy_closure(result)["relative"]) < 1.0e-3


def test_energy_closure_checks_its_input():
    with pytest.raises(ValueError, match="energy table"):
        energy_closure({"t": [0.0, 1.0]})


def test_energy_closure_includes_supply_and_loss_at_state_jumps():
    closure = energy_closure({
        "t": [0.0, 1.0],
        "energy_J": [0.0, 1.0],
        "power_supplied_W": [0.0, 0.0],
        "power_dissipated_W": [0.0, 0.0],
        "circuit.supplied_impulsive_J": [0.0, 3.0],
        "circuit.dissipated_impulsive_J": [0.0, 2.0],
    })
    assert closure == {
        "stored": 1.0,
        "supplied": 3.0,
        "dissipated": 0.0,
        "impulsive": 2.0,
        "impulsive_supply": 3.0,
        "residual": 0.0,
        "relative": 0.0,
    }
