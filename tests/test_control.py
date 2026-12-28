"""The refactored controller, its loop registry and dependency boundary."""

import ast
import math
from dataclasses import field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import peslite
from conftest import EXAMPLES
from peslite.assembly.syntax import from_dict, read_tree, runtime_changeable, to_dict
from peslite.assembly.control import CONTROL_INTERFACE, LOOP_TYPES, register_loop_type
from peslite.control import (ANGLE, DUTY_RATIO, FREQUENCY, I, I_AB, I_DQ,
                             POWER, V, V_AB, V_DQ, Filter, Integrator, Loop,
                             ModulationLimiter, OutputStage, PI, SignalType, SyncLaw,
                             complex_power, unit_delay)
from peslite.solver.model import ConfigError

CONTROL = Path(peslite.control.__file__).parent
QUIET = {"simulation.progress.enable": 0, "simulation.solver.linearisations": 0}
FAST = {"events.connect_vsc.t": 0.0, "events.connect_vsc.ramp": 0.01}


def _sample(t, u_g, i_c, u_dc):
    return peslite.ADCSample(t=t, values={"u_g": u_g, "i_c": i_c, "u_dc": u_dc})


@register_loop_type
class _FixedFrequency(SyncLaw):
    """A registered synchronization law at nominal frequency."""

    class Params:
        period: float = field(metadata={"structural": True})

    type = "test_fixed_frequency"

    def law(self, p_pu, q_pu, v_mag_pu, v_dc_pu,
            p_ref_pu, q_ref_pu, v_ref_pu, i_dq):
        return self.w0, v_ref_pu


@register_loop_type
class _SampledFixedFrequency(_FixedFrequency):
    type = "test_sampled_fixed_frequency"

    @classmethod
    def supports_continuous(cls) -> bool:
        return False


@register_loop_type
class _AffineFeedback(Loop):
    """A stateless continuous loop used to exercise automatic loop-level feedback solving."""

    class Params:
        gain: float
        bias: complex
        period: float | None = field(default=None, metadata={"structural": True})

    role = "feedback"
    type = "test_affine_feedback"
    inputs = {"x": V_DQ}
    outputs = {"y": V_DQ}

    def sample(self, t, inputs):
        return {"y": self.cfg.bias + self.cfg.gain * inputs["x"]}

    def flow(self, t, inputs):
        return self.sample(t, inputs), {}


@register_loop_type
class _UnobservedDCVoltage(Loop):
    """A stateless registered dc_voltage-role loop without DCVoltageControl's limit observer."""

    class Params:
        gain: float
        period: float | None = field(default=None, metadata={"structural": True})

    type = "test_unobserved_dc_voltage"
    role = "dc_voltage"
    inputs = {"reference": V, "voltage": V}
    outputs = {"current_reference": I}

    def equation(self, reference, voltage):
        return (self.cfg.gain * (voltage - reference),)


@register_loop_type
class _SampledDuty(Loop):
    """A registered modulation loop with only a sampled law."""

    class Params:
        period: float | None = field(default=None, metadata={"structural": True})

    type = "test_sampled_duty"
    role = "modulation"
    inputs = {"duty": DUTY_RATIO}
    outputs = {"duty": DUTY_RATIO}

    def initial_outputs(self):
        return {"duty": 0.5}

    def sample(self, t, inputs):
        return {"duty": inputs["duty"]}


@register_loop_type
class _DirectThreePhaseDuty(Loop):
    """A terminal actuator loop which replaces voltage control and modulation together."""

    class Params:
        period: float | None = field(default=None, metadata={"structural": True})

    type = "test_direct_three_phase_duty"
    role = "modulation"
    inputs = {"i": I_AB}
    outputs = {"d_a": DUTY_RATIO, "d_b": DUTY_RATIO, "d_c": DUTY_RATIO}

    def initial_outputs(self):
        return {"d_a": 0.5, "d_b": 0.5, "d_c": 0.5}

    def sample(self, t, inputs):
        return {"d_a": 0.2, "d_b": 0.5, "d_c": 0.8}


def test_terminal_actuator_loop_replaces_current_control_and_modulation(gfl):
    params = gfl()
    loops = dict(params.unit("vsc").ctrl.loops)
    loops.pop("ThreePhaseModulation")
    implicit_params = params.replace(**{"units.vsc.ctrl.loops": loops})
    implicit = implicit_params.unit("vsc")
    assert implicit.ctrl.loops["ThreePhaseModulation"].period == implicit.ctrl.period
    assert "units.vsc.ctrl.loops.ThreePhaseModulation" in implicit_params.derived_defaults
    assert replace(implicit_params, events={}).derived_defaults == implicit_params.derived_defaults
    loops.pop("CurrentLoop")
    loops["_DirectThreePhaseDuty"] = _DirectThreePhaseDuty.Params(
        period=params.unit("vsc").ctrl.period,
    )
    params = params.replace(**{"units.vsc.ctrl.loops": loops})
    controller = peslite.Simulation(params).unit().ctrl

    controller.command(True, 0.0)
    output = controller(0.0, _sample(
        0.0, controller.p.base.v_phase_peak + 0j, 0j, controller.p.dclink.vdc_ref,
    ))

    assert "CurrentLoop" not in controller.graph.nodes
    assert "ThreePhaseModulation" not in controller.graph.nodes
    assert controller.graph.order[-1] == "_DirectThreePhaseDuty"
    assert output.d_abc == pytest.approx([0.2, 0.5, 0.8])


def test_registered_loop_owns_its_schema_and_uses_default_role_wiring(tmp_path):
    period = 5e-5
    p = peslite.load(
        EXAMPLES / "gfm-psc-example.pes",
        **QUIET,
        **FAST,
        **{"simulation.t_end": 0.01},
    )
    loops = dict(p.unit().ctrl.loops)
    loops.pop("PSC")
    loops["_FixedFrequency"] = _FixedFrequency.Params(period=period)
    p = p.replace(**{
        "units.vsc.bridge.model": "pwm_averaging",
        "units.vsc.ctrl.loops": loops,
    })
    assert not runtime_changeable("units.vsc.ctrl.loops._FixedFrequency.type", p)
    assert not runtime_changeable("units.vsc.ctrl.loops._FixedFrequency.period", p)
    sim = peslite.Simulation(p)
    ctrl = sim.unit().ctrl
    assert type(p.unit().ctrl.loops["_FixedFrequency"]) is _FixedFrequency.Params
    assert ctrl.graph.connections["VirtualImpedance.v_ref"] == "_FixedFrequency.v_ref"
    result = sim.run(out_dir=tmp_path)
    assert result.summary["vsc.law"] == "test_fixed_frequency"
    assert result.states["vsc.ctrl._FixedFrequency.theta"][-1] == pytest.approx(
        2 * np.pi * 50.0 * (0.01 + period), rel=1e-9
    )


def test_sync_summary_follows_the_angle_output():
    params = peslite.load(EXAMPLES / "gfm-psc-example.pes", **{
        "units.vsc.ctrl.outputs": {"theta": "references.theta", "omega": "references.omega"},
    })
    ctrl = peslite.Simulation(params).unit().ctrl
    assert "PSC" in ctrl.graph.nodes
    assert "law" not in ctrl.summary()


def test_sampled_only_active_loops_use_held_commands_with_averaging():
    p = peslite.load(
        EXAMPLES / "gfm-psc-example.pes", **QUIET,
        **{"units.vsc.bridge.model": "averaging"},
    )
    loops = dict(p.unit().ctrl.loops)
    loops.pop("PSC")
    loops["_SampledFixedFrequency"] = _SampledFixedFrequency.Params(period=5e-5)
    p = p.replace(**{"units.vsc.ctrl.loops": loops})
    simulation = peslite.Simulation(p)
    assert not simulation.unit().ctrl.continuous
    assert "_SampledFixedFrequency" in simulation.unit().ctrl.graph.nodes

    # The same graph capability selection applies to scalar converters.
    tree = read_tree(EXAMPLES / "buck-open-loop-example.pes")
    tree["units"]["converter"]["bridge"] = {"model": "averaging"}
    tree["units"]["converter"]["ctrl"]["loops"] = {"_SampledDuty": {}}
    tree["events"] = {}
    simulation = peslite.Simulation(from_dict(tree))
    assert not simulation.unit().ctrl.continuous
    assert "_SampledDuty" in simulation.unit().ctrl.graph.nodes


def test_continuous_control_graph_automatically_solves_feedback_between_loops():
    p = peslite.load(
        EXAMPLES / "gfl-example.pes", **QUIET,
        **{"units.vsc.bridge.model": "averaging"},
    )
    unit = peslite.Simulation(p).unit().cfg
    loops = {
        **unit.ctrl.loops,
        "_AffineFeedback[a]": _AffineFeedback.Params(gain=0.25, bias=1.0),
        "_AffineFeedback[b]": _AffineFeedback.Params(gain=0.5, bias=2.0),
    }
    connections = {
        **unit.ctrl.connections,
        "_AffineFeedback[a].x": "_AffineFeedback[b].y",
        "_AffineFeedback[b].x": "_AffineFeedback[a].y",
    }
    configured = replace(
        unit, ctrl=replace(
            unit.ctrl,
            loops=loops,
            connections=connections,
            outputs={"u_dq": "_AffineFeedback[a].y"},
        )
    )
    object.__setattr__(configured, "base", unit.base)
    controller = peslite.make_controller(configured)

    controller.set_outputs(0.0)

    assert controller.graph.values["_AffineFeedback[a].y"] == pytest.approx(12.0 / 7.0)
    assert controller.graph.values["_AffineFeedback[b].y"] == pytest.approx(20.0 / 7.0)


def test_output_stage_reuses_an_inherited_standard_limiter(gfl):
    class InheritedLimiter(ModulationLimiter):
        pass

    class ModifiedLimiter(ModulationLimiter):
        def __call__(self, values):
            return np.zeros(3)

    cfg = gfl().unit("vsc")
    inherited = OutputStage(cfg, limiter=InheritedLimiter(0.8))
    modified = OutputStage(cfg, limiter=ModifiedLimiter(0.8))

    assert inherited.command_limit(1.0) is not None
    assert modified.command_limit(1.0) is None


def test_terminal_loop_retune_preserves_the_configured_output_stage(gfl):
    def pwm_method(_voltage, _dc_voltage):
        return (0.1, 0.2, 0.3)

    def limiter(values):
        return values

    params = gfl()
    cfg = params.unit("vsc")
    controller = peslite.make_controller(cfg, pwm_method=pwm_method, limiter=limiter)
    stage = controller.stage
    stage.n_updates, stage.n_saturated = 7, 2
    terminal = controller._terminal
    period = cfg.ctrl.loops[terminal].period
    moved = params.replace(**{f"units.vsc.ctrl.loops.{terminal}.period": 2.0 * period})

    controller.retune(moved.unit("vsc"), [f"ctrl.loops.{terminal}.period"], 0.0)
    controller.initialize()

    assert controller.stage is stage
    assert controller.graph.nodes[terminal].stage is stage
    assert (stage.pwm_method, stage.limiter) == (pwm_method, limiter)
    assert (stage.n_updates, stage.n_saturated) == (7, 2)


@pytest.mark.parametrize("model", ["averaging", "pwm_averaging"])
def test_logged_frame_follows_the_loop_driving_the_command(gfl, model):
    params = gfl(**{"units.vsc.bridge.model": model})
    tree = to_dict(params)
    ctrl = tree["units"]["vsc"]["ctrl"]
    graph = peslite.Simulation(params).unit().ctrl.graph
    del ctrl["type"]
    ctrl["outputs"] = graph.outputs
    ctrl["connections"] = dict(graph.connections)
    ctrl["references"] = dict(graph.references)
    ctrl["loops"] = {"CurrentLoop[inner]": ctrl["loops"]["CurrentLoop"], **ctrl["loops"]}
    for target, source in graph.connections.items():
        if target.startswith("CurrentLoop."):
            ctrl["connections"][target.replace("CurrentLoop.", "CurrentLoop[inner].")] = source
    ctrl["connections"]["CurrentLoop.extra"] = "CurrentLoop[inner].extra"
    ctrl["connections"]["CurrentLoop.frame"] = "references.theta"

    controller = peslite.Simulation(from_dict(tree)).unit().ctrl
    assert "CurrentLoop[inner]" in controller.graph.nodes
    assert controller._frame_path == "references.theta"


def test_repeated_loop_class_uses_qualified_names_without_type_fields():
    tree = read_tree(EXAMPLES / "gfl-example.pes")
    unit = tree["units"]["vsc"]
    unit["bridge"] = {"model": "averaging"}
    unit["ctrl"] = {
        "loops": {
            "_AffineFeedback[a]": {"gain": 0.25, "bias": 1.0},
            "_AffineFeedback[b]": {"gain": 0.5, "bias": 2.0},
        },
        "connections": {
            "_AffineFeedback[a].x": "_AffineFeedback[b].y",
            "_AffineFeedback[b].x": "_AffineFeedback[a].y",
        },
        "outputs": {
            "u_dq": "_AffineFeedback[a].y",
            "theta": "references.theta",
            "omega": "references.omega",
        },
        "references": {"theta": 0.0, "omega": 2.0 * math.pi * 50.0},
    }

    params = from_dict(tree)
    simulation = peslite.Simulation(params)

    assert set(simulation.unit().ctrl.graph.nodes) == {
        "_AffineFeedback[a]", "_AffineFeedback[b]",
    }
    assert all("type" not in entry
               for entry in simulation.unit().ctrl.graph.describe()["loops"].values())
    written = to_dict(params)["units"]["vsc"]["ctrl"]["loops"]
    assert all("type" not in entry for entry in written.values())


def test_a_declared_loop_outside_the_output_dependency_graph_is_not_constructed():
    tree = read_tree(EXAMPLES / "gfl-example.pes")
    tree["units"]["vsc"]["ctrl"]["loops"]["_AffineFeedback[unused]"] = {
        "gain": 0.0,
        "bias": 0.0,
    }
    simulation = peslite.Simulation(from_dict(tree))

    assert "_AffineFeedback[unused]" in simulation.unit().cfg.ctrl.loops
    assert "_AffineFeedback[unused]" not in simulation.unit().ctrl.graph.nodes
    assert not any(target.startswith("_AffineFeedback[unused].")
                   for target in simulation.unit().ctrl.graph.connections)


def test_power_and_delay_are_functions_with_caller_owned_state():
    assert complex_power(2 + 3j, 4 - 1j) == (2 + 3j) * (4 - 1j).conjugate()
    output, state = unit_delay(2.0, 1.0)
    assert (output, state) == (1.0, 2.0)
    output, state = unit_delay(3.0, state)
    assert (output, state) == (2.0, 3.0)
    assert {"power", "unit_delay"}.isdisjoint(LOOP_TYPES)


def test_enabled_sync_power_filter_requires_a_bandwidth():
    with pytest.raises(ConfigError, match="bandwidth: required when enable is 1"):
        peslite.load(
            EXAMPLES / "gfm-psc-example.pes",
            **{"units.vsc.ctrl.loops.PSC.power_filter.enable": 1},
        )


def test_loop_registration_and_loop_owned_validation():
    class NoParams(Loop):
        type = "test_no_params"

    with pytest.raises(TypeError):
        register_loop_type(NoParams)
    with pytest.raises(ValueError):
        register_loop_type(LOOP_TYPES["psc"])
    params = peslite.load(EXAMPLES / "gfm-psc-example.pes")
    with pytest.raises(ConfigError, match="loops.vi.x_v_pu: must be > 0"):
        params.replace(**{"units.vsc.ctrl.loops.vi": {
            "type": "virtual_admittance", "x_v_pu": 0.0,
        }})
    matching = peslite.load(EXAMPLES / "gfm-matching-example.pes")
    for changes, message in [
        ({"units.vsc.dclink.capacitor": None,
          "units.vsc.dclink.source": {"type": "voltage"}},
         "Matching control needs dclink.capacitor"),
        ({"units.vsc.ctrl.references.vdc_ref_pu": 0.0}, "vdc_ref_pu must be positive"),
    ]:
        with pytest.raises(ConfigError, match=message):
            peslite.Simulation(matching.replace(**changes))


def test_adc_sample_is_the_single_sampled_controller_boundary():
    from peslite.assembly.adc import ADCSample

    assert peslite.ADCSample is ADCSample


def test_control_definitions_runtime_and_assembly_have_distinct_scopes():
    from peslite.assembly.control import ControlGraph, control_profiles
    from peslite.assembly.syntax import UnitTypeSpec
    from peslite.control import DCVoltageControl, VSCController

    assert DCVoltageControl.__module__ == "peslite.control.loops"
    assert VSCController.__module__ == "peslite.control.controller"
    assert ControlGraph.__module__ == "peslite.assembly.control"
    assert not hasattr(UnitTypeSpec, "controller_factory")
    assert {profile.name for profile in control_profiles("vsc")} >= {"gfl", "gfm"}
    assert not {"dc", "current", "open_loop", "phase_shift", "resonant"} & {
        profile.name for profile in control_profiles("vsc")
    }
    assert "dc" in {profile.name for profile in control_profiles("dc_converter")}


@pytest.mark.parametrize("model", ["switching", "pwm_averaging", "averaging"])
def test_srf_pll_bandwidth_and_amplitude_normalisation_share_the_builtin_loop(
        gfl, tmp_path, model):
    params = gfl(**{
        "simulation.t_end": 0.004,
        "simulation.solver.linearisations": 0,
        "units.vsc.bridge.model": model,
        "units.vsc.ctrl.loops.SRFPLL": {
            "bandwidth": 20.0,
            "normalisation": "amplitude",
        },
    })
    simulation = peslite.Simulation(params)
    pll = simulation.unit().ctrl.graph.nodes["SRFPLL"]

    assert pll.cfg.normalisation == "amplitude"
    assert set(pll.get_state()) == {"theta", "integral_pu", "u_g_pu"}
    result = simulation.run(out_dir=tmp_path / model)
    assert np.isfinite(result.states["vsc.ctrl.SRFPLL.theta"]).all()
    assert not result.tripped


def test_control_graph_has_one_typed_boundary_for_inputs_and_outputs(gfl):
    graph = peslite.Simulation(gfl()).unit().ctrl.graph

    assert set(graph.interface.outputs) == {"d_a", "d_b", "d_c", "theta", "omega"}
    assert set(CONTROL_INTERFACE.inputs) == {
        "meas.u_g", "meas.i_c", "meas.u_dc",
        "references.id_ref_pu", "references.iq_ref_pu", "references.theta",
        "references.omega", "references.p_ref_pu", "references.q_ref_pu",
        "references.v_ref_pu", "references.vdc_ref_pu", "references.zero_v_pu",
    }
    assert set(CONTROL_INTERFACE.outputs) == {"u_dq", "theta", "omega"}
    assert set(graph._boundary_sources) == set(CONTROL_INTERFACE.inputs)
    for port, source in graph.outputs.items():
        assert port in graph.interface.outputs
        owner, _, source_port = source.partition(".")
        assert graph.nodes[owner].outputs[source_port] == graph.interface.outputs[port]

    # Without a PLL, theta, omega and the logged dq frame are references; a set event moves the
    # controller's outputs and frame through the same boundary as the loop inputs.
    for model in ("pwm_averaging", "averaging"):
        params = gfl(**{"units.vsc.bridge.model": model})
        loops = {name: loop for name, loop in params.unit("vsc").ctrl.loops.items()
                 if name != "SRFPLL"}
        params = params.replace(**{"units.vsc.ctrl.loops": loops})
        cfg = params.unit("vsc")
        controller = peslite.make_controller(cfg)
        moved = params.replace(**{"units.vsc.ctrl.references.theta": 0.5,
                                  "units.vsc.ctrl.references.omega": 300.0})
        controller.retune(moved.unit("vsc"), ["ctrl.references.theta", "ctrl.references.omega"], 0.0)
        if controller.continuous:
            controller.input.u_g = cfg.base.v_phase_peak + 0j
            controller.set_outputs(0.0)
        else:
            controller(0.0, _sample(
                0.0, cfg.base.v_phase_peak + 0j, 0j, cfg.dclink.vdc_ref,
            ))
        assert (controller.theta, controller.omega) == (0.5, 300.0)
        if controller.continuous:
            assert controller.command_theta == 0.5
        assert controller.v_dq == pytest.approx(np.exp(-0.5j))


@pytest.mark.parametrize("model", ["pwm_averaging", "averaging"])
def test_reference_changes_rewire_graph_outputs_and_frame(gfl, model):
    params = gfl(**{"units.vsc.bridge.model": model})
    loops = {
        name: loop
        for name, loop in params.unit("vsc").ctrl.loops.items()
        if name != "SRFPLL"
    }
    params = params.replace(**{"units.vsc.ctrl.loops": loops})
    cfg = params.unit("vsc")
    controller = peslite.make_controller(cfg)
    moved = params.replace(**{
        "units.vsc.ctrl.references.theta": 0.5,
        "units.vsc.ctrl.references.omega": 300.0,
    })

    controller.retune(
        moved.unit("vsc"),
        ["ctrl.references.theta", "ctrl.references.omega"],
        0.0,
    )
    if controller.continuous:
        controller.input.u_g = cfg.base.v_phase_peak + 0j
        controller.set_outputs(0.0)
    else:
        controller(0.0, _sample(
            0.0, cfg.base.v_phase_peak + 0j, 0j, cfg.dclink.vdc_ref,
        ))

    assert (controller.theta, controller.omega) == (0.5, 300.0)
    if controller.continuous:
        assert controller.command_theta == 0.5
    assert controller.v_dq == pytest.approx(np.exp(-0.5j))


def test_control_ports_have_the_canonical_signal_types():
    signals = (I_AB, V_AB, I_DQ, V_DQ, I, V, ANGLE, FREQUENCY, POWER)

    assert all(isinstance(signal, SignalType) for signal in signals)
    assert len(set(signals)) == 9
    assert {signal for signal in signals if signal.complex_value} == {
        I_AB, V_AB, I_DQ, V_DQ,
    }
    assert not any(hasattr(peslite.control, old) for old in (
        "CURRENT", "VOLTAGE", "DC_VOLTAGE", "POWER_PU", "PQ", "SignalPort",
    ))


def test_pi_owns_tracking_antiwindup_but_not_the_output_limit():
    pi = PI(2.0, 4.0, 0.1)
    intended = pi(2.0, 0.0)
    integrated = pi.integral

    assert intended == pytest.approx(4.4)
    assert integrated == pytest.approx(0.2)
    pi.antiwindup(intended, 1.0)
    assert pi.integral == pytest.approx(integrated + 0.1 * (1.0 - intended) / 2.0)

    disabled = PI(2.0, 4.0, 0.1, antiwindup=False)
    intended = disabled(2.0, 0.0)
    integrated = disabled.integral
    disabled.antiwindup(intended, 1.0)
    assert disabled.integral == integrated


def test_integrator_binds_continuous_or_trapezoidal_sampled_semantics_at_construction():
    sampled = Integrator(0.1, initial=1.0)
    continuous = Integrator(None, initial=1.0)

    assert sampled(2.0) == pytest.approx(1.1)
    assert sampled(4.0) == pytest.approx(1.4)
    assert sampled.value == pytest.approx(1.6)
    assert continuous(2.0) == pytest.approx(1.0)
    assert continuous.value == pytest.approx(1.0)
    assert continuous.derivative == pytest.approx(2.0)


@pytest.mark.parametrize("sample_point,first,second", [
    ("previous", 1.0, 1.2),
    ("midpoint", 1.1, 1.4),
    ("updated", 1.2, 1.6),
])
def test_integrator_sample_point_changes_only_the_returned_state(sample_point, first, second):
    block = Integrator(0.1, initial=1.0, sample_point=sample_point)
    assert block(2.0) == pytest.approx(first)
    assert block(4.0) == pytest.approx(second)
    assert block.value == pytest.approx(1.6)


def test_integrator_limit_bounds_sampled_state_and_continuous_outward_derivative():
    sampled = Integrator(0.1, limit=1.0, sample_point="updated")
    assert sampled(20.0) == pytest.approx(1.0)
    assert sampled.value == pytest.approx(1.0)

    continuous = Integrator(None, initial=1.0j, limit=1.0)
    assert continuous(1.0 + 3.0j) == pytest.approx(1.0j)
    assert continuous.derivative == pytest.approx(1.0)
    continuous.hold()
    assert continuous.derivative == 0j


def _consistent_input(signal, rng):
    if signal.complex_value:
        return complex(*rng.uniform(0.3, 1.0, 2))
    if signal.unit == "rad/s":
        return 2.0 * math.pi * 50.0 * rng.uniform(0.98, 1.02)
    return float(rng.uniform(0.3, 1.0))


@pytest.mark.parametrize("example,name,changes", [
    ("gfl", "SRFPLL", {"kp_pu": None, "ki_pu": None, "bandwidth": 20.0,
                        "normalisation": "amplitude"}),
    ("gfl", "CurrentLoop", {}),
    ("gfl", "DCVoltageControl", {}),
    ("gfm-psc", "PSC", {"k_v": 0.5,
                         "power_filter": {"enable": 1, "bandwidth": 5.0}}),
    ("gfm-psc", "ActiveDamping", {}),
    ("gfm-vsg", "VSG", {"power_filter": {"enable": 1, "bandwidth": 10.0}}),
    ("gfm-dvoc", "DVOC", {"power_filter": {"enable": 1, "bandwidth": 10.0}}),
    ("gfm-matching", "Matching", {"power_filter": {"enable": 1, "bandwidth": 10.0}}),
    ("gfm-psc", "Droop", {"type": "droop", "m_p_pu": 15.7, "n_q_pu": 0.05,
                            "power_filter": {"enable": 1, "bandwidth": 10.0}}),
    ("gfm-psc", "VirtualAdmittance", {"type": "virtual_admittance", "x_v_pu": 0.1,
                                       "r_v_pu": 0.01,
                                       "current_limit": {"enable": 1, "limit_pu": 2.0}}),
])
def test_equation_blocks_match_sampled_state_steps_to_continuous_derivatives(
        example, name, changes):
    params = peslite.load(EXAMPLES / f"{example}-example.pes")
    if name not in params.unit("vsc").ctrl.loops:
        params = params.replace(**{f"units.vsc.ctrl.loops.{name}": changes})
    else:
        params = params.replace(**{
            f"units.vsc.ctrl.loops.{name}.{key}": value for key, value in changes.items()
        })
    unit = params.unit("vsc")
    period = 1e-7
    cfg = replace(unit.ctrl.loops[name], period=period)
    class_name = type(cfg).__qualname__.partition(".")[0]
    loop_type = next(cls for cls in LOOP_TYPES.values() if cls.__name__ == class_name)
    loops = [
        loop_type(cfg, unit, SimpleNamespace(active=True, value=1.0, continuous=continuous))
        for continuous in (False, True)
    ]
    rng = np.random.default_rng(7)
    state = {
        key: (complex(*rng.uniform(0.2, 0.6, 2)) if isinstance(value, complex)
              else float(rng.uniform(0.6, 1.2)))
        for key, value in loops[0].get_state().items()
    }
    inputs = {port: _consistent_input(signal, rng)
              for port, signal in loop_type.inputs.items()}
    for loop in loops:
        loop.set_state(state)

    _outputs, derivatives = loops[1].flow(0.0, inputs)
    loops[0].sample(0.0, inputs)
    stepped = loops[0].get_state()

    assert list(derivatives) == list(state)
    for key, derivative in derivatives.items():
        assert (stepped[key] - state[key]) / period == pytest.approx(
            derivative, rel=1e-4, abs=1e-6
        ), key


def test_continuous_sync_law_holds_its_own_states_before_startup():
    params = peslite.load(EXAMPLES / "gfm-vsg-example.pes", **{
        "units.vsc.bridge.model": "averaging",
        "units.vsc.ctrl.loops.VSG.power_filter.enable": 1,
        "units.vsc.ctrl.loops.VSG.power_filter.bandwidth": 10.0,
    })
    vsg = peslite.Simulation(params).unit().ctrl.graph.nodes["VSG"]
    vsg.startup = SimpleNamespace(active=False, value=0.0)
    vsg.set_state({"dw_pu": 0.01, "p_pu": 0.2})
    _outputs, derivatives = vsg.flow(0.0, {
        "v": 1.0 + 0j, "i": 0.5 + 0j, "u_dc": 1.0,
        "p_ref": 0.5, "q_ref": 0.0, "v_ref": 1.0,
    })

    assert derivatives["theta"] == vsg.w0
    assert derivatives["dw_pu"] == derivatives["v_mag_pu"] == 0.0
    assert derivatives["p_pu"] != 0.0


def test_filter_uses_descending_s_coefficients_and_tustin_for_sampled_control():
    # 10 / (s + 10): Tustin at T=0.1 gives y0=1/3 and y1=7/9 for a unit step.
    sampled = Filter((10.0,), (1.0, 10.0), 0.1)
    continuous = Filter((10.0,), (1.0, 10.0), None)

    assert sampled(1.0) == pytest.approx(1.0 / 3.0)
    assert sampled(1.0) == pytest.approx(7.0 / 9.0)
    assert continuous(1.0) == pytest.approx(0.0)
    assert continuous.derivative == pytest.approx((10.0,))

    with pytest.raises(ValueError, match="must be proper"):
        Filter((1.0, 0.0), (1.0,), 0.1)


def test_dc_voltage_control_owns_its_limit_in_both_execution_modes(gfl):
    sampled = peslite.Simulation(gfl()).unit().ctrl
    continuous = peslite.Simulation(gfl(**{"units.vsc.bridge.model": "averaging"})).unit().ctrl

    assert set(sampled.graph._limits) == {"CurrentLoop"}
    assert continuous.graph._limits == {}
    assert set(continuous._flow_limits) == {"DCVoltageControl"}
    assert (sampled.graph._limits["CurrentLoop"][1].pi
            is sampled.graph.nodes["CurrentLoop"].pi)
    assert (sampled.graph.nodes["DCVoltageControl"].limit.pi
            is sampled.graph.nodes["DCVoltageControl"].pi)
    assert (continuous.graph.nodes["DCVoltageControl"].limit.pi
            is continuous.graph.nodes["DCVoltageControl"].pi)

    # A current-loop set event rebuilds the dq command limit for the new PI, still scaled to the
    # measured DC voltage in the interrupt that applies it (0.6 pu: the command saturates).
    sampled.command(True, 0.0)
    sampled.retune(gfl(**{"units.vsc.ctrl.loops.CurrentLoop.bandwidth": 250.0}).unit("vsc"),
                   ["ctrl.loops.CurrentLoop.bandwidth"], 0.0)
    sampled(0.0, _sample(
        0.0, sampled.p.base.v_phase_peak + 0j, 0j,
        0.6 * sampled.p.dclink.vdc_ref,
    ))
    limit = sampled.graph._limits["CurrentLoop"][1]
    assert limit is sampled._terminal_limit and limit.pi is sampled.graph.nodes["CurrentLoop"].pi
    assert limit.limit == pytest.approx(0.6 * sampled._terminal_limit_scale)
    assert abs(sampled.graph.values["CurrentLoop.u_dq"]) == pytest.approx(limit.limit)

    # A registered loop in the dc_voltage role without the limit observer is wired by its role
    # but neither observed nor counted in the summary.
    loops = dict(gfl().unit("vsc").ctrl.loops)
    period = loops.pop("DCVoltageControl").period
    loops["_UnobservedDCVoltage"] = _UnobservedDCVoltage.Params(gain=1.0, period=period)
    for model in ("pwm_averaging", "averaging"):
        ctrl = peslite.Simulation(gfl(**{"units.vsc.bridge.model": model}).replace(
            **{"units.vsc.ctrl.loops": loops})).unit().ctrl
        assert ctrl.graph.connections["CurrentLoop.id_ref"] == "_UnobservedDCVoltage.current_reference"
        assert ctrl._flow_limits == {}
        assert "id_ref_limit_fraction" not in ctrl.summary()
    # Its period, annotated ``float | None``, accepts null (the controller period) like
    # ``Optional[float]``.
    every_interrupt = gfl().replace(**{"units.vsc.ctrl.loops": loops}).replace(
        **{"units.vsc.ctrl.loops._UnobservedDCVoltage.period": None}).unit("vsc").ctrl
    assert every_interrupt.loops["_UnobservedDCVoltage"].period == every_interrupt.period


def test_averaging_clips_dc_current_reference_and_tracks_antiwindup(gfl):
    ctrl = peslite.Simulation(gfl(**{"units.vsc.bridge.model": "averaging"})).unit().ctrl
    dvc = ctrl.graph.nodes["DCVoltageControl"]
    ctrl.command(True, 0.0, 0.0)
    intended = 2.0 * dvc.maximum
    integral = (intended - dvc.cfg.feedforward) / dvc.ki
    setattr(ctrl.state, "DCVoltageControl.integral", integral)
    ctrl.input.u_dc = ctrl.p.dclink.vdc_ref

    ctrl.set_outputs(0.0)

    assert dvc.raw == pytest.approx(intended)
    assert ctrl.graph.values["DCVoltageControl.current_reference"] == pytest.approx(dvc.maximum)
    derivative = ctrl.rhs(0.0)[ctrl.state_names.index("DCVoltageControl.integral")]
    assert derivative == pytest.approx((dvc.maximum - intended) / dvc.kp)
    assert ctrl.alarms == []
    ctrl.observe_limits(0.0)
    assert ctrl.alarms == ["ID_REF_LIMIT"]


def test_unknown_auxiliary_output_source_is_rejected(gfl):
    params = gfl().replace(**{"units.vsc.ctrl.outputs": {"status": "cc.u_dq"}})
    with pytest.raises(ConfigError, match="ctrl.outputs.status: missing or unknown source"):
        peslite.Simulation(params)


def test_control_imports_only_itself_and_the_solver_kernel():
    allowed = {"control", "defaults", "solver"}
    for path in CONTROL.glob("*.py"):
        imported = set()
        rel = path.relative_to(CONTROL.parent).with_suffix("")
        here = list(rel.parts[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = here[:len(here) - (node.level - 1)]
                target = base + (node.module.split(".") if node.module else [])
                if target:
                    imported.add(target[0])
        assert imported <= allowed, f"{path.name} imports {sorted(imported - allowed)}"
