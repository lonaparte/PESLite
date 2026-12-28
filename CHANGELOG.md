# Changelog

## Unreleased

- Added adaptive exponential integration and automatic switching between DP45 and exponential
  steps in Python and generated C++.
- Fixed missing Jacobian terms for circuits with signal feedback and reduced redundant work
  at independent converter boundaries.
- Added a [static web edition](docs/Graphical-Interface.md#web-edition) with Python and
  WebAssembly execution, live results and local downloads.
- Updated the GUI to use the PESLite palette and logo assets.
- `peslite export --wasm` builds a standalone WebAssembly simulator with the WASI SDK.
  Add `--run` to execute it with Node.js.
- Standalone C++ simulations support table-driven controller references, series voltage injection
  and shunt current injection.
- `peslite export --run` reuses compiled programs across case names and adjustable parameter
  changes, streams large parameter sets through standard input and supports Windows executable paths.
- Generated C++ supports builds without exceptions and rechecks RK4 stability after parameter changes.
- Reduced compilation memory use for shared expressions and reused implicit solver factorizations.
- Corrected diode transition timing and source rates across circuit models.
- CLI JSON results list repeated warnings once per command. The graphical interface refreshes
  the file tree when a simulation finishes.
- Removed unused netlist convenience methods, factorization counters and solver-specific evaluation
  counters; `n_rhs` remains the common solver workload metric.
- The VS Code extension opens `.pesdbg` plans through the same read-only preview and shared Python
  validation used by the Web workbench; the file protocol no longer carries unused edit metadata.
- Event changes due at one boundary are reconciled through one `apply_changes(changes, boundary)`
  protocol, whether one or several changes are due.
- Fast protection refreshes selected plant outputs after a held input changes at the same instant.
- Native interface names use the same ASCII grammar in Python and the browser preview, and a
  doubled single quote no longer exposes a quoted `#` as a comment.
- Delay histories return no derivative outside their committed interpolation bracket, including
  a non-finite query time.
- Added the `spice` addon for reading, writing and previewing SPICE-style netlists.
  Use `peslite convert` to convert between `.pes` and `.cir` files.
- Behavioral electrical sources now carry total-rate declarations into the netlist. Stateful
  black boxes and nonlinear magnetic laws therefore retain series-inductor and parallel-capacitor
  dynamics instead of treating a recorded source value as constant in time.
- Magnetic-circuit laws can publish material loss from solved branch flux and flux rate through
  the ordinary magnetic-component and thermal-coupling signals.
- Confirmed bridge and diode transitions can apply semiconductor switching-energy impulses to
  restartable thermal states and reports without inferring edges from sampled signals.
- Unified constant-inductance magnetic models on the ordinary netlist path, reduced nonlinear
  magnetic circuits with a damped Newton solve, rejected multi-winding sampled-law extrapolation
  and removed the redundant native-export cleanup lifecycle.
- Radau reuses one shifted solve for each complex conjugate stage pair, and generated C++ implicit
  solvers assemble their group and interface factors without a full stage-expanded matrix.
- Full-model and multirate evaluation share one straight-line operation lowering, and grouped RHS
  programs write derivatives directly without per-subsystem Python dispatch and scatter loops.
- Native simulation parsing now keeps interface source as plain text while parameter loading,
  resolved output, C++ export and GUI diagnostics share one direct syntax boundary.
- Added reusable GUI preview layout, orthogonal routing, drag-and-drop, event timeline and local
  workbench modules; dragged positions live only in a temporary cache that is deleted on close.
- Plain YAML parameter domains no longer use `@`, and named or unconnected unit views are assembled
  consistently in the circuit preview.
- Standardized the graphical interface naming as `peslite.gui`, `GUIService` and `peslite-gui`
  across source, packaging and release automation.
- Moved MPC algorithms, converter loops and native export support into the control addon,
  leaving only the reusable native-loop adapter interface in the core runtime.
- Held inputs enter the generated equations as Python scalars. A NumPy scalar from a bridge
  command made every derivative and output evaluation of an averaged converter run NumPy scalar
  arithmetic, with the same results.
- A circuit value published to several records is evaluated once per output stage, and equal
  published expressions share one evaluation.
- C++ export shares each symbolic network elimination between the output stages that trace it.
- RK4 stability checks use a balanced spectral-radius bound over declared transformer-ratio ranges,
  allowing covered modes to skip repeated matrix construction and eigendecomposition without
  changing the exact fallback decision.
- Frozen transformer-ratio modes create their compiled topology only when it is actually required.
- Reduced per-interval overhead by bypassing inactive conduction planning and accepted-step
  observers and by keeping common scalar ratio and limiting operations on their scalar paths.
- Native mode tables now add entries from independent device clusters instead of enumerating their
  Cartesian product, while source and transformer branches choose the cheaper whole or partitioned
  trace from measured tracing work.
- Charge and flux projections use their independent KKT blocks for jump and impulse tolerances;
  native loss selection and physical-network caching reuse the same mode decomposition.

## 0.5.1

- Added continuous- and finite-control-set MPC current loops through the ordinary control graph,
  with explicit modulation nodes, constrained prediction, full weight matrices, deterministic work
  limits, fallback and runnable DC and three-phase examples.
- Unified exact circuit-mode stability checks across Python, C++ and all circuit models, corrected
  native dense-LU pivoting and identifier substitution, and added accepted-step commutation checks.
- Reused sparse network factors, low-rank transformer-ratio updates, output rows, structural stage
  dependencies and impulse analysis while keeping small network solves dense.
- Allowed a multirate inner group to select one implicit or adaptive method, refreshed device
  equations after same-boundary command changes and reported multistep solver notes.

## 0.5.0

- Added `run`, `validate`, `inspect` and `export` commands with a shared strict JSON result envelope,
  stable lifecycle status and exit codes. Optional wall-time and RHS limits stop at existing event
  boundaries, close streamed histories and retain partial results.
- Unified physical components on assembly-time `NetworkPlan` translation. Custom electrical
  components can now register one frozen parameter dataclass whose `network()` declaration creates
  ports, zero-initialized states and the primitives shared by every circuit model.
- Added fixed-step trapezoidal and fifth-order Radau IIA integration. Electrical components now
  declare one netlist source compiled as direct scalar device equations, dense per-mode state
  equations or a sparse factorized modified nodal system. Time integrators consume all three
  representations through the same model interface.
- Reused exact netlist blocks and assembly mode identities in Python implicit Jacobians, and reduced
  Python Radau Newton solves from one stage-expanded system to one shifted state system per stage.
  Fixed Python explicit methods hand numerically unstable linear modes to the same Radau path at the
  configured boundaries.
- Replaced isolated helper circuits for externally governed current states and losses with a physical
  behavioral current port and a node-free dissipation primitive shared by every circuit model.
- Reused the lossless transformer primitive for averaged one-way bridge transfer, restoring Boost
  polarity and power conservation. Generated circuit stages now discard unused equations and
  inline the same scalar output expressions for every circuit model.
- Deferred unused ratio-dependent network factorization, cached symbolic hashes and skipped empty
  diode work. Adaptive solvers retain the last full warm-start step, automatic stiffness detection uses
  a conservative Jacobian bound, and native CSV histories use one buffered writer.
- Added `peslite create` with simulation, component and controller templates that follow the ordinary
  project workspace and add-on discovery rules.
- Allowed bus objects without implicit shunt capacitance while retaining the same named connection,
  measurement and optional passive-device interfaces.
- Split the Python distribution into composable `peslite-core`, `peslite`, `peslite-gui` and
  `peslite-full` packages under the same `peslite` import namespace. The default package adds the
  built-in add-ons and examples; the full package adds the GUI and ONNX support.
- Updated release automation to build, verify and publish all four distributions behind one approval,
  and set the minimum supported Python version to 3.10.1.

## 0.4.0

- Added single-phase AC network sources through ordinary scalar power ports and assembly-time
  electrical-domain constraints on inherently AC or DC terminals. Also made ADC window integration
  follow the configured physical sampling grid, and added open-loop duty control, the traceable
  `ModeSequence` add-on and an energy-closure helper, with runnable Buck and WPT examples.
- Discovered retained C++ parameters from the ordinary schemas and recorded component construction,
  removing the separate small device-parameter whitelist. Numerical physical/control parameters,
  derived defaults, initialization and energy coefficients now share their normal parameter paths;
  structural/history-layout changes remain checked specializations.
- Reused assembled component output, derivative and energy equations during native export,
  preserving subclass hooks and unilateral-current clamping. Native algebraic loops now match
  the scalar secant solve and fail explicitly on nonconvergence. Export preserves construction
  factories and rejects replacements it cannot reproduce instead of silently substituting defaults.
- Shared AC current/impedance equations across sampled and continuous control. Native loop tracing
  uses numeric carried diagnostics without guessing optional-state semantics; RK coefficients
  come from the existing tables and actual solver object, and local diode step limits are
  generated directly. Native loop resets share simultaneous state updates with sampled control,
  preserve declared runtime values, and use the same storage in sampled and continuous modes.
- Shared plant synchronization and unit initialization between Python execution and native export,
  including same-time held-input changes. Native sensing refreshes observations only when state
  changes require it. Unit parameters use one common-field schema and reuse their derived DC base;
  frequency-history buffers and converter measurement objects are allocated only when needed.
- Added independent shunt/series resistor loads on named Unit ports, assembly-time measurement
  selection and shared RMS statistics/protection. Load-resistance steps and optional RMS windows
  use the ordinary event, ADC, protection and native-export paths without a WPT-specific runtime.
- Reduced optional RMS overhead by sharing ADC channel reads, caching reported values and
  refreshing only integration endpoints after native bridge transitions. Sampling clocks,
  integration rules and protection thresholds are unchanged. Continuous-mode RMS initialization
  now synchronizes physical outputs before seeding the first integration interval.
- Added SS and LCC-LCC WPT power-feedback examples using the existing converter graph, ADC window,
  PI/filter/limit blocks and resonant modulation. Modulation-amplitude and phase feedback share one
  law; optional measured power is averaged after multiplication, not after separate channel means.
- Bound scalar power measurement to the actual external electrical terminal, enabled optional
  inputs only for active control paths, and shared measurement adaptation across control entry
  points. Phase control translates its signed command to a nonnegative limiting interval and back,
  preserving the shared limiter and PI anti-windup without angle wrapping.
- Aligned C++ reference changes with actual event actions and refreshed continuous measurement logs
  after model synchronization, including open-loop controllers with non-loading measurement inputs.
- `peslite --help` names the bundled `gfl-example` as the case run without an argument.
- Added an open `DCConverter` unit using the shared `UnitParams`, control graph, bridge simulation
  forms and solver infrastructure, with Buck, Boost and single-inductor Buck-Boost examples.
- Added `HalfBridge` and `FullBridge` topologies and composed them with switching, PWM-period
  averaging and ideal averaging behavior.
- Added natural CCM/DCM operation, dedicated diode-conduction handling and matching standalone C++
  export without adding device behavior to the generic integrators.
- Shared converter lifecycle behavior through `Unit` with `VSC` and `DCConverter` assemblies, and
  consolidated DC-link and capacitor voltage regulation as `DCVoltageControl`. PESLite versions
  below 1.0 may make interface changes in any `0.x.x` release.
- Control-loop entries now use registered class names directly without duplicate `type` fields;
  repeated classes use `ClassName[label]`. Assembly constructs only loops in the controller-output
  dependency graph.
- Power calculation, coordinate transforms and unit delay are shared functions rather than
  registered loop nodes. A synchronization law owns its optional power-filter state, and a loop
  using `unit_delay` explicitly owns and passes the previous sample.
- Added one commutation protocol to the diode-conduction stage: a subsystem stays in its discrete
  state while `commutation_margin()` is nonnegative and switches in `commutate(t)` at the instant
  located by a bracketed search on the solver's step map; scheduled instants end steps exactly and the
  subsystem's own states are written back. Margins are checked every fixed step or adaptive
  `max_step` (which must then be finite). A Zeno guard rejects endless commutation at one
  instant; windowed multirate groups and Imperix hardware export reject commutating models.
- A multirate group rejects different ratios: all fast subsystems share one substep ratio and all
  windowed subsystems one window ratio, instead of silently using the finest substep and the
  shortest window.
- Added diode full-bridge rectifiers (`upper_controlled: 0`, `lower_controlled: 0`) without
  controller or PWM. A blocked bridge applies its connected terminal's hold voltage, so discontinuous
  conduction follows from the circuit; optional `parallel_capacitance` requires positive
  `on_resistance`.
  Diode full-bridge rectifiers accept no protection criterion and must be an explicit `full_bridge`.
  Independent means/RMS measurements reuse the ADC without constructing a controller.
  A controlled bridge with blocked gates still applies its zero state and now reports it.
- Unified the compensated WPT links in one model: `ss`, `lcc`, the new `lcc_s` and `ss_multi`
  (N coupled series-series modules), with negative mutual inductance, every capacitor voltage as
  a link output and the ESR of LCC shunt capacitors.
- Added square-wave phase-shift modulation (`ctrl.type: phase_shift` on a full bridge, switching
  model): width, phase, frequency and mode registers on the ordinary register path, a continuous
  angle axis, in Python and standalone C++. The common `pwm.pattern_sync: interval | pulse`
  policy preserves complete switching pulses for carrier comparison and phase-shift modulation;
  its state is constructed only for `pulse` and is restored on continuation.
  Modulators may define their own registers
  (and carry optional controller outputs as further registers); owners may declare
  `angle_state_names` for loop maps.
- Merged the scalar feedback loops into one law with power, voltage and current measurements and
  modulation, phase and frequency commands; `PowerControl` and `PhasePowerControl` are unchanged.
- Added switch-controlled capacitors on `ss`, `lcc` and `lcc_s` links, with common or alternating
  MOSFET gate pulses and intrinsic body-diode conduction, current or bridge synchronisation,
  and optional controller commands through the ordinary bridge registers. They reuse the common
  commutation framework, with summary diagnostics and capacitor discharge loss in the energy table.
- Completed standalone C++ lowering of generic commutations, component state projections and
  controllerless Units, including independent ADCs, restart state, diagnostics and discharge loss.
  Auxiliary scalar control outputs use the ordinary register path across modulation types.
- Added the experimental Imperix ELF exporter with explicit ADC/PWM bindings and optional builds
  through the configured official SDK.
- Added the optional small-signal stability addon and `--report`, which writes a
  `small_signal_stability` section to `<name>_report.json`.
- Added `ctrl.offset` and `meas.offset`; an independently clocked ADC holds a restartable sample.
- Bound events to explicit writable variables, including `<section>.<object>.connected`; `connect`
  and `disconnect` are shorthand for those commands.
- Custom events declare writes through `variables(event, params)`; `apply()` is rejected.
- Names need only be unique within their top-level section, while event targets remain unambiguous.
- Imperix export rejects an explicit `ctrl.offset` or `meas.offset`: hardware timing comes from
  the binding file's `sampling_phase` on the CLK0 grid.
- Added `BlackBoxSubsystem` for stateless, continuous or discrete array-valued callables, including
  optional ONNX Runtime adapters, ordinary energy declarations and shared event phases.

## 0.3.0

- Unified one- and multi-terminal electrical elements behind the `Terminal` contract, with
  numbered `busN`, voltage and current ports and construction-time current-direction handling.
- Added shared sampled/continuous `Integrator`, `PI` and transfer-function `Filter` blocks, typed
  controller connections and controller-owned output limits with sampled tracking anti-windup.
- Organised add-ons into automatically discovered `control` and `components` extension
  packages plus an optional `functions` package; a `PESaddons` directory beside a simulation file
  contributes the same project-local extension paths.
- Added voltage-adaptive PLL and distributed R-L/G-C cable add-ons, together with simulation-file
  examples that run under switching, PWM-period-averaged and ideal averaged bridge models.
- Added a general C++ fallback for pure numerical custom component outputs, state equations,
  energy equations and public signals while retaining specialised lowering for built-in parts.
- Documented the project workspace, custom component/controller construction and current C++
  export boundary.

## 0.2.3

- Added an optional `peslite.addons` plotting function and `--plot` post-processing interface for
  recorded simulation waveforms.
- Added IEEE single/double-column vector PDF output with LaTeX/Computer Modern styling, direct plot
  options and automatic seconds, milliseconds or microseconds on the time axis.
- Matplotlib remains an optional dependency, is imported only for plotting and is not included in
  exported C++ simulators.

## 0.2.2

- Added the complete user documentation under `docs/` for Read the Docs.
- Added automatic synchronization from `docs/` to the GitHub Wiki.
- Added strict documentation validation for pull requests.
- No simulation behavior changes.

## 0.2.0

- The default per-unit bridge model is now `pwm_averaging`. The mutually exclusive run presets
  select `switching + fixed/RK4`, `pwm_averaging + fixed/RK4` or
  `averaging + adaptive/DP45`; `--set` overrides a preset, and a preset overrides the file.
- Ideal `averaging` now integrates controller states and instantaneous measurements with the plant
  ODE and directly drives the controlled voltage-source bridge. ADC, control-interrupt,
  computation and PWM timing values remain loadable but are silently ignored in this mode, so one
  configuration can be reused by all three CLI model selections.
- Model assembly automatically detects algebraic port loops, reduces each strongly connected
  group to feedback variables and solves it during derivative evaluation. Continuous controllers
  therefore read the actual DC terminal voltage without substituting the capacitor state or
  requiring per-case loop ordering. Direct feedback between continuous custom control loops is
  likewise detected and solved, while acyclic controllers retain a single-pass path.
- Bundled examples use the default PWM-period-averaged bridge and a fixed solver step of 25 us.
- `simulation.output.record_every` controls controller-log decimation; the former
  `ctrl_every` name is removed.

## 0.1.4

### The controller as a block (#1)

- A converter controller is now one closed sampled block. Each interrupt gives it an ADC
  `Measurement`; it returns duty ratios, PWM enable, start-up completion and synchronization
  estimates. Connect/disconnect events reach it only as `command(run, ramp)`, so it no longer
  reads the plant, protection state or absolute event schedule.
- `Startup` owns only the controller's run/ramp state and interrupt count; loops apply its ramp
  value to their own references. Its states are `<unit>.ctrl.startup.run`, `.ramp` and `.steps`.
  Integrating loops hold while stopped, and grid-forming laws track the terminal voltage before
  starting.
- PWM starts blocked. Its enable travels with the duty ratios in the active and shadow registers
  (`<unit>.pwm.on`, `<unit>.pwm.shadow.on`); there is no plant-derived start-up duty and no separate
  pending register.
- One `Protection` subsystem owned by `Unit` contains every protection decision and the sole trip
  latch. Its fast over-current path checks plant phase current at switching/load instants and acts
  even during start-up; its voltage, frequency, DC-voltage and ROCOF paths run on ADC/controller
  samples; the unit arms them when `Startup` reports that start-up is complete. Every trip
  blocks gates, opens the AC terminal and disconnects the DC source permanently.
- A unit acts on the continuous model only through the run's `Plant` interface. At a coincident
  instant all units protect first, all sample next, and all actuate last, so sampling is independent
  of unit registration order.
- All trip, alarm and protection statistics now come from the unit's protection subsystem. Its
  timer states use `<unit>.prot.*`; the controller has no protection states. The split-bound
  linearisation keeps start-up counters and PWM modes fixed.
- `Scenario` remains only a read-only projection of connection events. Bridge power equations and
  model-specific actuation timing now share one bridge boundary; Unit and Simulation do not own
  PWM register/load ordering.
- ADC window selection is one channel list (`meas.average`: `u_g`, `i_c`, `u_dc`) instead of a
  coupled AC switch plus a special `meas.u_dc` switch; accumulator states use matching names such
  as `<unit>.meas.x_u_g`.
- Removed `UnitScenario`, controller access to scenarios, `initial_duty`, `align_startup`,
  `fast_check`, the separate `OvercurrentComparator`, `Measurement.fault`, `ControlOutput.tripped`,
  `ControlOutput.trip_cause`, `control.protection` and the compatibility `ctrl.update()` entry point.

### Digital control timing and continuation (#4)

- Each converter owns its control-interrupt, PWM-load and ADC timer grids. A control result is
  written to its sole PWM shadow register at its interrupt and becomes eligible for an active-register
  load after `ctrl.computation`; `pwm.update` selects valley-only or valley-and-peak loads.
- PWM state paths are `<unit>.pwm.d_*` for the active compare registers and
  `<unit>.pwm.shadow.d_*` for the shadow registers. Computation progress is derived from the saved
  time and timer grid; there is no separate queue, `pending`, `ready` or configurable delay step.
- Runs start at `simulation.initial.t` and end at `simulation.t_end` exactly. Continuing from a
  state-table row restores PWM registers, computation progress, timer positions and ADC averaging
  windows. An oversampled ADC continues from an interrupt because its intermediate samples are not
  states.
- Each averaged ADC channel keeps one window accumulator (`<unit>.meas.x_*`); the redundant
  absolute integral and window-opening copy (`x_*_open`) are removed.
- All enabled result histories are streamed directly to their final CSV files in batches of 1000
  rows instead of accumulating in RAM. `simulation.solver.write_length` changes that batch size;
  Python result columns read those final files on demand and are not part of the write path.
- Repeated port-Hamiltonian energy audits use a precompiled topology and run at the first, final
  and every `simulation.solver.phs_check_step`-th snapshot (1000 by default).
- With `simulation.output.states: 0`, only the terminal state row is retained for
  `final_states()`. Disabled energy output keeps the energy summary checks but no energy history.
- Controller logs consistently use the abbreviation: `r.ctrl`, `ctrl.<unit>.csv` and
  `simulation.output.record_every`; the old full-word interfaces are removed.

### Per-unit bridge models (#3)

- The bridge model is selected independently for each converter. A unit uses exact switching by
  default; `units.<u>.bridge.model: pwm_averaging` holds the active duty ratios continuously until
  the next PWM register load. Different units in the same system may use different models.
- `--pwm-averaging` selects PWM averaging for every unit, takes precedence over `--set` of
  `bridge.model`, and uses the `-pwm-averaging` output-directory suffix.
- PWM averaging keeps the timer, active/shadow registers, computation eligibility and
  single/double update timing of switching and supports fixed/adaptive solvers and
  asynchronous/synchronous PWM. The former solver-time-step averaging mode and its `over`
  parameter are removed.
- `units.<u>.bridge.model: averaging` and CLI `--averaging` select a separate ideal controlled
  voltage source with continuous controller equations and no sampled/PWM timing machinery.
  Controller dynamic states are ordinary ODE states; there are no `<unit>.bridge.*` delay states.
  `--averaging` uses the `-averaging` result suffix and is mutually exclusive with
  `--pwm-averaging`.

### Progress bar and watched quantities (#3)

- `simulation.progress: {enable, watch}` replaces `simulation.progress_every`.
  `--progress` enables the display; repeatable `--watch NAME` arguments, including
  comma-separated names, replace the file's watch list.
- Watched names may be state-table columns, plant/controller result columns, state aliases, or a
  complex state without `.re`/`.im` to report its magnitude. State paths are entity-first, with no
  `plant.*` domain. Unknown names report the known set at the first progress update, and observing
  values does not change the simulation trajectory.

### Packaging and verification

- Runtime states use entity-first paths: `<entity>.*`, `<unit>.ctrl.*`, `<unit>.pwm.*` and
  `<unit>.meas.*`; global solver bookkeeping remains `solver.*`. Unit configuration uses the same
  abbreviations under `units.<unit>.ctrl` and `units.<unit>.meas`; old functional-first state names
  and the `control`/`measurement` configuration keys are not aliases.
- PWM register states use `<unit>.pwm.d_*` and `<unit>.pwm.shadow.d_*`; timing is derived rather
  than exposed as clock, queue or generic `delay.*` states.
- Project version is 0.1.4. The root `examples/` directory remains data-only, keeps the
  `*-example.pes` names and is included in the wheel. The PEP 639 `AGPL-3.0-only` metadata is
  unchanged.
- Added Issue #3 acceptance coverage for every bundled file under all three bridge models,
  mixed-model systems, CLI precedence and output paths, solver/PWM compatibility, progress values,
  aliases, complex magnitudes and run invariance.

## 0.1.2

### Issue #2 simulation-file and event model

- Simulation files now keep `initial` and `output` under `simulation`; output-period settings are
  part of `simulation.output`. Parameter names follow the SI/no-suffix and per-unit/`_pu`
  convention, switches resolve to 0 or 1, and derived defaults continue to follow `--set` and
  `Params.replace` changes. `peslite.dumps()` returns and `peslite.dump()` writes complete resolved
  files.
- One top-level `events` mapping provides `connect`, `disconnect` and `set`. Target names are
  unique across buses, branches, sources, units and elements. Runtime paths are validated after
  every `set`, and custom event types can be registered with `register_event_type`.
- Components support connection changes and parameter retuning. Controllers retain their named
  state when their parameters change. The built-in `load` element is an event-capable series R-L
  load, and custom element types can be registered with `register_element_type`.
- Every event time is an exact integration boundary. User solvers may implement `settle()` and
  `parameters_changed()`; multirate runs preserve their window grid after an early event boundary.
  Disconnected converters pause control, and tripped converters remain disconnected.

### Output, examples and packaging

- State, control-signal and summary names use the same SI/per-unit convention as inputs.
  Controller states use `<unit>.ctrl.<state>`. Missing events are `None`/JSON `null`, switches
  are 0 or 1, and alarms, port-Hamiltonian defaults and energy problems are lists.
- Results save the fully resolved configuration as `simulation.pes`; `peslite inspect --resolved` prints the same
  representation, and both resolved and result-saved files can be run again.
- The single root `examples/` directory contains only YAML-format `*-example.pes` files. They are
  included in the wheel and remain discoverable by the installed CLI. Custom Python examples are
  executable tests instead of files under `examples/`.
- Project version is 0.1.2. The existing PEP 639 `AGPL-3.0-only` metadata is retained.

### Verification

- Added migration and acceptance coverage for parameter resolution, output semantics, events,
  protection, R-L loads, registered custom types, fixed/adaptive/multirate/user solvers, exact
  event boundaries, continuation, resolved-file reruns and installed-wheel example discovery.

## 0.1.1

### Package layout

- The repository is laid out as a PyPI package: `pyproject.toml`, the package in `src/peslite/`,
  the tests in `tests/` (`python -m pytest`; `pip install -e ".[test]"` installs pytest), and
  bundled simulation files in the root `examples/` directory. That directory contains only
  YAML-format `*-example.pes` files. The command is
  `peslite` after installation; names such as `peslite gfl-example` resolve from the installed
  wheel, while other files are given by path. `peslite.py` and the former Python example scripts
  are removed. The release workflow runs the tests before building and checks the packaged examples.
- The package is `__init__.py` and four parts, each module with one role:

  | Part | Module | Role | Was |
  |---|---|---|---|
  | `components` | `network` | three-phase source, R-L branch, bus | `power.source`, `power.network` |
  | | `converter` | bridge, dc link | `power.converter`, `power.dclink` |
  | | `adc` | sampling, averaging window, oversampling, and their timing | `sensing`, part of `simulation` |
  | | `pwm` | PWM peripheral: publications, computation delay, carrier, modulators | `modulation.modulators`, `firmware.delay`, part of `simulation` |
  | `control` | `loops` | what each loop type computes | `control.*` (8 modules), `params.loops`, part of `params.schema` |
  | | `protection` | trip and alarm criteria | `protection.relay` |
  | | `modulation` | output stage: voltage command to duty ratios, limiter, anti-windup | `modulation.methods`, `firmware.limiter`, part of `assembly.unit` |
  | | `controller` | the controller as one block: interface, the loop network (wiring by typed ports, order, clocks, held values), gfl/gfm wiring, `UniteType` | `control.graph`, `assembly.protocols`, part of `assembly.unit` |
  | | `blocks` | transforms, filters, timers | `firmware.blocks`, `firmware.transforms` |
  | `assembly` | `params` | the file's parameters: classes, pu bases, construction from a mapping, reading and writing the files | `params.schema`, `params.base`, `params.io` |
  | | `validate` | checks across sections | `params.validate` |
  | | `events`, `unit`, `system` | event time functions, a converter unit, the network as one model | `assembly.*` |
  | `solver` | `model` | subsystems connected into one model; named states | `phs.model`, `phs.states`, `phs.containers`, part of `phs.protocols` |
  | | `energy` | energy declarations and accounting | `phs.energy`, part of `phs.protocols` |
  | | `integrators`, `multirate` | the solver interface and the integrators | `phs.solvers`, part of `phs.protocols` |
  | | `splitbound` | error estimate of a multirate split | `phs.splitbound` |
  | | `simulation` | the run, what it produces (records, result files) and the command line | `simulation`, `results` |

  The controller imports only the solver's kernel; the components import the controller's interface
  (`Measurement`, `ControlOutput`) and transforms; the assembly builds a system of both; the run
  (`solver.simulation`) runs what the assembly built. A test checks this.
- A loop type is one class (`peslite.control.Loop`): its parameters (`Params`), typed ports, role
  in the default wiring, update and named states. It replaces the pairs of an algorithm class and
  its adapter (`SRFPLL` and `PLLLoop`, `CurrentController` and `CCLoop`, ...) and the second registry
  of parameter classes (`params.loops.LOOP_SCHEMAS` beside `control.loops.LOOP_TYPES`); a parameter
  class is no longer split between a base in the schema and a loop class. The grid-forming laws
  share `SyncLaw`, which does their frame, setpoints and outputs.
  - `register_loop_type(cls)` registers a class (a class decorator); the default `gfl`/`gfm`
    wiring places a loop by its class's `role`, so a registered type takes the place of the built-in
    one of its role. `loop_overrides` is removed. The loop network (`ControlGraph`, now in
    `control.controller`) knows no particular loop.
  - A loop type's own checks are in its `Params` (`virtual_admittance`: `x_v_pu > 0`; `unit_delay`:
    no `initial_pu` for an angle or frequency).
- The controller is `UniteType` with its loop network, its protection and its output stage
  (`OutputStage`, was `ConverterFirmware`, which also held the protection and the scaling to pu);
  `UniteType(cfg, scenario, ...)` and `make_controller(cfg, scenario)` take the unit's scenario.
- A unit's ADC and PWM keep their own timing (samples, averaging window, publications, switching
  instants) and the PWM its duty ratios; the event loop no longer copies them into a bookkeeping
  object of its own. `Unit.pwm` holds the modulator and the computation delay (were `Unit.modulator`,
  `Unit.delay`), `Unit.adc` the sampler (were `Unit.measure`, `open_window`, `seed_window`,
  `accumulate`, `phase_currents`, `Unit.window`, `Unit.T_avg`, `T_s`, `T_samp`).
- A simulation file is read in one pass: each section's SI/pu inputs are converted where it is
  built, on the bases in force there (was a second walk over the file before the construction).
- Code that was written twice is written once: the RK stage arithmetic of the fixed-step and
  multirate solvers (`TABLEAUS`, `combine`, `stage_state`), the construction of a single-rate
  integrator (`integrator`, used by `make_solver` and the multirate windows), the check of a
  multirate step (`parse_step`, used by the solver and the validation), the multirate split's groups
  (`MultirateSolver.groups`, used by the energy check), `Re(e conj(f))` (`energy.re_product`), the
  walk along the carrier comparison, the four timed protection criteria,
  the reading of YAML and JSON files, the high-pass filter (a `LowPass1`), the check of the
  controller's input (once, where it is scaled to pu).
- Removed, having no use: `GFMParams`, `PSCParams`, `PLLParams`, `CurrentLoopParams`,
  `DCVoltageLoopParams`, `DroopParams`, `VSGParams`, `DVOCParams`, `MatchingParams` (the loop
  types' `Params`), `control.make_law`, `CurrentController.from_bandwidth`, `SyncOutput`,
  `SynchronizationLaw`, `UnitLike`, `SystemLike`, `SampledCarrier`, `Model.verify_energy`,
  `.defaulted`, `.undeclared`, `energy.verify`, `.declared`, `.default_spec`, `states.is_unset`,
  `transforms.rotate`, `.power`, `System.trip`, `.breaker_open`, `.breakers`, `Unit.presets`,
  `UnitParams.L`/`R`/`C`, `Params.L`/`R`/`C`, `DCBase.L`/`R`, `MultirateSolver.inner_names`,
  `.outer_names` and the `theta_seed` input of the synchronization laws.
- The results of a simulation file are unchanged: bit for bit on the bundled files and on the
  other settings (bridge models, averaging windows, oversampling, delays, synchronous PWM,
  multirate splits, adaptive solvers, trips, restarts).

### Simulation file parameters (#2)

- `initial` and `output` are inside `simulation`; the former `simulation.log` fields are now
  `simulation.output.period` and `simulation.output.ctrl_every`.
- Parameter names follow the SI/pu convention (no suffix for SI and `_pu` for per unit).
  `measurement.window_s`, current-loop `bw_hz`, VSG `h_s` and dVOC `kappa_rad` are now
  `window`, `bandwidth`, `h` and `kappa`.
- Protection criteria, the power measurement filter and the virtual-admittance current limit use
  nested `enable` switches. Switches are accepted and written as 1 (on) or 0 (off).
- Defaults derived from the system base, PWM frequency or nominal frequency continue to follow
  those values through `--set` and `Params.replace`; explicitly supplied values remain fixed.
- `meta` contains optional text-only `title` and `description` fields.
- `peslite.dumps` returns and `peslite.dump` writes a complete resolved simulation file.
  Run results contain this file as `simulation.pes`, and `peslite inspect FILE --resolved` prints it.

### Unified event model (#2)

- Source and unit-specific event blocks are replaced by one top-level `events` mapping. Built-in
  event types are `connect`, `disconnect` and `set`; an event which acts on one object names it
  with `target`.
- Event types can be registered with `peslite.register_event_type`. A custom event owns its frozen
  parameter dataclass and an `apply(event, system, t)` method, and is parsed and validated like a
  built-in event.
- Names are unique across buses, branches, sources and units. Event targets, times and each
  target's connect/disconnect sequence are checked while the simulation file is loaded.
- `Scenario`, `UnitScenario` and `SourceScenario` describe connection ramps and source parameters
  over time. Each unit carries its targeted events in time order.
- A `set` event may change only declared runtime paths. Events are applied in time and file order
  to the values left by preceding events; the complete parameter tree is rebuilt and validated
  after every event. `Params.changes` exposes the resulting parameters and canonical SI paths.

### Event-capable components (#2)

- Network branches, sources, buses, converter units and DC sources expose connection or retuning
  operations. `System.switch()` and `System.apply()` route checked events to the affected parts and
  refresh their energy declarations after parameter changes.
- Control-reference changes take effect at the next controller update. A changed loop is rebuilt
  from its new parameters while retaining its named state and runtime counters; protection settings
  can be retuned without replacing the controller.
- The new top-level `elements` mapping contains typed circuit elements. `load` is the built-in
  series R-L load to ground; custom types register with `peslite.register_element_type` and declare
  their own parameter dataclass, buses, subsystems and optional event operations.
