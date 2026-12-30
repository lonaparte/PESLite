# List of Addons

PESLite addons extend the core registries or provide optional functions without adding dispatch to
the simulation loop. `peslite` installs the standard addons; `peslite-full` adds the full addons.

Function addons use explicit module imports:

```python
from peslite.addons.functions.plotting import plot_csv
from peslite.addons.functions.online_analysis import small_signal
```

Component and control addons register their implementations when parameters are constructed, so
simulation files use their component types and loop classes directly.

| Addon | Version | Categories | Installation | Dependencies | Purpose |
| --- | --- | --- | --- | --- | --- |
| `reference_signals` | 0.1.0 | function | standard | — | [Reference signals](Reference-Signals.md) from tables, expressions, PRBS, multitones and chirps. |
| `magcomponent` | 0.1.0 | component | standard | — | [Magnetic components and compensated links](Magnetic-Components.md). |
| `magport` | 0.1.0 | component, function | full | `magcomponent` | [External magnetic data and field reconstruction](Magnetic-Components.md#magport-addon). |
| `magcircuit` | 0.1.0 | component, function | full | `magcomponent`, `magport` | [Nonlinear magnetic circuits and linear reduction](Magnetic-Components.md#magcircuit-addon). |
| `spice` | 0.1.0 | function | standard | — | [SPICE-style netlist import and export](SPICE-Support.md). |
| `debug` | 0.1.0 | function | standard | `offline_analysis`, `online_analysis`, `reference_signals` | [Simulation diagnostics and `.pesdbg` execution](Debugging.md). |
| `mpc` | 0.1.0 | control | standard | — | [Model predictive control](Model-Predictive-Control.md) with continuous or finite control sets. |
| `online_analysis` | 0.1.0 | function | standard | — | [Online analysis](Online-System-Analysis.md) of stability, operating points, response and energy. |
| `offline_analysis` | 0.1.0 | function | standard | `injection` | [Offline analysis](Offline-System-Analysis.md) of frequency response, port matrices and loop gain. |
| `injection` | 0.1.0 | component | standard | — | [Series-voltage and shunt-current injection](Offline-System-Analysis.md#physical-port-injection). |
| `grid_code` | 0.1.0 | function | standard | `offline_analysis`, `online_analysis` | [Grid-code tests](Grid-Code-Testing.md) of converter terminal response and protection. |
| `thermal` | 0.1.0 | component, function | standard | — | [Thermal networks, components, losses and reports](Thermal-Analysis.md). |
| `thermalport` | 0.1.0 | component | full | `thermal` | [External thermal models](Thermal-Analysis.md#thermal-networks). |
| `plotting` | 0.1.0 | function | standard | — | [Waveform plotting](Plotting.md) from completed results. |
| `legacy_yaml` | 0.1.0 | function | standard | — | Legacy YAML simulation-file compatibility. |

Project-local addons use the same category modules under a sibling `PESaddons/` directory; see
[Project Workspace](Project-Workspace.md).
