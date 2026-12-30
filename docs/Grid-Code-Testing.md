# Grid Code Testing

The `grid_code` addon checks a three-phase converter against limits you specify. Each test
requires the selected unit to remain untripped. Choose the disturbances, time windows and
thresholds from the grid code applicable to your installation.

## Check one simulation

```bash
peslite case.pes --report=grid_code
```

The addon uses its bundled `grid_code_defaults.json` to check terminal voltage for a single unit.
The limits are illustrative. For a case with multiple units, specify `unit` in a custom file.

Save the following example as `requirements.json` in the current directory and adjust the
unit, time windows and limits for your case.

```json
{
  "unit": "vsc",
  "checks": {
    "terminal_voltage": {"signal": "v", "start": 0.86, "end": 0.89, "minimum": 0.85},
    "recovered_power": {"signal": "p", "start": 0.93, "end": 0.95, "minimum": 0.25, "maximum": 0.35}
  }
}
```

```bash
peslite case.pes --report=grid_code:requirements.json
```

The command records terminal signals and writes the verdict under `grid_code` in
`case_report.json`. Define disturbances in the simulation file. A failed limit is a test
result and does not change the simulation exit code.

## Compare a voltage dip with a baseline

Run this example from the PESLite repository root.

```python
import peslite
from peslite.addons.functions.grid_code import Limit, run, settle

params = peslite.load("examples/gfl-example.pes", **{
    "units.vsc.bridge.model": "averaging",
    "units.vsc.dclink.source.i_pu": 0.3,
    "units.vsc.ctrl.loops.DCVoltageControl.feedforward": 0.3,
    "events.connect_vsc.t": 0.0,
    "events.connect_vsc.ramp": 0.05,
    "simulation.t_end": 0.95,
})
ready = settle(params, 0.8, out_dir="output/pretest")
dip = ready.replace(**{
    "events.dip": {"type": "set", "t": 0.84, "set": {"sources.grid.v_pu": 0.95}},
    "events.restore": {"type": "set", "t": 0.89, "set": {"sources.grid.v_pu": 1.0}},
})
report = run({"baseline": ready, "dip": dip}, unit="vsc", checks={
    "terminal_voltage": Limit("v", 0.86, 0.89, minimum=0.85),
    "recovered_power": Limit("p", 0.93, 0.95, minimum=0.25, maximum=0.35),
}, out_dir="output/grid")
print(report["dip"]["status"])
```

These limits are illustrative. `settle` checks the operating point before returning a restart
configuration. Event and measurement times remain absolute in seconds. To vary grid strength,
apply `grid_strength(params, "vsc", "grid", scr=5, xr=10)` before settling each operating point.
Use ordinary [set events](Events-Timeline.md) for frequency and phase steps or reference changes.

## Read the results

Each case has its own simulation directory. The combined `report.json` includes the measured
extrema, first observed violation time and trip details. To check a recorded run directly,
use `evaluate(result, unit="vsc", checks=...)` with plant signals enabled.

| Signal | Terminal quantity in pu on the unit base |
| --- | --- |
| `v` | Voltage magnitude |
| `i` | Current magnitude |
| `p` | Injected active power |
| `q` | Injected reactive power |

Each bound applies to the mean over the preceding nominal grid cycle at the window boundaries
and recorded samples in between. Allow a full cycle before the first check. Set `target` on a
limit to include [step response metrics](Online-System-Analysis.md) from the window start.

A trip or a violated limit gives `fail`. Missing measurements, insufficient time coverage or
an interrupted run without a confirmed violation give `inconclusive`. A `pass` applies only to
the specified checks and recorded resolution.
