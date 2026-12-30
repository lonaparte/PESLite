# Grid Code Testing

The `grid_code` addon checks a three-phase converter against limits you specify. Each test
requires the selected unit to remain untripped. Choose the disturbances, time windows and
thresholds from the grid code applicable to your installation.

## Check one simulation

| Selection | Checks |
| --- | --- |
| `--report=grid_code` | Bundled `grid_code_defaults.json` |
| `--report=grid_code:all` | Bundled defaults and all installed grid-code profiles |
| `--report=grid_code:ieee_1547_1_2020` | One named profile |
| `--report=grid_code:requirements.json` | A file in the current directory |

A name with or without `.json` selects a local file first, then a bundled profile.
Use an explicit path such as `./requirements.json` to require a local file.
The bare flag and `:all` always use bundled files.

Repeat the flag to check several profiles in one run. Supply the disturbances in your case.
For multiple units, include a file containing `{"unit": "vsc"}` to select the unit.

```bash
peslite case.pes --report=grid_code:ieee_1547_1_2020 --report=grid_code:ieee_2800_2_2026
```

In `case_report.json`, read the following fields under `grid_code`:

- `standards` groups selected voltage, frequency and phase-angle ride-through checks by
  IEEE 1547.1-2020 and IEEE 2800.2-2026. Each entry gives the source, clause, test conditions
  and observed result or the reason for an inconclusive result.
- `checks` contains the selected engineering limits. When defaults and standards run together,
  `response` compares operating points and estimates residual oscillations after the last
  matched disturbance. `measurement` lists the tolerances used to match disturbances.

The profiles follow [CodeSim's interpretation](https://github.com/NoClassDefError/codesimpy/blob/177cc2a4c4eeff70bdd754a3cff60ad22099a7cb/core/compliance.py)
of selected clauses. A pass covers the listed checks only and does not certify compliance.
Unobserved conditions remain `inconclusive`, including 60 Hz frequency tests on a 50 Hz case.

## Supply custom checks

Save the following example
as `requirements.json` in the current directory and adjust the unit, time windows and limits.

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
