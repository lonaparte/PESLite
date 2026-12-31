# Grid Code Testing

The `grid_code` addon checks recorded three-phase terminal signals and protection status.
Define disturbances in the [simulation timeline](Events-Timeline.md).

## Select checks

```bash
peslite case.pes --report=grid_code
```

| Selection | Checks |
| --- | --- |
| `grid_code` | Bundled `grid_code_defaults.json` |
| `grid_code:all` | Bundled defaults and all installed standards |
| `grid_code:ieee_1547_1_2020` | Named profile |
| `grid_code:requirements.json` | Custom file |

Names with or without `.json` resolve locally first. Use `./` to require a local file.
Repeat `--report` to combine profiles. For multiple units, include a file specifying
the unit, e.g. `{"unit": "vsc"}`.

## Custom limits

`requirements.json`

```json
{
  "unit": "vsc",
  "checks": {
    "terminal_voltage": {"signal": "v", "start": 0.86, "end": 0.89, "minimum": 0.85},
    "recovered_power": {"signal": "p", "start": 0.93, "end": 0.95, "minimum": 0.25, "maximum": 0.35}
  }
}
```

Use voltage or current magnitude (`v`, `i`) or injected power (`p`, `q`) in pu on the unit base.
Limits apply to the preceding cycle mean. Allow one nominal cycle before `start`.
Times are absolute seconds. Set `target` for [step response metrics](Online-System-Analysis.md).

## Results

In `case_report.json`, `grid_code.checks` contains engineering limits and measurements.
`standards` groups ride-through checks by standard and clause. With defaults and standards
selected together, `response` compares operating points and estimates residual oscillations
after the last matched disturbance.

A trip or limit violation gives `fail` without changing the simulation exit code.
Missing data or unmatched test conditions give `inconclusive`. A `pass` covers the listed
checks only.

The IEEE grid code profiles are based on similar implementations in [CodeSimPy](https://github.com/NoClassDefError/codesimpy).

## Python

Use `evaluate` on a recorded result or `run` to compare cases in `output/grid/report.json`.

```python
import peslite
from peslite.addons.functions.grid_code import Limit, run

baseline = peslite.load("examples/demos/gfl-demo.pes")
dip = baseline.replace(**{
    "events.dip": {"type": "set", "t": 1.84, "set": {"sources.grid.v_pu": 0.95}},
    "events.restore": {"type": "set", "t": 1.89, "set": {"sources.grid.v_pu": 1.0}},
})
report = run({"baseline": baseline, "dip": dip}, unit="vsc",
             checks={"voltage": Limit("v", 1.86, 1.89, minimum=0.85)},
             out_dir="output/grid")
```

Use `grid_strength` to set SCR and X/R and `settle` to restart from a confirmed operating point.
