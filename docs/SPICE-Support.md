# SPICE Support

The `spice` addon reads and writes SPICE-style `.cir` netlists. The standard `peslite`
installation includes the addon. Run `peslite gfl-example2.cir` to try the netlist version
of `gfl-example.pes`.

## Create and convert files

```bash
peslite create case.cir
peslite run case.cir
peslite convert case.cir
peslite convert case.pes copy.cir
```

The first conversion writes `case.pes`. The second writes `copy.cir`. Conversion generates
the circuit view from the connections and discards comments and custom views.

## Write a netlist

Start with a title and end with `.end`. Node `0` denotes ground. Use a leading `+` to continue
the previous line.

```text
Grid with a resistive load
.options sbase=1meg vbase=400 freq=50 units=si
Cpcc pcc 0 100u
Xgrid pcc 0 source l=1m r=0.1
Xload pcc 0 resistor r=10
.simulation solver.dt=10u
.tran 10u 0.02
.end
```

| Card | Meaning |
|---|---|
| `.options sbase=… vbase=… freq=…` | System base. Use `units=pu` for per-unit R, L and C values. |
| `R<name> <a> <b> <r>` | Resistor between two nodes. |
| `L<name> <a> <b> <l> R=<r>` | Inductor with optional series resistance. |
| `C<name> <bus> 0 <c>` | Shunt capacitance. Use `.bus <name>` for other bus settings. |
| `X<name> <bus> 0 <model>` | PESLite source, unit or element. For two terminals, use `X<name> <a> <b> <model>`. |
| `.param name=value` | Define a constant for use in expressions such as `{2 * load}`. |
| `.event <name>`, `.signal <name>` | Define an event or reference signal. |
| `.simulation` | Set simulation parameters, including the solver step and output period. |
| `.tran tstep tstop` | Set the stop time to `tstop`. With `.simulation`, `tstep` is ignored. |
| `.meta` | Case metadata. |

Use `key=value` pairs for [simulation parameters](Simulation-Files.md) and dots for nested
fields, such as `ctrl.type=gfl`.

## Import limits

Without `.simulation`, the reader uses CodeSim conventions. It combines matching R and L
cards across the same nodes into a series branch and uses `tstep` as the output period.
An `Infbus` source must feed the network through one R-L branch.

The addon supports a subset of SPICE syntax. Subcircuits, PWL references and other
CodeSim device models are unsupported.
