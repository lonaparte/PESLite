"""Read, validate and assemble installed PESLite addons."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib import import_module, invalidate_caches
from pathlib import Path
from pkgutil import iter_modules
from types import MappingProxyType, ModuleType
from typing import Callable, Iterable, Mapping
import json
import tomllib
import warnings


_CATEGORIES = {"control": "control", "component": "components", "function": "functions"}
PROJECT_ADDONS = "PESaddons"
_INSTALLATIONS = frozenset(("standard", "full"))
_REQUIRED_FIELDS = frozenset(("version", "installation", "dependencies", "summary", *_CATEGORIES))
_FIELDS = _REQUIRED_FIELDS | {"simulation_reader", "reports"}


@dataclass(frozen=True)
class AddonSpec:
    """One addon and the categories in which it provides a module."""

    name: str
    version: str
    installation: str
    dependencies: tuple[str, ...]
    summary: str
    control: bool = False
    component: bool = False
    function: bool = False
    simulation_reader: bool = False
    reports: tuple[str, ...] = ()

    def module(self, category: str) -> str | None:
        """Return the convention-based module name for one present category."""
        return self.name if getattr(self, category) else None


def _identifier(value, where: str) -> str:
    if not isinstance(value, str) or not value.isidentifier() or value.startswith("_"):
        raise RuntimeError(f"{where} must be a public Python identifier")
    return value


def _version(value, where: str) -> str:
    if not isinstance(value, str):
        raise RuntimeError(f"{where} must use major.minor.patch")
    parts = value.split(".")
    if len(parts) != 3 or any(not part.isdecimal() for part in parts):
        raise RuntimeError(f"{where} must use major.minor.patch")
    return value


def _dependency_order(specs: Mapping[str, AddonSpec]) -> tuple[str, ...]:
    """Return one deterministic dependency-first order and reject cycles."""
    ordered: list[str] = []
    active: set[str] = set()
    complete: set[str] = set()

    def visit(name: str) -> None:
        if name in complete:
            return
        if name in active:
            raise RuntimeError(f"addon dependency cycle includes {name!r}")
        active.add(name)
        for dependency in specs[name].dependencies:
            visit(dependency)
        active.remove(name)
        complete.add(name)
        ordered.append(name)

    for name in specs:
        visit(name)
    return tuple(ordered)


def _load() -> tuple[Mapping[str, AddonSpec], tuple[str, ...]]:
    path = Path(__file__).parents[1] / "addons" / "addons.toml"
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    specs: dict[str, AddonSpec] = {}
    for raw_name, raw in data.items():
        name = _identifier(raw_name, "addon name")
        if not isinstance(raw, dict):
            raise RuntimeError(f"{name} must be an addon table")
        missing = _REQUIRED_FIELDS - set(raw)
        unknown = set(raw) - _FIELDS
        if missing:
            raise RuntimeError(f"{name} is missing fields {sorted(missing)}")
        if unknown:
            raise RuntimeError(f"{name} has unknown fields {sorted(unknown)}")
        categories = {}
        for category in _CATEGORIES:
            present = raw[category]
            if not isinstance(present, bool):
                raise RuntimeError(f"{name}.{category} must be true or false")
            categories[category] = present
        simulation_reader = raw.get("simulation_reader", False)
        if not isinstance(simulation_reader, bool):
            raise RuntimeError(f"{name}.simulation_reader must be true or false")
        if simulation_reader and not categories["function"]:
            raise RuntimeError(f"{name}.simulation_reader requires a function module")
        if not any(categories.values()):
            raise RuntimeError(f"{name} must declare at least one addon category")
        installation = raw["installation"]
        if installation not in _INSTALLATIONS:
            raise RuntimeError(f"{name}.installation must be standard or full")
        summary = raw["summary"]
        if not isinstance(summary, str) or not summary.strip():
            raise RuntimeError(f"{name}.summary must be nonempty")
        dependencies = raw["dependencies"]
        if not isinstance(dependencies, list) or len(set(dependencies)) != len(dependencies):
            raise RuntimeError(f"{name}.dependencies must be a list without duplicates")
        reports = raw.get("reports", [])
        if not isinstance(reports, list) or (reports and not categories["function"]):
            raise RuntimeError(f"{name}.reports must be a list of function addon entry points")
        specs[name] = AddonSpec(
            name=name,
            version=_version(raw["version"], f"{name}.version"),
            installation=installation,
            dependencies=tuple(
                _identifier(item, f"{name}.dependencies") for item in dependencies
            ),
            summary=summary.strip(),
            simulation_reader=simulation_reader,
            reports=tuple(_identifier(key, f"{name}.reports") for key in reports),
            **categories,
        )
    for spec in specs.values():
        missing = set(spec.dependencies) - specs.keys()
        if missing:
            raise RuntimeError(f"{spec.name} depends on unknown addons {sorted(missing)}")
        if spec.installation == "standard":
            full = [name for name in spec.dependencies if specs[name].installation == "full"]
            if full:
                raise RuntimeError(f"standard addon {spec.name} depends on full addons {full}")
    frozen = MappingProxyType(specs)
    return frozen, _dependency_order(frozen)


ADDONS, _ORDER = _load()


class AddonUnavailableError(ImportError):
    """An addon module declared by the manifest is not installed."""


def import_addon(name: str, category: str) -> ModuleType:
    """Import one declared addon module through its category convention."""
    try:
        spec = ADDONS[name]
        package = _CATEGORIES[category]
    except KeyError as exc:
        raise KeyError(f"unknown addon or category: {exc.args[0]}") from None
    module = spec.module(category)
    if module is None:
        raise ValueError(f"addon {name!r} has no {category} module")
    qualified = f"peslite.addons.{package}.{module}"
    try:
        return import_module(qualified)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == qualified or qualified.startswith(exc.name + ".")):
            raise AddonUnavailableError(
                f"addon {name!r} is unavailable in this installation"
            ) from None
        raise


def _installed(category: str, select: Callable[[AddonSpec], bool] = lambda _spec: True):
    """Yield selected installed modules of one category in dependency order."""
    _CATEGORIES[category]
    for name in _ORDER:
        spec = ADDONS[name]
        if spec.module(category) is None or not select(spec):
            continue
        try:
            yield name, import_addon(name, category)
        except AddonUnavailableError:
            continue


def import_category(category: str) -> tuple[ModuleType, ...]:
    """Import installed modules of one category in dependency order."""
    return tuple(module for _name, module in _installed(category))


@cache
def _simulation_io():
    """Separate suffix-based formats from fallback readers in one discovery pass."""
    readers, formats = [], {}
    for name, module in _installed("function", lambda spec: spec.simulation_reader):
        reader = getattr(module, "read_simulation", None)
        if not callable(reader):
            raise RuntimeError(f"simulation-reader addon {name!r} must define read_simulation")
        suffix = getattr(module, "SUFFIX", None)
        if suffix is None:
            readers.append(reader)
        elif suffix == ".pes" or suffix in formats:
            raise RuntimeError(f"duplicate simulation format: {suffix}")
        else:
            formats[suffix] = module
    return tuple(readers), MappingProxyType(formats)


def simulation_readers() -> tuple[Callable[[str, Path], Mapping[str, object] | None], ...]:
    """Fallback readers for files without a dedicated format."""
    return _simulation_io()[0]


def simulation_formats() -> Mapping[str, ModuleType]:
    """Installed formats that read and write a dedicated file suffix."""
    return _simulation_io()[1]


def _import_modules(package: str, paths: Iterable[str]) -> tuple[ModuleType, ...]:
    """Import public project-local modules from one addon category."""
    prefix = f"{package}."
    names = sorted(
        info.name for info in iter_modules(paths, prefix)
        if not info.name.rsplit(".", 1)[-1].startswith("_")
    )
    return tuple(import_module(name) for name in names)


@cache
def register_installed() -> None:
    """Register installed control and component addons."""
    import_category("control")
    import_category("component")


def _merge_path(package: ModuleType, directory: Path) -> bool:
    """Append one real directory to a package search path, once."""
    if not directory.is_dir():
        return False
    resolved = str(directory.resolve())
    if resolved not in package.__path__:
        package.__path__.append(resolved)
    return True


def project_directory(simulation_file: str | Path) -> Path:
    """Return where one simulation file's project-local addons live: beside it."""
    return Path(simulation_file).resolve().parent / PROJECT_ADDONS


def register_project(simulation_file: str | Path) -> tuple[ModuleType, ...]:
    """Register project-local addons beside one simulation file."""
    root = project_directory(simulation_file)
    if not root.is_dir():
        return ()

    addons = import_module("peslite.addons")
    invalidate_caches()
    _merge_path(addons, root)

    locations = []
    for category, name in _CATEGORIES.items():
        directory = root / name
        if not directory.is_dir():
            continue
        package = import_module(f"peslite.addons.{name}")
        _merge_path(package, directory)
        if category != "function":
            locations.append((package, directory))

    imported = []
    for package, directory in locations:
        imported.extend(_import_modules(package.__name__, (str(directory),)))
    return tuple(imported)


@dataclass
class Report:
    """One prepared section of a simulation report."""
    finish: Callable
    signals: bool = False
    observe: Callable | None = None
    times: Iterable[float] = ()
    watch: tuple[str, ...] = ()


def report_settings(path: Path) -> dict:
    options = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(options, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return options


def prepare_reports(params, requests: Iterable[str]) -> dict[str, Report]:
    """Resolve named sections without importing unrelated function addons."""
    providers = {}
    for spec in ADDONS.values():
        for key in spec.reports:
            if key in providers:
                raise RuntimeError(f"duplicate report provider for {key!r}")
            providers[key] = spec.name
    selections = {}
    for request in (item for group in requests for item in group.split(",")):
        key, separator, value = request.partition(":")
        if key not in providers:
            raise ValueError(f"unknown report {key!r}; available: {', '.join(providers)}")
        if separator and not value:
            raise ValueError(f"{key}: empty report selection")
        selections.setdefault(key, []).append(value or None)

    reports = {}
    for key, values in selections.items():
        addon = providers[key]
        reason = f"{addon} addon is unavailable for {key}"
        try:
            provider = getattr(import_addon(addon, "function"), key, None)
        except AddonUnavailableError:
            provider = None
        except ModuleNotFoundError as exc:
            if not (exc.name and exc.name.startswith("peslite.addons.")
                    and exc.name.rsplit(".", 1)[-1] in ADDONS[addon].dependencies):
                raise
            provider = None
            reason = f"{key} requires {exc.name}"
        if not callable(provider):
            warnings.warn(f"--report: {reason}; skipping this section", RuntimeWarning, stacklevel=2)
            continue
        try:
            reports[key] = provider(params) if values == [None] else provider(params, *values)
        except (OSError, ValueError, TypeError) as exc:
            selected = ", ".join(f"{key}:{value}" if value else key for value in values)
            raise ValueError(f"{selected}: {exc}") from exc
    return reports


def write_report(path: Path, sections: Mapping) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sections, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def run_reports(sim, reports: Mapping[str, Report], *, name: str, strict: bool = False, **options):
    """Share one simulation and isolate errors at the report callback boundary."""
    observers = {key: report for key, report in reports.items() if report.observe is not None}
    sections = {}

    def failed(key, exc):
        if strict:
            raise exc
        sections[key] = {"status": "error", "error": str(exc)}
        warnings.warn(f"--report: {key}: {exc}", RuntimeWarning, stacklevel=2)

    def observe(t, states, read_values, **metadata):
        upcoming = []
        for key, report in observers.items():
            if key in sections:
                continue
            try:
                requested = report.observe(sim, t, states, read_values, **metadata)
                if requested is not None:
                    upcoming.append(requested)
            except Exception as exc:
                failed(key, exc)
        return min(upcoming, default=None)

    if observers:
        watch = tuple(dict.fromkeys(k for r in observers.values() for k in r.watch))
        if watch and not strict:
            from ..solver.model import ConfigError
            try:
                sim.watch_values(sim.p.simulation.initial.t, {}, names=watch)
            except ValueError as exc:
                raise ConfigError(f"--report: {', '.join(observers)}: {exc}") from exc
        options.update(observe=observe, times={t for r in observers.values() for t in r.times},
                       observe_values=watch)
    result = sim.run(name=name, **options)
    for key, report in reports.items():
        if key not in sections:
            try:
                sections[key] = report.finish(result)
            except Exception as exc:
                failed(key, exc)
    files = ()
    if result.out_dir is not None:
        files = (write_report(result.out_dir / f"{name}_report.json", sections),)
        result.files.extend(files)
    return sections, files
