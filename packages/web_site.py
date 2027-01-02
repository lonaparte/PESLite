"""Build a static site that runs PESLite in the browser.

Run ``python packages/web_site.py site`` with build and npm installed to serve the
wheels and frontend from this checkout. To load the matching release from PyPI,
build the GUI first and pass ``--peslite pypi``. The browser downloads Pyodide,
Clang and the WASI runtime from the sources configured in web_site.toml.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
from functools import cache
from pathlib import Path
from zipfile import ZipFile

import distributions

ROOT = distributions.ROOT
GUI = ROOT / "src/peslite/gui"
WEB = GUI / "web"
FRONTEND = GUI / "web_dist"
SETTINGS = Path(__file__).with_suffix(".toml")

# Every setting with its type, and what a value of each type must be.
SETTING_TYPES = {
    "sources": {"pyodide": str, "pyodide-version": str, "python-index": str, "clang": str,
                "wasi-shim": str},
    "python": {"install": str, "on-demand": list},
    "browser": {"database": str, "open-first": str, "compiled-programs-mib": int,
                "results-interval-ms": int},
}
SETTING_RULES = {
    str: ("a non-empty string", bool),
    int: ("an integer above 0", lambda value: value > 0),
    list: ("a list of non-empty strings",
           lambda value: all(type(item) is str and item for item in value)),
}


# ------------------------------------------------------------------------------- settings
def load_settings(path: Path = SETTINGS) -> dict:
    """The settings file, checked: every setting is present, of its type and usable."""
    def refuse(message: str):
        raise SystemExit(f"{path}: {message}")

    try:
        settings = tomllib.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        refuse(f"not a readable settings file: {exc}")
    if set(settings) != set(SETTING_TYPES):
        refuse(f"the tables must be exactly {sorted(SETTING_TYPES)}")
    for table, keys in SETTING_TYPES.items():
        values = settings[table]
        if not isinstance(values, dict) or set(values) != set(keys):
            refuse(f"[{table}] must set exactly {sorted(keys)}")
        for key, kind in keys.items():
            description, usable = SETTING_RULES[kind]
            if type(values[key]) is not kind or not usable(values[key]):
                refuse(f"[{table}] {key} must be {description}")
    urls = settings["sources"]
    for key in ("pyodide", "clang", "wasi-shim"):
        try:
            urls[key].format(version="")
        except (KeyError, IndexError, ValueError):
            refuse(f"[sources] {key} may hold no placeholder but {{version}}")
    for key in ("pyodide", "clang", "wasi-shim", "python-index"):
        if not urls[key].startswith("https://"):
            refuse(f"[sources] {key} must be an https URL")
    if not urls["pyodide"].endswith("/"):
        refuse("[sources] pyodide must be a directory URL that ends in /")
    python = settings["python"]
    try:
        _chain, packages = distributions.dependencies(python["install"])
    except KeyError as exc:
        refuse(f"[python] install: {exc.args[0]}")
    if not set(python["on-demand"]) <= set(packages):
        refuse(f"[python] on-demand must name packages that {python['install']} requires: "
               f"{sorted(packages)}")
    return settings


@cache
def _npm_versions() -> dict[str, str]:
    """The versions of the npm packages that package-lock.json beside the workers pins."""
    packages = json.loads((WEB / "package-lock.json").read_text("utf-8"))["packages"]
    return {name.removeprefix("node_modules/"): entry["version"]
            for name, entry in packages.items() if name}


def sources(settings: dict) -> dict[str, str]:
    """Where the browser downloads Pyodide, Clang and the WASI runtime from."""
    table, npm = settings["sources"], _npm_versions()
    return {
        "pyodide": table["pyodide"].format(version=table["pyodide-version"]),
        "clang": table["clang"].format(version=npm["@yowasp/clang"]),
        "wasiShim": table["wasi-shim"].format(version=npm["@bjorn3/browser_wasi_shim"]),
    }


def _fetch_json(url: str, accept: str = "application/json"):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": accept}),
                                timeout=60) as response:
        return json.load(response)


def pyodide_packages(pyodide: str) -> set[str]:
    """The names of the packages that the Pyodide distribution at this URL has built."""
    return set(_fetch_json(f"{pyodide}pyodide-lock.json")["packages"])


# ------------------------------------------------------------------------------- PESLite
def _project_version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]


def _released(name: str, version: str, index: str) -> str | None:
    """The URL of the package index's wheel of ``name`` at exactly ``version``, if it has one."""
    try:
        files = _fetch_json(f"{index.rstrip('/')}/{name}/",
                            "application/vnd.pypi.simple.v1+json").get("files", [])
    except (OSError, ValueError):
        return None
    prefix = f"{re.sub(r'[-_.]+', '_', name)}-{version}-"
    return next((item["url"] for item in files if item.get("filename", "").startswith(prefix)
                 and item["filename"].endswith(".whl")), None)


def requirements(settings: dict, peslite: str, chain: list[str], target: Path) -> list[str]:
    """The wheels of the chain that the browser loads, dependencies first: the URLs of a release
    on the index, or the paths of wheels written below ``target``."""
    if peslite == "pypi":
        version, index = _project_version(), settings["sources"]["python-index"]
        wheels = [_released(item, version, index) for item in chain]
        missing = [item for item, wheel in zip(chain, wheels) if wheel is None]
        if missing:
            raise SystemExit(f"{index} has no wheel of {', '.join(missing)} {version}: release "
                             "it first, or build with --peslite source")
        return wheels
    distributions.build(target, names=chain, sdist=False)
    return [path.relative_to(target).as_posix()
            for name in chain for path in (target / name).glob("*.whl")]


def _demos(chain: list[str], target: Path) -> list[str]:
    """Copy the simulation files and debug plans that the distributions install as demos."""
    names = []
    for path in sorted(distributions.data_files(chain)):
        if path.suffix in (".pes", ".cir", ".pesdbg"):
            name = path.relative_to("examples").as_posix()
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, target / name)
            names.append(name)
    return names


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _constant(path: Path, name: str):
    """The literal that a Python source file assigns to a name, without importing the file."""
    for node in ast.parse(path.read_text("utf-8")).body:
        if isinstance(node, ast.Assign) and name in (target.id for target in node.targets
                                                      if isinstance(target, ast.Name)):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{path} assigns no {name}")


# ------------------------------------------------------------------------------- site
def _frontend(site: Path, wheel: Path | None) -> None:
    """Write the GUI frontend as the site's root: as a GUI wheel holds it, or as built here."""
    if wheel is None:
        if not (FRONTEND / "index.html").is_file():
            raise SystemExit("the GUI frontend is not built: run `npm ci && npm run build` "
                             "in src/peslite/gui/ui")
        shutil.copytree(FRONTEND, site)
        return
    prefix = "peslite/gui/web_dist/"
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith(prefix) and not name.endswith("/"):
                path = site / name.removeprefix(prefix)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))


def _digest(directory: Path, config: dict) -> str:
    """A digest of a build's files and settings that is the same whenever they are: of a wheel,
    what its members hold, whatever the dates in the archive."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        if path.suffix == ".whl":
            with ZipFile(path) as archive:
                for name in sorted(archive.namelist()):
                    digest.update(name.encode() + b"\0" + archive.read(name))
        else:
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _replaced(html: str, old: str, new: str) -> str:
    if html.count(old) != 1:
        raise SystemExit(f"the frontend's index.html does not hold {old} exactly once")
    return html.replace(old, new)


def build(out: Path, settings: dict, peslite: str = "source") -> dict:
    out = out.absolute()
    previous = out / "version.json"
    if out.is_symlink() or ROOT.is_relative_to(out.resolve()) or out.exists() and not (
        previous.is_file() and (out / ".nojekyll").is_file()
        and (out / json.loads(previous.read_text("utf-8")).get("app", "") / "config.mjs").is_file()
    ):
        raise SystemExit(f"{out} is not a site that this script wrote: it is not replaced")
    chain, packages = distributions.dependencies(settings["python"]["install"])
    origins, browser = sources(settings), settings["browser"]
    on_demand = settings["python"]["on-demand"]
    missing = sorted(set(packages) - pyodide_packages(origins["pyodide"]))
    if missing:
        raise SystemExit(f"{origins['pyodide']} has no build of {', '.join(missing)}, which "
                         f"{chain[-1]} requires")
    toolchain = f"@yowasp/clang@{_npm_versions()['@yowasp/clang']} wasm32-wasip1"
    with tempfile.TemporaryDirectory(prefix="peslite-site-") as temporary:
        # The page's own code and data change with every build; a new directory name keeps a
        # browser from mixing cached files of two builds.
        staging = Path(temporary) / "app"
        staging.mkdir()
        for source in distributions.selections()["peslite-gui"]:
            path = ROOT / source
            if path.is_relative_to(WEB) and path.suffix in {".mjs", ".wasm", ".bin"}:
                target = staging / path.relative_to(WEB)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        install = requirements(settings, peslite, chain, staging)
        demos = _demos(chain, staging / "examples")
        if browser["open-first"] not in demos:
            raise SystemExit(f"[browser] open-first names no demo: {browser['open-first']}")
        config = {
            **origins, "requirements": install,
            "packages": [name for name in packages if name not in on_demand],
            "onDemand": on_demand, "demos": "./examples/", "toolchain": toolchain,
            "results": _constant(ROOT / "src/peslite/defaults.py", "DEFAULT_OUTPUT_DIRECTORY"),
            "database": browser["database"], "openFirst": browser["open-first"],
            "compiledProgramsBytes": browser["compiled-programs-mib"] * 1024 * 1024,
            "resultsIntervalMs": browser["results-interval-ms"],
            "logCharacters": _constant(GUI / "host.py", "LOG_CHARACTERS"),
        }
        config["version"] = _digest(staging, config)
        (staging / "examples/manifest.json").write_text(
            json.dumps({"version": config["version"], "files": demos}, indent=1), "utf-8")
        (staging / "config.mjs").write_text(
            "// Written by packages/web_site.py: this build's sources and settings.\n"
            + "".join(f"export const {key} = {json.dumps(value)};\n"
                      for key, value in config.items()), "utf-8")
        site = Path(temporary) / "site"
        _frontend(site, staging / install[-1] if peslite == "source" else None)
        app = f"app-{config['version']}"
        staging.rename(site / app)

        index = site / "index.html"
        html = index.read_text("utf-8")
        html = _replaced(html, '<meta name="peslite-token" content="__PESLITE_TOKEN__">',
                         f'<meta name="peslite-host" content="browser">\n'
                         f'  <meta name="peslite-runtime" content="{app}/">')
        html = _replaced(html, "<title>PESLite Workspace</title>",
                         "<title>PESLite · in your browser</title>")
        html = _replaced(html, '<div id="root"></div>', '<div id="root"></div>\n  <noscript>PESLite '
                         'runs in your browser and needs JavaScript.</noscript>')
        index.write_text(html, "utf-8")
        (site / ".nojekyll").write_text("", "utf-8")  # GitHub Pages: serve every file as it is
        info = {"peslite": _project_version(), "commit": _commit(), "app": app,
                "python": {"from": peslite, "install": install}, "sources": origins,
                "toolchain": toolchain, "browser": browser, "demos": len(demos),
                "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (site / "version.json").write_text(json.dumps(info, indent=1) + "\n", "utf-8")
        if out.exists():
            shutil.rmtree(out)
        shutil.move(site, out)
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="site directory to write; replaces a site there")
    parser.add_argument("--peslite", choices=("source", "pypi"), default="source",
                        help="install PESLite from wheels of this checkout (default) or its "
                             "release on the package index")
    parser.add_argument("--settings", type=Path, default=SETTINGS,
                        help="settings file (default: web_site.toml next to this script)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    info = build(args.out, load_settings(args.settings), args.peslite)
    size = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
    print(f"wrote {args.out} ({size / 1e6:.1f} MB, {info['demos']} demos, {info['app']}, "
          f"PESLite from {args.peslite}) in {time.perf_counter() - started:.0f} s")
    for name, url in info["sources"].items():
        print(f"  {name}: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
