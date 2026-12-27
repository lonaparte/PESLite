"""Check the shared GUI palette and local README logos."""

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.static

ROOT = Path(__file__).resolve().parents[1]
PALETTE = json.loads((ROOT / "src/peslite/gui/preview/palette.json").read_text(encoding="utf-8"))
COLOR = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|\brgba?\(")
# Every file that draws or styles something, apart from the palette and the logo files.
STYLED = [
    *(ROOT / "src/peslite/gui/ui/src").glob("*.ts*"),
    ROOT / "src/peslite/gui/ui/src/style.css",
    ROOT / "src/peslite/gui/ui/index.html",
    *(ROOT / "src/peslite/gui/preview").glob("*.ts"),
    *(ROOT / "src/peslite/gui/vscode/src").glob("*.ts"),
    ROOT / "packages/web_site.py",
]


def test_both_themes_name_the_same_colors():
    light, dark = PALETTE["light"], PALETTE["dark"]
    assert set(PALETTE) == {"light", "dark"} and light.keys() == dark.keys()
    for theme in (light, dark):
        for value in theme.values():
            assert re.fullmatch(r"#[0-9A-F]{6}", value), value


def test_the_palette_holds_the_brand_colors():
    """The day and night interface colors in lonaparte/brand, peslite/ui/tokens.json."""
    roles = ("surface-frame", "surface-content", "border", "text", "text-secondary",
             "accent", "on-accent", "error", "warning", "success", "info")
    assert [PALETTE["light"][role] for role in roles] == [
        "#F8F5F0", "#FFFFFF", "#E4DFD7", "#1D1B1C", "#856D72", "#63071C", "#F8F5F0",
        "#A5441B", "#815F25", "#1A6840", "#1661AB"]
    assert [PALETTE["dark"][role] for role in roles] == [
        "#1A1A1A", "#1D1B1C", "#3B3A3E", "#F8F5F0", "#BDAEAD", "#F0A1A8", "#1D1B1C",
        "#F9723D", "#FCC307", "#3CB371", "#93B5CF"]


def test_colors_are_defined_only_in_the_palette():
    for path in STYLED:
        assert path.is_file(), path
        text = path.read_text(encoding="utf-8")
        assert not COLOR.search(text), path
        used = re.findall(r"var\(--pes-([\w-]+)\)", text)
        assert set(used) <= PALETTE["light"].keys(), path


def test_readme_logos_are_in_the_repository():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    logos = re.findall(r'(?:srcset|src)="(?:https://raw\.githubusercontent\.com/lonaparte/PESLite/main/)?'
                       r'([\w./-]+\.svg)"', readme)
    assert len(logos) >= 2 and all((ROOT / logo).is_file() for logo in logos), logos
