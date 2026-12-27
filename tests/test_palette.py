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
        # A value is a color, or names the color of this theme that it shares.
        for value in theme.values():
            assert (re.fullmatch(r"#[0-9A-F]{6}", value)
                    or re.fullmatch(r"#[0-9A-F]{6}", theme[value])), value


def test_the_palette_holds_the_brand_colors():
    """The day and night colors of the PESLite brand sheet (lonaparte/brand, peslite/palette.png)."""
    roles = ("background", "card", "border", "text", "text-muted", "accent", "accent-wash",
             "error", "warning", "success", "info")
    assert [PALETTE["light"][role] for role in roles] == [
        "#F8F5F0", "#FFFEF9", "#E4DFD7", "#1D1B1C", "#856D72", "#63071C", "#ECE2DF",
        "#A5441B", "#815F25", "#1A6840", "#1661AB"]
    assert [PALETTE["dark"][role] for role in roles] == [
        "#1D1B1C", "#2C2C2C", "#3B3A3E", "#F8F5F0", "#BDAEAD", "#F0A1A8", "#3B2E30",
        "#F9723D", "#FCC307", "#3CB371", "#93B5CF"]


def test_colors_are_defined_only_in_the_palette():
    for path in STYLED:
        assert path.is_file(), path
        assert not COLOR.search(path.read_text(encoding="utf-8")), path


def test_readme_logos_are_in_the_repository():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    logos = re.findall(r'(?:srcset|src)="(?:https://raw\.githubusercontent\.com/lonaparte/PESLite/main/)?'
                       r'([\w./-]+\.svg)"', readme)
    assert len(logos) >= 2 and all((ROOT / logo).is_file() for logo in logos), logos
