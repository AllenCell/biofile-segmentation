"""The Streamlit theme: both modes are complete, both config files agree, text stays legible."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PACKAGED = REPO / "bfs2" / "ui" / ".streamlit" / "config.toml"
ROOT = REPO / ".streamlit" / "config.toml"
FONTS = REPO / "bfs2" / "ui" / "static" / "fonts"

AA_TEXT = 4.5
AA_UI = 3.0
# st.badge and :color[text] draw the status colour on a tint of it, which lowers contrast below the
# text-on-surface ratio (measured in Chromium: 6.2 on the surface became 5.1 on the tint). A margin over
# 4.5 on the plain surfaces keeps the tinted badge itself above AA.
BADGE_TEXT_ON_SURFACE = 5.0
STATUS_COLORS = ("red", "orange", "yellow", "blue", "green", "violet", "gray")


def contrast_ratio(foreground: str, background: str) -> float:
    """WCAG 2.x contrast ratio between two ``#RRGGBB`` colours."""

    def luminance(hex_color: str) -> float:
        channels = [int(hex_color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    lighter, darker = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def _load(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _theme(path: Path) -> dict:
    return _load(path)["theme"]


@pytest.mark.unit
def test_contrast_ratio_matches_the_wcag_reference_values():
    assert contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert contrast_ratio("#FFFFFF", "#FFFFFF") == pytest.approx(1.0)
    assert contrast_ratio("#FFFFFF", "#0891B2") == pytest.approx(3.68, abs=0.01)


@pytest.mark.unit
def test_light_and_dark_define_the_same_keys():
    theme = _theme(PACKAGED)
    assert set(theme["light"]) == set(theme["dark"])
    assert set(theme["light"]["sidebar"]) == set(theme["dark"]["sidebar"])


@pytest.mark.unit
def test_root_config_theme_is_identical_to_the_packaged_one():
    """`streamlit run BFS.py` reads the root file, `bfs2-ui` the packaged one; they must not drift."""
    assert _theme(ROOT) == _theme(PACKAGED)


@pytest.mark.unit
def test_root_config_keeps_its_server_block():
    assert _load(ROOT)["server"]["disconnectedSessionTTL"] == 86400


@pytest.mark.unit
def test_packaged_config_serves_the_fonts_it_references():
    config = _load(PACKAGED)
    assert config["server"]["enableStaticServing"] is True
    faces = config["theme"]["fontFaces"]
    assert {face["weight"] for face in faces} == {"400", "500", "600", "700"}
    for face in faces:
        assert face["family"] == "Inter"
        assert face["url"].startswith("app/static/fonts/")
        assert (FONTS / Path(face["url"]).name).is_file(), face["url"]
    assert (FONTS / "OFL.txt").is_file()
    assert config["theme"]["font"].startswith("Inter, ")


def _pairs(theme: dict) -> list[tuple[str, str, str, float]]:
    """(name, foreground, background, minimum ratio) for every text and UI pair a theme defines."""
    out = []
    for mode in ("light", "dark"):
        t = theme[mode]
        for surface in ("backgroundColor", "secondaryBackgroundColor"):
            out.append((f"{mode} text on {surface}", t["textColor"], t[surface], AA_TEXT))
            out.append((f"{mode} link on {surface}", t["linkColor"], t[surface], AA_TEXT))
            for color in STATUS_COLORS:
                out.append(
                    (f"{mode} {color} text on {surface}", t[f"{color}TextColor"], t[surface], BADGE_TEXT_ON_SURFACE)
                )
        out.append((f"{mode} border on background", t["borderColor"], t["backgroundColor"], AA_UI))
        out.append((f"{mode} border on widget fill", t["borderColor"], t["secondaryBackgroundColor"], AA_UI))
        s = t["sidebar"]
        for surface in ("backgroundColor", "secondaryBackgroundColor"):
            out.append((f"{mode} sidebar text on {surface}", s["textColor"], s[surface], AA_TEXT))
            out.append((f"{mode} sidebar accent on {surface}", s["primaryColor"], s[surface], AA_TEXT))
            for color in STATUS_COLORS:
                out.append(
                    (
                        f"{mode} sidebar {color} text on {surface}",
                        s[f"{color}TextColor"],
                        s[surface],
                        BADGE_TEXT_ON_SURFACE,
                    )
                )
        out.append((f"{mode} sidebar border on widget fill", s["borderColor"], s["secondaryBackgroundColor"], AA_UI))
    return out


@pytest.mark.unit
@pytest.mark.parametrize("config", [PACKAGED, ROOT], ids=["packaged", "root"])
def test_every_text_and_ui_pair_meets_wcag_aa(config):
    failures = [
        f"{name}: {contrast_ratio(fg, bg):.2f} < {minimum}"
        for name, fg, bg, minimum in _pairs(_theme(config))
        if contrast_ratio(fg, bg) < minimum
    ]
    assert not failures, failures


@pytest.mark.unit
def test_primary_button_text_is_legible_in_both_modes():
    """Buttons draw white text on the light primary and navy text on the dark one (ui_kit CSS)."""
    theme = _theme(PACKAGED)
    assert contrast_ratio("#FFFFFF", theme["light"]["primaryColor"]) >= AA_TEXT
    assert contrast_ratio(theme["dark"]["backgroundColor"], theme["dark"]["primaryColor"]) >= AA_TEXT
    assert contrast_ratio(theme["dark"]["backgroundColor"], theme["light"]["sidebar"]["primaryColor"]) >= AA_TEXT


@pytest.mark.unit
def test_light_primary_is_the_installer_active_accent_not_the_failing_base_accent():
    """White on the installer's base ACCENT (#0891B2) is 3.68:1; the theme must use ACCENT_ACTIVE."""
    assert _theme(PACKAGED)["light"]["primaryColor"] == "#0E7490"
    assert contrast_ratio("#FFFFFF", "#0891B2") < AA_TEXT


@pytest.mark.unit
def test_theme_palette_uses_the_installer_brand_constants():
    """The installer's BRAND_* constants are the source of the palette; a drifted hex is a different brand."""
    source = (REPO / "install" / "bfs2_installer.py").read_text(encoding="utf-8")
    theme = _theme(PACKAGED)
    for token in (
        theme["light"]["backgroundColor"],
        theme["light"]["textColor"],
        theme["light"]["primaryColor"],
        theme["dark"]["backgroundColor"],
        theme["dark"]["primaryColor"],
        theme["light"]["sidebar"]["backgroundColor"],
    ):
        assert f'"{token.upper()}"' in source, token


@pytest.mark.unit
@pytest.mark.parametrize("config", [PACKAGED, ROOT], ids=["packaged", "root"])
def test_every_scheme_and_sidebar_sets_every_status_text_token(config):
    """An unset token is derived by Streamlit from the base colour: the light sidebar's orange came out
    at 1.86:1 on the navy, so a badge or :orange[] text there was unreadable."""
    theme = _theme(config)
    missing = [
        f"{where}.{color}TextColor"
        for where, section in (
            ("light", theme["light"]),
            ("dark", theme["dark"]),
            ("light.sidebar", theme["light"]["sidebar"]),
            ("dark.sidebar", theme["dark"]["sidebar"]),
        )
        for color in STATUS_COLORS
        if f"{color}TextColor" not in section
    ]
    assert not missing, missing
