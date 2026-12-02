"""media_frame in a real browser: the dragged size survives a rerun and the frame is zoom-safe.

The drag handle is CSS ``resize`` on the frame, so only a browser can show that Streamlit's
re-render leaves the inline size the browser wrote. Skipped when Playwright or a Chromium
executable is unavailable (CI installs neither).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
sync_api = pytest.importorskip("playwright.sync_api")

REPO = Path(__file__).resolve().parents[2]
_CHROMIUM_CANDIDATES = (os.environ.get("BFS_TEST_CHROMIUM", ""), "/opt/pw-browsers/chromium")

APP = textwrap.dedent(
    """
    import numpy as np
    import streamlit as st

    from bfs2.ui.streamlit_app import ui_kit

    st.set_page_config(layout="wide")
    ui_kit.inject_global_css()
    case = st.query_params.get("case", "default")
    rng = np.random.default_rng(0)
    st.checkbox("unrelated", key="unrelated")
    st.write("unrelated=", st.session_state.get("unrelated"))
    if case == "buttons":
        st.button("enabled primary", type="primary")
        st.button("disabled primary", type="primary", disabled=True)
    else:
        shapes = {"default": (600, 900), "wide": (200, 900), "tall": (1200, 200)}
        with ui_kit.media_frame("preview", st.query_params.get("size", "M")):
            if case == "tallfig":
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(3, 9), dpi=100)
                ax.plot(rng.random(40))
                st.pyplot(fig)
            else:
                st.image(rng.integers(0, 255, shapes[case], dtype=np.uint8))
    """
)


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    script = tmp_path_factory.mktemp("media_frame_app") / "app.py"
    script.write_text(APP, encoding="utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(script), "--server.headless", "true", "--server.port", str(port)]
        + ["--browser.gatherUsageStats", "false"],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://localhost:{port}"
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.skip("streamlit did not start")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        for executable in _CHROMIUM_CANDIDATES:
            if executable and Path(executable).exists():
                yield playwright.chromium.launch(executable_path=executable, args=["--no-sandbox"])
                return
        try:
            instance = playwright.chromium.launch(args=["--no-sandbox"])
        except Exception as exc:  # noqa: BLE001 - no browser installed on this machine
            pytest.skip(f"no Chromium available: {exc}")
        yield instance


def _frame_box(page):
    return page.evaluate(
        """() => {
            const frame = document.querySelector('[class*="st-key-media_preview"]');
            const img = frame.querySelector('img').getBoundingClientRect();
            const r = frame.getBoundingClientRect();
            return {w: r.width, h: r.height, img_h: img.height, style: frame.getAttribute('style')};
        }"""
    )


@pytest.mark.gui
@pytest.mark.slow
def test_dragged_frame_size_survives_a_rerun_and_the_image_follows_it(browser, app_url):
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    page.goto(app_url)
    page.wait_for_selector('[class*="st-key-media_preview"] img', timeout=60000)
    time.sleep(2)
    before = _frame_box(page)
    assert before["style"] is None
    assert before["h"] == pytest.approx(450, abs=2)  # M is 45vh of a 1000 px viewport

    box = page.locator('[class*="st-key-media_preview"]').bounding_box()
    x, y = box["x"] + box["width"] - 6, box["y"] + box["height"] - 6
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 200, y + 120, steps=10)
    page.mouse.up()
    dragged = _frame_box(page)
    assert dragged["h"] == pytest.approx(before["h"] + 120, abs=3)
    assert dragged["w"] == pytest.approx(before["w"] - 200, abs=3)
    assert dragged["img_h"] > before["img_h"]

    page.get_by_text("unrelated", exact=True).click()
    page.wait_for_selector("text=unrelated= True", timeout=30000)
    after = _frame_box(page)
    assert after["style"] == dragged["style"]
    assert after["h"] == pytest.approx(dragged["h"], abs=1)
    assert after["w"] == pytest.approx(dragged["w"], abs=1)
    page.close()


@pytest.mark.gui
@pytest.mark.slow
def test_picking_a_preset_size_resets_a_dragged_frame(browser, app_url):
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    page.goto(app_url)
    page.wait_for_selector('[class*="st-key-media_preview"] img', timeout=60000)
    time.sleep(2)
    box = page.locator('[class*="st-key-media_preview"]').bounding_box()
    page.mouse.move(box["x"] + box["width"] - 6, box["y"] + box["height"] - 6)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] - 6, box["y"] + box["height"] + 100, steps=8)
    page.mouse.up()
    assert _frame_box(page)["style"] is not None

    page.locator('[data-testid="stButtonGroup"]').get_by_text("XL", exact=True).click()
    page.wait_for_function("document.querySelector('[class*=\"st-key-media_preview\"]').className.includes('__sz-xl')")
    time.sleep(1)
    reset = _frame_box(page)
    assert reset["style"] is None
    assert reset["h"] == pytest.approx(800, abs=2)  # XL is 80vh
    page.close()


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.parametrize("zoom", [1.5, 2.0, 3.0])
def test_frame_on_screen_height_holds_under_browser_zoom(browser, app_url, zoom):
    """Zoom shrinks the CSS viewport and raises the pixel ratio; a vh height keeps the on-screen size."""
    context = browser.new_context(
        viewport={"width": round(1920 / zoom), "height": round(1080 / zoom)}, device_scale_factor=zoom
    )
    page = context.new_page()
    page.goto(app_url)
    page.wait_for_selector('[class*="st-key-media_preview"] img', timeout=60000)
    time.sleep(2)
    on_screen = _frame_box(page)["h"] * zoom
    context.close()
    assert on_screen == pytest.approx(0.45 * 1080, rel=0.02)


@pytest.mark.gui
@pytest.mark.slow
def test_fullscreen_image_is_not_held_to_the_frame_height(browser, app_url):
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    page.goto(app_url)
    page.wait_for_selector('[class*="st-key-media_preview"] img', timeout=60000)
    time.sleep(2)
    frame = page.locator('[class*="st-key-media_preview"]')
    framed = frame.locator("img").bounding_box()["height"]
    frame.locator("[data-testid=stImage]").hover()
    frame.get_by_label("Fullscreen").first.click()
    page.get_by_label("Close fullscreen").first.wait_for()
    time.sleep(1)
    assert frame.locator("img").bounding_box()["height"] > framed + 100
    page.close()


def _open(browser, app_url, query, viewport=(1600, 1000)):
    page = browser.new_page(viewport={"width": viewport[0], "height": viewport[1]})
    page.goto(f"{app_url}/?{query}")
    page.wait_for_selector('[class*="st-key-media_preview"] img', timeout=60000)
    time.sleep(2)
    return page


_GEOMETRY = """() => {
    const frame = document.querySelector('[class*="st-key-media_preview"]');
    const img = frame.querySelector('img');
    const f = frame.getBoundingClientRect(), i = img.getBoundingClientRect();
    return {frame_h: f.height, img_h: i.height, img_w: i.width, nat_w: img.naturalWidth, nat_h: img.naturalHeight,
            top_gap: i.top - f.top, bottom_gap: f.bottom - i.bottom, off_l: i.left - f.left, off_r: f.right - i.right,
            scroll_h: frame.scrollHeight, client_h: frame.clientHeight, scroll_w: frame.scrollWidth, client_w: frame.clientWidth};
}"""


@pytest.mark.gui
@pytest.mark.slow
def test_frame_shrinks_to_a_width_limited_image_instead_of_letterboxing_it(browser, app_url):
    """A 4.5:1 plot in a 60vh (600 px) frame is ~330 px tall at the column width; the frame must hug it."""
    page = _open(browser, app_url, "case=wide&size=L")
    g = page.evaluate(_GEOMETRY)
    page.close()
    assert g["img_h"] == pytest.approx(g["img_w"] * g["nat_h"] / g["nat_w"], abs=2), (
        "aspect ratio kept, no letterbox box"
    )
    assert g["frame_h"] < 0.6 * 1000 - 100, g
    assert g["frame_h"] == pytest.approx(g["img_h"] + 12, abs=4), g


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.parametrize("case", ["tall", "tallfig"])
@pytest.mark.parametrize("size,cap_vh", [("M", 45), ("XL", 80)])
def test_tall_image_is_scaled_to_the_cap_centred_and_never_clipped(browser, app_url, size, cap_vh, case):
    """``tallfig`` is a st.pyplot figure: Streamlit left-aligns those, which ``tall`` (st.image) hides."""
    page = _open(browser, app_url, f"case={case}&size={size}")
    g = page.evaluate(_GEOMETRY)
    page.close()
    assert g["frame_h"] == pytest.approx(cap_vh * 10, abs=2), "frame stops at the vh cap"
    assert g["top_gap"] >= 0 and g["bottom_gap"] >= 0, "image lies inside the frame: nothing clipped at the top"
    assert g["scroll_h"] <= g["client_h"] + 1 and g["scroll_w"] <= g["client_w"] + 1, "no scrollbars"
    assert g["off_l"] == pytest.approx(g["off_r"], abs=1), "centred horizontally"
    assert g["img_h"] <= g["frame_h"] - 8


@pytest.mark.gui
@pytest.mark.slow
def test_dragged_frame_keeps_the_whole_image_visible_and_centred(browser, app_url):
    page = _open(browser, app_url, "case=tall&size=M")
    box = page.locator('[class*="st-key-media_preview"]').bounding_box()
    x, y = box["x"] + box["width"] - 6, box["y"] + box["height"] - 6
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 300, y - 150, steps=10)
    page.mouse.up()
    time.sleep(0.5)
    g = page.evaluate(_GEOMETRY)
    page.close()
    assert g["frame_h"] == pytest.approx(box["height"] - 150, abs=3)
    assert g["top_gap"] >= 0 and g["bottom_gap"] >= 0
    assert g["scroll_h"] <= g["client_h"] + 1
    assert g["off_l"] == pytest.approx(g["off_r"], abs=1)


@pytest.mark.gui
@pytest.mark.slow
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_disabled_primary_button_label_is_legible_against_the_page(browser, app_url, scheme):
    """Primary buttons force white (light) / navy (dark) text; on a disabled one that is invisible."""
    page = browser.new_page(viewport={"width": 1200, "height": 800}, color_scheme=scheme)
    page.goto(f"{app_url}/?case=buttons")
    page.get_by_role("button", name="disabled primary").wait_for(timeout=60000)
    time.sleep(1.5)
    ratios = page.evaluate(
        """() => {
            const lum = (c) => { const m = c.match(/[\\d.]+/g).map(Number).slice(0, 3).map(v => { v /= 255;
                return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]; };
            const page_bg = getComputedStyle(document.querySelector('[data-testid=stApp]')).backgroundColor;
            const out = {};
            for (const name of ['enabled primary', 'disabled primary']) {
                const b = [...document.querySelectorAll('button')].find(e => e.textContent.trim() === name);
                const cs = getComputedStyle(b);
                const bg = cs.backgroundColor.startsWith('rgba(0, 0, 0, 0)') ? page_bg : cs.backgroundColor;
                const [a, c] = [lum(cs.color), lum(bg)];
                out[name] = (Math.max(a, c) + 0.05) / (Math.min(a, c) + 0.05);
            }
            return out;
        }"""
    )
    page.close()
    assert ratios["enabled primary"] >= 4.5, ratios
    assert ratios["disabled primary"] >= 3.0, ratios
