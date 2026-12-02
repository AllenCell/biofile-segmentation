"""Shared Playwright helpers for driving the BFS GUI (one browser session per script = one Streamlit session)."""
import time
URL = "http://localhost:8517"
PROJ = "/mnt/d/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen/window_gui"
D = "/tmp/claude-1000/gui"
def shot(pg, name):
    pg.screenshot(path=f"{D}/{name}.png", full_page=True); open(f"{D}/{name}.txt", "w").write(pg.inner_text("body"))
def start(p):
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1600, "height": 1300})
    pg.goto(URL, wait_until="networkidle"); time.sleep(5)
    pg.get_by_text("Change project", exact=True).click(); time.sleep(1)
    box = pg.locator('input[aria-label="Project Root"]').first; box.fill(PROJ); box.press("Enter"); time.sleep(8)
    return b, pg
def nav(pg, label, wait=10):
    pg.locator('[data-testid="stSidebar"] button', has_text=label).first.click(); time.sleep(wait)
