import sys, glob, os; sys.path.insert(0, "/tmp/claude-1000/gui")
from drv import *
from playwright.sync_api import sync_playwright
def log(msg): print(time.strftime("%H:%M:%S"), msg, flush=True)
with sync_playwright() as p:
    b, pg = start(p); nav(pg, "Load Data")
    pg.get_by_text("CSV File of Paths", exact=True).click(); time.sleep(6)
    pg.locator('input[aria-label="Select existing file paths CSV"]').click(); time.sleep(2)
    pg.locator('[role="option"]', has_text="file_list.csv").first.click(); time.sleep(4)
    pg.locator("button", has_text="Load Selected CSV").first.click(); time.sleep(40)
    pg.locator("button", has_text="Save & Mark Complete").first.click(); time.sleep(15)
    nav(pg, "Pipeline", wait=15)
    pg.get_by_role("tab", name="Pipeline Steps").click(); time.sleep(5)
    fe = pg.locator('input[type="checkbox"][aria-label="Feature Extraction"]')
    if fe.is_checked():
        pg.locator('label:has(input[aria-label="Feature Extraction"])').first.click(); time.sleep(6)
    states = {lab: pg.locator(f'input[type="checkbox"][aria-label="{lab}"]').is_checked() for lab in ("Preprocessing", "Segmentation", "Feature Extraction", "Tracking", "Force Rerun All", "Dry Run (validate only)")}
    log(f"steps {states}")
    assert states == {"Preprocessing": True, "Segmentation": True, "Feature Extraction": False, "Tracking": True, "Force Rerun All": False, "Dry Run (validate only)": False}, states
    pg.get_by_role("tab", name="Run Pipeline").click(); time.sleep(5); shot(pg, "run_before")
    pg.locator("button", has_text="Save & Run Pipeline").first.click(); log("clicked Save & Run Pipeline")
    t0 = time.time(); n = 0
    while time.time() - t0 < 3600:
        time.sleep(30); n += 1
        trk = glob.glob(f"{PROJ}/tracked/*_tracked/fused.ome_S0/*_tracked.tif")
        seg = glob.glob(f"{PROJ}/segmented/*_3d_flows/fused.ome_S0/*_cp_masks.tif")
        log(f"seg {len(seg)} tracked {len(trk)}")
        if n % 10 == 0: shot(pg, f"run_{n:03d}")
        if len(trk) == 21 and glob.glob(f"{PROJ}/tracked/*_tracked/fused.ome_S0/tracking_data.json"):
            time.sleep(60); break
    shot(pg, "run_after"); log("done waiting")
    b.close()
