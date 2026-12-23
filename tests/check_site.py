"""Drive the site in real browsers and compare live inference with the recorded test scores.

    python tests/check_site.py http://localhost:8000 chromium firefox webkit
"""
import re
import sys
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

TOLERANCE = 0.005  # JPEG decoders and CPU rounding differ slightly between browsers


def wait_done(page, state="done"):
    page.wait_for_selector(f"body[data-state={state}]", timeout=180_000)


def check(playwright, url, engine, mobile):
    browser = getattr(playwright, engine).launch()
    options = {"viewport": {"width": 1280, "height": 900}}
    if mobile:
        options = dict(playwright.devices["Pixel 7" if engine == "chromium" else "iPhone 14"])
    page = browser.new_context(**options).new_page()
    problems, downloads = [], []
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("response", lambda r: problems.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    page.on("response", lambda r: downloads.append(r.url) if ".onnx" in r.url else None)
    page.goto(url)
    site = page.evaluate("fetch('data.json').then(r => r.json())")
    worst = 0
    for dataset, info in site.items():
        page.locator(f"input[value={dataset}]").check(force=True)
        recorded = {r["image"].replace("/", "_"): r for r in info["per_image"]}
        for sample in info["samples"]:
            page.locator(f"button[data-name='{sample['name']}']").click()
            page.wait_for_selector(f"body[data-state=done] #live[data-sample='{sample['name']}']", timeout=180_000)
            live = page.locator("#live")
            for metric in ("dice", "iou"):
                gap = abs(float(live.get_attribute(f"data-{metric}")) - recorded[sample["name"]][metric])
                worst = max(worst, gap)
                assert gap < TOLERANCE, f"{engine} {dataset} {sample['name']} {metric} off by {gap}"
            assert page.locator("#panels canvas").count() == 5
        with tempfile.TemporaryDirectory() as tmp:
            good, bad = Path(tmp) / "photo.png", Path(tmp) / "bad.png"
            Image.new("RGB", (640, 360), "gray").save(good)
            bad.write_bytes(b"not an image")
            page.set_input_files("#file", str(good))
            page.wait_for_selector("body[data-state=done] #live:not([data-sample])", timeout=60_000)
            assert page.locator("#panels canvas").count() == 3
            page.set_input_files("#file", str(bad))
            wait_done(page, "error")
            assert "could not be read" in page.locator("#status").inner_text()
        assert page.locator(".chart svg").count() == 2
        overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
        assert overflow <= 0, f"page is {overflow}px wider than the screen"
        # let lazy figures load, then make sure none is broken
        for image in page.locator("#results img").all():
            image.scroll_into_view_if_needed()
            page.wait_for_function("i => i.complete && i.naturalWidth > 0", arg=image.element_handle())
        page.evaluate("scrollTo(0, 0)")
    names = {re.search(r"models/(\w+)\.onnx", u)[1] for u in downloads}
    assert names == set(site), f"models downloaded: {names}"
    assert not problems, problems
    browser.close()
    print(f"ok  {engine:9s}{'mobile' if mobile else 'desktop':8s} largest score difference {worst:.5f}")


if __name__ == "__main__":
    address, engines = sys.argv[1], sys.argv[2:] or ["chromium"]
    with sync_playwright() as p:
        for name in engines:
            check(p, address, name, mobile=False)
            if name != "firefox":  # Playwright has no Firefox device emulation
                check(p, address, name, mobile=True)
