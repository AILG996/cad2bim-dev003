"""离线验证 P22 文件清单、校验、交接与窄屏。"""

import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


def review(run):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960}, offline=True)
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto((run / "index.html").resolve().as_uri())
        assert not errors, errors
        count = json.loads((run / "report.json").read_text("utf8"))["package_files"]
        assert page.locator("#list button").count() == count
        assert page.locator("#panel tbody tr").count() == count
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.fill("#query", "P20_issues.json")
        assert "P20" in page.inner_text("#name") or "p20" in page.inner_text("#name").lower()
        assert "SHA-256" in page.inner_text("#source")
        page.click("#checks")
        assert page.locator("#list button").count() == 8
        assert page.locator("#panel tbody tr").count() == 8
        page.screenshot(path=str(run / "checks.png"), full_page=True)
        page.click("#gaps")
        assert page.locator("#list button").count() == 6
        page.fill("#query", "漏建")
        assert "45" in page.inner_text("#nums")
        page.screenshot(path=str(run / "handoff.png"), full_page=True)
        page.click("#demo")
        assert page.locator("#list button").count() == 3
        page.set_viewport_size({"width": 390, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("文件、校验、交接、手算与窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
