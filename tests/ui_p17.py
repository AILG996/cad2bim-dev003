"""离线验证 P17 核对页的幕墙带、分格、去重、立面和窄屏。"""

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
        assert page.locator("#list button").count() == 4
        assert page.locator(".pick").count() > 18
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.click("#elev")
        assert page.locator("#base text").count() == 4
        assert "南立面" in (page.text_content("#base") or "")
        page.screenshot(path=str(run / "elevation.png"), full_page=True)
        page.click("#panels")
        assert page.locator("#list button").count() == 18
        page.fill("#query", "CW01-P003")
        page.click("#focus")
        assert "CW01-P003" in page.inner_text("#name")
        assert "窗玻璃" in page.inner_text("#source")
        page.screenshot(path=str(run / "panel.png"), full_page=True)
        page.click("#dedupe")
        assert page.locator("#list button").count() == 22
        page.fill("#query", "O002")
        page.click("#focus")
        assert "并入幕墙" in page.inner_text("#source")
        assert "CW01" in page.inner_text("#source")
        page.screenshot(path=str(run / "dedupe.png"), full_page=True)
        page.click("#openings")
        assert page.locator("#list button").count() == 22
        page.fill("#query", "O020")
        page.click("#focus")
        assert "CW03" in page.inner_text("#source")
        page.click("#demo")
        assert page.locator("#list button").count() == 3
        page.fill("#query", "D2")
        page.click("#focus")
        assert "9900" in page.inner_text("#source") or "26_730_000" in page.inner_text("#source")
        page.click("#bands")
        for key in ("wall", "gap", "band", "panel", "open", "id"):
            page.click("#l_" + key)
            page.click("#l_" + key)
        page.click("#raw")
        assert not page.locator("#overlay path").count() and page.locator("#base path").count()
        page.click("#raw")
        page.set_viewport_size({"width": 390, "height": 860})
        page.click("#fit")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("幕墙带、分格、去重、四立面、图层、手算和窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
