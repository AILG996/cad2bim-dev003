"""离线验证 P18 核对页的楼梯、平台、栏杆、剖面和窄屏。"""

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
        assert page.locator("#list button").count() == 2
        assert page.locator(".pick").count() > 10
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.click("#elev")
        assert page.locator("#base text").count() == 2
        assert "ST01" in (page.text_content("#base") or "")
        page.screenshot(path=str(run / "section.png"), full_page=True)
        page.click("#flights")
        assert page.locator("#list button").count() == 4
        page.fill("#query", "ST01-F1")
        page.click("#focus")
        assert "156" in page.inner_text("#source")
        assert "15" in page.inner_text("#nums")
        page.screenshot(path=str(run / "flight.png"), full_page=True)
        page.click("#landings")
        assert page.locator("#list button").count() == 2
        page.fill("#query", "ST01-L1")
        page.click("#focus")
        assert "2340" in page.inner_text("#nums")
        assert "1200" in page.inner_text("#nums")
        page.screenshot(path=str(run / "landing.png"), full_page=True)
        page.click("#rails")
        assert page.locator("#list button").count() == 8
        page.fill("#query", "TR02")
        page.click("#focus")
        assert "1200" in page.inner_text("#nums")
        assert "14850" in page.inner_text("#source")
        page.screenshot(path=str(run / "rail.png"), full_page=True)
        page.click("#demo")
        assert page.locator("#list button").count() == 3
        page.click("#stairs")
        for key in ("wall", "flight", "land", "rail", "id"):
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
        print("楼梯、梯段、平台、栏杆、剖面、图层、手算和窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
