"""离线验证 P19 核对页的墙跑、构件、去重与窄屏。"""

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
        assert page.locator("#list button").count() == 154
        assert page.locator(".pick").count() > 140
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.click("#runs")
        assert page.locator("#list button").count() == 66
        page.fill("#query", "R054")
        page.click("#focus")
        assert "R054" in page.inner_text("#name") and "墙段" in page.inner_text("#source")
        page.screenshot(path=str(run / "run.png"), full_page=True)
        page.click("#components")
        assert page.locator("#list button").count() == 154
        page.fill("#query", "D-O005")
        page.click("#focus")
        assert "门" in page.inner_text("#source")
        assert "3900" in page.inner_text("#source")
        page.screenshot(path=str(run / "door.png"), full_page=True)
        page.fill("#query", "CW01")
        assert page.locator("#list button").count() > 1
        page.click("#dedupe")
        assert page.locator("#list button").count() == 23
        page.fill("#query", "O002")
        page.click("#focus")
        assert "幕墙" in page.inner_text("#source")
        assert "幕墙" in page.inner_text("#hint")
        page.screenshot(path=str(run / "dedupe.png"), full_page=True)
        page.click("#demo")
        assert page.locator("#list button").count() == 3
        page.click("#components")
        for key in ("wall", "fill", "open", "curtain", "stair", "rail", "id"):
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
        print("墙跑、构件、门窗、幕墙、去重、图层和窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
