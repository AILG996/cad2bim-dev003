"""离线验证 P16 核对页的门窗、未决、门窗表、手算和窄屏。"""

from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def review(run):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 945}, offline=True)
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto((run / "index.html").resolve().as_uri())
        assert not errors, errors
        assert page.locator("#list button").count() == 22
        assert page.locator(".pick").count() > 22
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.click("#doors")
        assert page.locator("#list button").count() == 12
        page.fill("#query", "O005")
        page.click("#focus")
        assert "门" in page.inner_text("#source") and "900" in page.inner_text("#nums")
        page.screenshot(path=str(run / "door.png"), full_page=True)
        page.click("#windows")
        assert page.locator("#list button").count() == 4
        page.fill("#query", "G009")
        page.click("#focus")
        assert "窗" in page.inner_text("#source") and "4800" in page.inner_text(
            "#source"
        )
        assert "窗台" in page.inner_text("#source")
        page.screenshot(path=str(run / "window.png"), full_page=True)
        page.click("#unresolved")
        assert page.locator("#list button").count() == 6
        page.fill("#query", "G001")
        page.click("#focus")
        assert "未决" in page.inner_text("#source")
        assert "缺少" in page.inner_text("#hint")
        page.screenshot(path=str(run / "unresolved.png"), full_page=True)
        page.click("#schedule")
        assert page.locator("#list button").count() == 26
        page.fill("#query", "C0815.09")
        assert "800" in page.inner_text("#source") and "1500" in page.inner_text("#source")
        page.click("#demo")
        assert page.locator("#list button").count() == 6
        page.fill("#query", "窗编号")
        page.click("#focus")
        assert "800" in page.inner_text("#nums")
        page.screenshot(path=str(run / "demo.png"), full_page=True)
        page.click("#openings")
        for k in ("base", "gap", "block", "void", "id"):
            page.click("#l_" + k)
            page.click("#l_" + k)
        page.click("#raw")
        assert not page.locator("#overlay path").count() and page.locator("#base path").count()
        page.click("#raw")
        page.set_viewport_size({"width": 390, "height": 860})
        page.click("#fit")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("四个门窗视图、门窗表、图层、手算和窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
