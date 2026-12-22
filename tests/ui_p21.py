"""离线验证 P21 矩阵、交接、输入与窄屏。"""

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
        assert page.locator("#grid tbody tr").count() == 5
        assert page.locator("#grid td.pass").count() == 45
        assert page.locator("#grid td.missing").count() == 40
        assert page.locator("#grid td.demo").count() == 5
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.locator("#grid tbody tr").nth(1).click()
        assert "002" in page.inner_text("#name")
        assert "P11" in page.inner_text("#source")
        page.click("#handoff")
        assert page.locator("#list button").count() == 6
        page.fill("#query", "漏建")
        assert "45" in page.inner_text("#nums")
        page.screenshot(path=str(run / "handoff.png"), full_page=True)
        page.click("#inputs")
        assert page.locator("#list button").count() == 5
        page.fill("#query", "003")
        assert "3" in page.inner_text("#nums")
        page.click("#demo")
        assert page.locator("#list button").count() == 3
        page.set_viewport_size({"width": 390, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("矩阵、交接、输入、手算与窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
