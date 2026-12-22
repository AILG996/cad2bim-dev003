"""离线验证 P20 清单、问题、版本、数值表和窄屏。"""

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
        assert page.locator("#list button").count() == 18
        assert page.locator(".bar").count() == 18
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.fill("#query", "柱")
        assert "12" in page.inner_text("#nums") and "0" in page.inner_text("#nums")
        page.click("#issues")
        assert page.locator("#list button").count() == 7
        page.fill("#query", "柱")
        assert "高" in page.inner_text("#source")
        page.screenshot(path=str(run / "issues.png"), full_page=True)
        page.click("#versions")
        assert page.locator("#list button").count() == 11
        page.fill("#query", "window")
        assert "4" in page.inner_text("#nums") and "3" in page.inner_text("#nums")
        page.screenshot(path=str(run / "versions.png"), full_page=True)
        page.click("#swap")
        assert page.locator("#chart table").count() == 1
        page.screenshot(path=str(run / "table.png"), full_page=True)
        page.click("#swap")
        page.click("#demo")
        assert page.locator("#list button").count() == 3
        page.set_viewport_size({"width": 390, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("清单、问题、版本、数值表与窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
