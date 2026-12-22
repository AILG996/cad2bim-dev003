"""离线验证 P15 核对页的节点、缺口、墙跑、手算和窄屏。"""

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
        assert page.locator("#list button").count() == 80
        assert page.locator(".pick").count() > 80
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.click("#nodes")
        assert page.locator("#list button").count() == 40
        page.select_option("#reason", label="丁字")
        assert page.locator("#list button").count() == 14
        page.fill("#query", "N007")
        page.click("#focus")
        assert "丁字" in page.inner_text("#source")
        assert "3" in page.inner_text("#nums")
        page.screenshot(path=str(run / "node.png"), full_page=True)
        page.click("#gaps")
        assert page.locator("#list button").count() == 46
        page.fill("#query", "G005")
        page.click("#focus")
        assert "900" in page.inner_text("#nums") and "疑似门洞" in page.inner_text(
            "#source"
        )
        page.screenshot(path=str(run / "gap.png"), full_page=True)
        page.fill("#query", "G009")
        page.click("#focus")
        assert "920 mm" in page.inner_text("#hint")
        page.fill("#query", "G006")
        page.click("#focus")
        assert "N007" in page.inner_text("#source")
        assert "横墙厚度" in page.inner_text("#hint")
        page.click("#runs")
        assert page.locator("#list button").count() == 66
        page.click("#segments")
        page.fill("#query", "E575")
        page.click("#focus")
        assert "240" in page.inner_text("#nums")
        assert "E576" in page.inner_text("#source")
        for k in ("base", "mid", "node", "gap", "run", "id"):
            page.click("#l_" + k)
            page.click("#l_" + k)
        page.click("#demo")
        assert page.locator("#list button").count() == 7
        page.fill("#query", "900")
        page.click("#focus")
        assert "door" in page.inner_text("#source") and "0 mm" in page.inner_text(
            "#source"
        )
        page.screenshot(path=str(run / "demo.png"), full_page=True)
        page.click("#segments")
        page.set_viewport_size({"width": 390, "height": 860})
        page.click("#fit")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("五个视图、类型筛选、图层、手算和窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
