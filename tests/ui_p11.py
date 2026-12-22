"""离线操作实柱视图、柱表反查、吸附错例及 P08–P10 入口。"""

from pathlib import Path
import sys
import json
from playwright.sync_api import sync_playwright


def review(run):
    errors = []
    batch = json.loads((run / "batch/edge_checks.json").read_text("utf8"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 980}, offline=True)
        page.set_default_timeout(6000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        url = (run / "index.html").resolve().as_uri()
        page.goto(url)
        assert "KZ6" in page.inner_text("#status") and "0.462" in page.inner_text("#numbers")
        assert "5450" in page.inner_text("#sectionName")
        assert "4F2B" in page.inner_text("#trace")
        assert page.locator("#plan .pick").count() == len(batch)
        page.screenshot(path=str(run / "preview.png"))
        original = page.locator("#cross polygon").last.get_attribute("points")
        page.click("#snap")
        assert "+55" in page.inner_text("#status") and "+80" in page.inner_text("#status")
        assert page.locator("#cross polygon").last.get_attribute("points") != original
        page.screenshot(path=str(run / "snap.png"))
        page.click("#normal")
        assert page.locator("#cross polygon").last.get_attribute("points") == original
        for i, check in enumerate(batch):
            page.select_option("#choice", str(i))
            assert check["element_id"] in page.inner_text("#status")
            assert check["global_id"] in page.inner_text("#guid")
            assert page.locator("#detail polygon").count() > 1
        page.locator("#plan .pick").nth(2).click()
        assert batch[2]["element_id"] in page.inner_text("#status")
        page.locator("#grid button").nth(1).click()
        assert "KZ1" in page.inner_text("#tableTitle")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.set_viewport_size({"width": 1440, "height": 980})
        page.click("#single")
        for link, word in [("P08 检查", "通过 1"), ("P09 建模", "空间树"), ("P10 回读", "手算与回读一致")]:
            page.get_by_text(link, exact=True).click()
            assert word in page.inner_text("body")
            page.goto(url)
        assert not errors, errors
        browser.close()
    print("离线界面通过，12 根反查、偏心错例、恢复、窄屏、三个下游链接，页面错误 0")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
