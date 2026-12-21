"""在独立浏览器上下文中测试开发选择、预览及比赛隔离。"""

import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright


def smoke(dev, match):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 968}, accept_downloads=True)
        page.set_default_timeout(4000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto((dev / "index.html").resolve().as_uri())
        page.get_by_text("选择并对比方案", exact=False).click()
        assert "3359" in page.inner_text("#compare") and "239" in page.inner_text("#compare")
        assert "7 组支持 A" in page.inner_text("#basis")
        page.screenshot(path=str(dev / "decisions/preview.png"), full_page=True)
        page.click("#proof summary")
        assert "CCF2" in page.inner_text("#proof")
        page.click('[data-pick="B"]')
        page.fill("#note", "测试选择较小的踏步")
        page.reload()
        assert page.input_value("#note") == "测试选择较小的踏步"
        assert "开发手选 B" in page.inner_text("#compare")
        page.click("#auto")
        assert page.locator("[data-pick]").count() == 0
        assert "程序选择 A" in page.inner_text("#compare")
        page.click("#dev")
        assert "开发手选 B" in page.inner_text("#compare")
        for index, letter in [(1, "A"), (2, "B"), (3, "B")]:
            page.click(f'[data-index="{index}"]')
            page.click(f'[data-pick="{letter}"]')
        assert "栏杆" in page.inner_text("#compare")
        with page.expect_download() as info:
            page.click("#export")
        saved = dev / "decisions/test_experiment.json"
        info.value.save_as(saved)
        assert len(json.loads(saved.read_text(encoding="utf8"))["overrides"]) == 4
        page.click("#reset")
        assert "程序选择 A" in page.inner_text("#compare")
        page.click("#resetAll")
        assert page.is_disabled("#resetAll") and "手动试选" not in page.inner_text("#list")
        page.set_viewport_size({"width": 390, "height": 870})
        for i in range(4):
            page.click(f'[data-index="{i}"]')
            assert page.evaluate("document.documentElement.scrollWidth") <= 390
        page.set_viewport_size({"width": 1366, "height": 920})
        page.goto((match / "index.html").resolve().as_uri())
        assert page.is_visible("#lock") and not page.is_visible("#manual")
        assert page.locator("[data-pick]").count() == 0 and not page.is_visible("#dev")
        page.click('[data-index="1"]')
        page.click("#proof summary")
        assert "BBA0" in page.inner_text("#proof") and "程序选择 B" in page.inner_text("#compare")
        page.screenshot(path=str(match / "preview.png"), full_page=True)
        assert not errors, errors
        print("开发试选、刷新恢复、比赛预览、四组导出、重置、窄屏、独立只读页面全部通过")
        browser.close()


if __name__ == "__main__":
    smoke(Path(sys.argv[1]), Path(sys.argv[2]))
