"""离线 Chrome 验收。切换楼层、分框、出处和断链，自测不改正式图。"""

import sys
from pathlib import Path
from playwright.sync_api import sync_playwright


def smoke(run):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, offline=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(15000)
        page.goto((run / "index.html").resolve().as_uri())

        def loaded(cid):
            page.wait_for_function(
                "c=>idx && idx.case_key.endsWith(':'+c) && document.querySelector('canvas')", arg=cid
            )
            page.wait_for_function(
                "Array.from(document.querySelectorAll('canvas')).every(c=>c.width>300 && c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(v=>v))"
            )

        def change(cid):
            page.select_option("#cases", cid)
            loaded(cid)

        loaded("001")
        assert "A-04" in page.inner_text("#app") and "GS-11" in page.inner_text("#choice")
        page.screenshot(path=str(run / "preview.png"))
        page.select_option("#choice", "1")
        assert page.input_value("#choice") == "1"
        other = page.locator("#choice optgroup").nth(1).locator("option").first.get_attribute("value")
        assert other
        page.select_option("#choice", other)
        assert "错层" in page.inner_text(".note")
        page.click("#auto")
        assert page.input_value("#choice") == "0"
        page.click('[data-floor="3"]')
        assert "缺建筑图" in page.inner_text("#app") and page.locator("canvas").count() == 1
        page.click('[data-mode="map"]')
        page.fill("#search", "一层平面图")
        assert page.locator("#results button").count() == 2
        page.click('[data-hit="A002"]')
        assert "目录条目" in page.inner_text(".evidence")
        page.click('[data-hit="A005"]')
        assert "主标题" in page.inner_text(".evidence") and "图签" in page.inner_text(".evidence")
        page.locator(".labels button", has_text="E89A").click()
        assert "黄圈 E89A" in page.inner_text(".note")
        page.click("#resetMap")
        page.click('[data-mode="pair"]')
        change("002")
        page.click('[data-floor="0"]')
        assert "缺结构图" in page.inner_text("#app")
        change("003")
        page.click('[data-mode="map"]')
        page.wait_for_function("document.querySelector('#full').width>500")
        page.screenshot(path=str(run / "overview.png"))
        page.fill("#search", "排除")
        assert page.locator("#results button").count() == 4
        page.locator("#results button").first.click()
        assert "独立生化池" in page.inner_text(".note")
        page.click('nav [data-mode="refs"]')
        page.locator("[data-origin]").first.click()
        assert "黄圈" in page.inner_text(".note")
        page.click('[data-mode="pair"]')
        change("004")
        page.click('[data-mode="map"]')
        page.fill("#search", "S009")
        page.press("#search", "Enter")
        page.locator("#full").screenshot(path=str(run / "split.png"))
        page.click('[data-mode="pair"]')
        page.click('[data-floor="6"]')
        assert "七层平面图" in page.inner_text(".pair") and "24.55m" in page.inner_text("#choice")
        page.screenshot(path=str(run / "two-plans.png"))
        change("005")
        page.click('[data-floor="2"]')
        assert "7.800、11.400" in page.inner_text("#choice")
        page.click('[data-mode="demo"]')
        page.click('button[data-sample="1"]')
        assert "选中 A-02" in page.inner_text("#app")
        page.click("#remove")
        assert "待查详图 1 条" in page.inner_text("#demoResult") and "出处 A-01" in page.inner_text(
            "#demoResult"
        )
        assert "打开 A-03" not in page.inner_text("#demoResult")
        page.click("#remove")
        assert "已关联 A-03" in page.inner_text("#demoResult")
        page.set_viewport_size(dict(width=390, height=844))
        page.click('[data-mode="pair"]')
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        browser.close()
    print("离线浏览器通过，5 题、同名出处、两处缺图、排除、断链、恢复及窄屏，页面错误 0")


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))
