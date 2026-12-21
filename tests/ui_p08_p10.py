"""离线浏览器核对 P08 轮廓、P09 实体和 P10 偏移前后画面。"""

import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def check(run):
    p9 = Path(json.loads((run / "report.json").read_text("utf8"))["model"]).parent
    p8 = Path(json.loads((p9 / "report.json").read_text("utf8"))["p08"])
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 990}, offline=True)
        page.set_default_timeout(5000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))

        def go(path):
            page.goto((path / "index.html").resolve().as_uri())
            assert not errors, errors

        def grab(path, name):
            page.screenshot(path=str(path / (name + ".png")), full_page=True)

        def narrow():
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.set_viewport_size({"width": 1440, "height": 990})

        go(p8)
        assert "0.624" in page.inner_text("#metrics")
        for i, k in [(1, "z_top_mm"), (2, "thickness_mm"), (3, "profile_mm")]:
            page.select_option("#tabs select", str(i))
            assert k in page.inner_text("#issues")
        assert "200, 200" in page.inner_text("#why")
        grab(p8, "crossing")
        narrow()
        go(p9)
        assert "C-001" in page.inner_text("#tree") and "缺少唯一" in page.inner_text("#extra")
        grab(p9, "tree")
        for tab in ["elevated", "slope", "damaged"]:
            page.click("#tab-" + tab)
            if tab == "elevated":
                assert "6900" in page.inner_text("#diff") and "3000" in page.inner_text("#tree")
            elif tab == "slope":
                assert "0.1 m³" in page.inner_text("#volume")
            else:
                assert "3 条开边" in page.inner_text("#status")
            grab(p9, tab)
        narrow()
        go(run)
        grab(run, "original")
        before = page.evaluate("scene.toDataURL()")
        box = page.locator("#scene").bounding_box()
        assert box
        page.mouse.move(box["x"] + 50, box["y"] + 90)
        page.mouse.down()
        page.mouse.move(box["x"] + 130, box["y"] + 125, steps=5)
        page.mouse.up()
        assert page.evaluate("scene.toDataURL()") != before
        page.locator("#cut").fill("50")
        assert "1950" in page.inner_text("#z")
        grab(run, "section")
        page.click("#reset")
        assert page.evaluate("scene.toDataURL()") == before
        original = page.evaluate("document.querySelector('#plan').toDataURL()")
        page.click("#tab-shifted")
        assert "ΔX +100" in page.inner_text("#caption") and "C-001" in page.inner_text("#status")
        assert page.evaluate("document.querySelector('#plan').toDataURL()") != original
        grab(run, "shifted")
        narrow()
        page.click("#tab-restored")
        assert "告警已消失" in page.inner_text("#status")
        assert page.evaluate("document.querySelector('#plan').toDataURL()") == original
        grab(run, "restored")
        page.click("#tab-elevated")
        assert "6900" in page.inner_text("#diff")
        page.click("text=P09 导出页")
        assert "空间树" in page.inner_text("aside")
        page.click("text=P08 原记录")
        assert "退回 3" in page.inner_text("#stats")
        assert not errors, errors
        browser.close()
    print("P08–P10 离线页面通过，页面错误 0", p8, p9, run)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
