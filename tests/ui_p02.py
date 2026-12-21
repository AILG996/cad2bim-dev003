"""可选的查看器交互回归。在装有 Playwright 和 Chrome 的测试环境中运行。"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def smoke(real, demo):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(real.resolve().as_uri())
        page.wait_for_selector("#orient")
        assert "E7BE" in page.inner_text("#detail")
        assert "3,851" in page.inner_text("#count")
        page.screenshot(path=str(real.parent / "preview.png"))
        page.click("#enlarge")
        page.wait_for_timeout(150)
        assert page.evaluate("project(selection.a)[0]>project(selection.b)[0]")
        page.screenshot(path=str(real.parent / "endpoints.png"))
        pos = page.locator("#cad").bounding_box()
        mid = (pos["x"] + pos["width"] / 2, pos["y"] + pos["height"] / 2)
        page.mouse.click(*mid)
        assert "E7BE" in page.inner_text("#detail")
        page.mouse.move(*mid)
        prev_scale = page.evaluate("unit")
        page.mouse.wheel(0, -100)
        page.wait_for_function("s=>unit>s", arg=prev_scale)
        before = page.evaluate("cx")
        page.mouse.down()
        page.mouse.move(mid[0] + 30, mid[1] + 25, steps=3)
        page.mouse.up()
        assert page.evaluate("cx") != before
        page.click("#fit")
        page.click("#focus")
        page.fill("#search", "7523")
        page.press("#search", "Enter")
        assert "DASH" in page.inner_text("#detail")
        page.click("#metaBtn")
        assert "32" in page.inner_text("#gridBox")
        for number, term in [
            (1, "$INSUNITS"),
            (2, "LINE"),
            (3, "0A-S-WALL"),
            (4, "DASH"),
            (5, "A$C9a85bc8c"),
            (6, "A$C9a85bc8c"),
            (7, "D95F"),
        ]:
            page.click(f"#tabs [data-i='{number}']")
            page.fill("#find", term)
            assert term in page.inner_text("#gridBox")
        page.click("#close")
        page.fill("#search", "INVALID")
        assert page.is_disabled("#focus")
        page.click("#reset")
        page.select_option("#kind", "exact")
        assert page.inner_text("#count") == "3"
        page.select_option("#kind", "near")
        assert page.inner_text("#count") == "4"
        page.select_option("#kind", "vertical")
        assert page.inner_text("#count") == "0"
        page.click("#reset")
        page.select_option("#layer", "0A-S-WALL")
        assert page.inner_text("#count") == "671"
        page.click("#next")
        assert page.inner_text("#page").startswith("2 /")
        page.click("#structure")
        assert page.inner_text("#count") == "2,160"
        assert "E7BE" not in page.inner_text("#detail")
        for cid, count in [("002", "4,558"), ("003", "1,649"), ("004", "32,997"), ("005", "12,917")]:
            page.select_option("#case", cid)
            assert page.inner_text("#count") == count
            assert "$INSUNITS = 0" in page.inner_text("#units")
        page.click("#architecture")
        assert page.inner_text("#count") == "19,756"
        for width in (1280, 768, 390):
            page.set_viewport_size({"width": width, "height": 840})
            page.wait_for_timeout(100)
            assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.set_viewport_size({"width": 1366, "height": 850})
        page.goto(demo.resolve().as_uri())
        page.wait_for_selector("#orient")
        assert "纯竖向" in page.inner_text("#detail")
        assert "XZ" in page.inner_text("#detail")
        page.screenshot(path=str(demo.parent / "preview.png"))
        for label, direction in [("向左", -1), ("向右", 1)]:
            page.select_option("#layer", label)
            assert page.evaluate("Math.sign(selection.b[0]-selection.a[0])") == direction
        assert not errors, errors
        print("P02 浏览器实测通过：切图、筛选、点选、拖动、缩放、数据表、原始方向、竖线和窄屏。")
        browser.close()


if __name__ == "__main__":
    smoke(Path(sys.argv[1]), Path(sys.argv[2]))
