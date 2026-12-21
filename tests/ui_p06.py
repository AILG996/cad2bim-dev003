"""离线浏览器复核。验证实际画布、层开关和回退保护。"""

import sys
from pathlib import Path
from playwright.sync_api import sync_playwright


def check(run):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, offline=True)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(30000)

        def ready():
            page.wait_for_function(
                "view && !raf && !document.querySelector('main').hidden && canvas.width>300"
            )
            assert page.evaluate("ctx.getImageData(0,0,canvas.width,canvas.height).data.some(v=>v)")

        page.goto((run / "index.html").resolve().as_uri())
        ready()
        assert "582440.594" in page.inner_text("#detail")
        assert page.locator("#list button").first.locator("strong").inner_text() == "1"
        page.screenshot(path=str(run / "preview.png"))
        page.locator("#list button").first.click()
        assert "两端同号" in page.inner_text("#detail") and "DOTE" in page.inner_text("#detail")
        page.click("[data-tab=issues]")
        assert page.locator("#list button").count() == 9
        page.click("[data-tab=points]")
        page.fill("#search", "1A")
        assert page.locator("#list button").count() == 1
        for key in ("base", "pieces", "joined", "circle", "leader", "point", "review"):
            page.uncheck("#ly-" + key)
            ready()
            page.check("#ly-" + key)
        page.check("#ly-anchors")
        ready()
        page.uncheck("#ly-anchors")
        initial = page.evaluate("k")
        page.click("#plus")
        assert page.evaluate("k") > initial
        page.click("#reset")
        assert abs(initial - page.evaluate("k")) < 1e-8
        for cid in ("001", "002", "003", "004", "005"):
            page.select_option("#cases", cid)
            ready()
            for name in ("architecture", "structure"):
                page.select_option("#disc", name)
                ready()
                assert (
                    page.evaluate("view.case_key") == "sample:" + cid
                    and page.evaluate("view.discipline") == name
                )
        page.select_option("#held", "0")
        ready()
        assert "暂不交给 P07" in page.inner_text("#signal") and page.evaluate("view.counts.points") == 0
        page.select_option("#held", "3")
        ready()
        assert "不符" in page.inner_text("#signal") and "9000 / 5000" in page.inner_text("#checks")
        page.screenshot(path=str(run / "held.png"))
        page.click("#demo")
        ready()
        assert "3000，2000" in page.inner_text("#detail")
        page.click("[data-mode=move]")
        ready()
        assert "3000，2000" in page.inner_text("#detail")
        page.screenshot(path=str(run / "shift.png"))
        xy = page.evaluate("screen([3900,7400])")
        page.locator("#cad").click(position={"x": xy[0], "y": xy[1]})
        assert "3900，7400" in page.inner_text("#detail") and "LT" in page.inner_text("#detail")
        for key, count in (("mask", 0), ("parallel", 2), ("conflict", 0), ("base", 1)):
            page.click(f"[data-mode={key}]")
            ready()
            assert page.evaluate("view.intersections.length") == count
        page.click("#real")
        ready()
        assert page.evaluate("view.sheet_number") == "10"
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.goto((run / "index.html").resolve().as_uri() + "#demo")
        page.reload()
        ready()
        assert page.evaluate("sample")
        assert not errors, errors
        browser.close()
    print("离线 Chrome 通过，五题双专业、八层开关、画布选取、暂缓跳转、五种自测和窄屏，错误 0")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
