"""在离线 Chrome 里验证真实页面的定位、吸附、换图、证据和等比例缩放。"""

import sys
from pathlib import Path
from playwright.sync_api import sync_playwright


def smoke(run):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, offline=True)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(10000)
        page.goto((run / "index.html").resolve().as_uri(), timeout=60000)
        page.wait_for_selector("#length")
        assert page.inner_text("#length") == "120.000"
        assert page.evaluate("selection.handle==='E7BE' && project(selection.a)[0]>project(selection.b)[0]")
        page.screenshot(path=str(run / "preview.png"))
        page.fill("#search", "e7be")
        page.press("#search", "Enter")
        page.click("#ruler")
        for p in ("a", "b"):
            xy = page.evaluate(
                "p=>{const r=cv.getBoundingClientRect(),v=project(selection[p]);return [r.left+v[0],r.top+v[1]]}",
                p,
            )
            page.mouse.click(*xy)
        note = page.inner_text("#rulerNote")
        assert "两端已吸附" in note and "120.000 mm" in note and "ΔX -120" in note, note
        page.click("#plus")
        assert page.inner_text("#rulerNote") == note
        page.screenshot(path=str(run / "ruler.png"))
        page.click("#structure")
        assert page.is_hidden("#rulerNote")
        assert page.evaluate(
            "!measuring && !points.length && selection.handle!=='E7BE' && info.discipline==='structure'"
        )
        assert not page.input_value("#search")
        page.select_option("#case", "002")
        assert "单位码 0" in page.inner_text("#basis")
        page.click("#unitBtn")
        assert page.inner_text("#gridBox").count("WARNING") == 7
        page.click("[data-i='10']")
        assert page.locator("#gridBox tbody tr").count() == 24
        page.click("[data-i='11']")
        assert page.locator("#gridBox tbody tr").count() == 10
        page.click("#close")
        page.select_option("#case", "004")
        page.select_option("#kind", "exact")
        assert "已隔离" in page.inner_text("#detail") and "无平面方向" in page.inner_text("#detail")
        page.fill("#search", "FFFFF00000")
        assert page.is_hidden("#length")
        page.click(".sampleLink")
        page.wait_for_selector("#length")
        assert page.inner_text("#length") == "1000.000"
        page.screenshot(path=str(run / "demo/preview.png"))
        for action in ("minus", "plus", "plus", "fit"):
            page.click("#" + action)
            page.wait_for_function("!scheduled")
            sides = page.evaluate(
                "lines.slice(0,4).map(l=>{const [x,y]=project(l.a),[u,v]=project(l.b);return Math.hypot(x-u,y-v)})"
            )
            assert max(sides) - min(sides) < 1e-6
            assert page.inner_text("#length") == "1000.000"
            assert page.evaluate(
                "Math.abs(parseFloat($('scaleValue').textContent)*unit-$('tick').getBoundingClientRect().width)<0.05"
            )
        page.click("[data-index='1']")
        assert page.inner_text("#length") == "1000.000"
        page.click("[data-index='4']")
        assert page.inner_text("#length") == "5.000"
        page.click("#unitBtn")
        assert "AlreadyConvertedError" in page.inner_text("#gridBox")
        page.click("#close")
        page.set_viewport_size({"width": 390, "height": 844})
        page.click("#fit")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "demo/narrow.png"), full_page=True)
        assert not errors, errors
        print("通过 离线定位、吸附、切图、7 张告警、24 段轴距、隔离、四边等长、比例尺、重复换算记录、窄屏")
        browser.close()


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))
