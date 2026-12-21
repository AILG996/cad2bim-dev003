"""离线 Chrome 检查实际叠图、手算副本、错位与恢复。"""

from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


def check(run):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 920}, offline=True)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(15000)
        url = (run / "index.html").resolve().as_uri()

        def ready():
            page.wait_for_function("!main.hidden && !raf && w>200 && h>200")
            assert page.evaluate("ctx.getImageData(0,0,canvas.width,canvas.height).data.some(v=>v)")

        def choose(cid):
            page.select_option("#case", cid)
            page.wait_for_function("id=>data?.cid===id", arg=cid)
            ready()

        def floor(label):
            page.locator("#floors button").filter(has_text=label).first.click()
            ready()

        page.goto(url)
        ready()
        assert page.inner_text("#az") == "3900" and page.inner_text("#sz") == "3800"
        assert page.inner_text("#fc") == "3" and page.inner_text("#hc") == "15"
        page.screenshot(path=str(run / "preview.png"))
        view = page.evaluate("cam")
        for key in ["arch", "aligned", "raw", "fit", "test", "arrow"]:
            page.click("#" + key)
            ready()
            assert page.evaluate("cam") == view
            page.click("#" + key)
        page.click("#both")
        ready()
        assert page.evaluate("cam.k") < view["k"] and page.is_checked("#raw")
        page.click("#home")
        page.uncheck("#raw")
        page.click("#fitTab")
        assert page.locator("#points tbody tr").count() == 3
        page.click("#backTab")
        assert "往返误差" in page.inner_text("#points")
        page.click("#checkTab")
        page.click("#points tbody tr:first-child")
        page.click("#focus")
        assert page.evaluate("cam.k") > view["k"]
        page.click("#home")
        original = page.evaluate("JSON.stringify(q)")
        page.click("#inject")
        ready()
        assert page.inner_text("#max") == "20.000" and page.inner_text("#status") == "偏差超限"
        assert "ΔX 20.000" in page.inner_text("#notice") and "ΔY 0.000" in page.inner_text("#notice")
        assert page.evaluate("cam") == view
        assert page.evaluate("""()=>{const r=q.rows.find(v=>v.role==="留出"&&v!==selected),[x,y]=screen(r.target_mm);
        const a=ctx.getImageData(x+15,y-3,8,6).data;return a.some((v,i)=>i%4===0&&v>240&&a[i+1]<140&&a[i+2]<120)}""")
        page.screenshot(path=str(run / "offset.png"))
        page.click("#restore")
        assert page.inner_text("#max") == "0.000" and page.evaluate("JSON.stringify(q)") == original
        page.click("#basis")
        assert "平移" in page.inner_text("#levelBody")
        page.click("#close")
        floor("闷顶")
        assert "缺同层" in page.inner_text("#notice") and page.is_disabled("#inject")
        choose("002")
        floor("5 层")
        page.click("#levelsBtn")
        assert all(
            v in page.inner_text("#levelBody")
            for v in ("16050", "16450", "16500", "五层卫生间", "-4500", "题面第 11 行")
        )
        page.screenshot(path=str(run / "levels.png"))
        page.locator("#heightTable tr[data-z]").first.click()
        assert "-4.500" in page.inner_text("#levelBody")
        page.click("#close")
        choose("003")
        floor("屋面")
        assert page.inner_text("#az") == "19500" and page.inner_text("#sz") == "19500"
        choose("004")
        floor("4 层")
        assert page.inner_text("#max") == "100.000" and "ΔX -100.000" in page.inner_text("#notice")
        page.screenshot(path=str(run / "review.png"))
        floor("2 层")
        assert "P06 暂缓" in page.inner_text("#notice")
        choose("005")
        floor("2 层")
        assert page.input_value("#pair") == "F2-03"
        page.select_option("#pair", "F2-01")
        assert page.is_disabled("#inject")
        page.click("#demo")
        ready()
        for mode, issue in [("镜像", "镜像"), ("缩放", "超限"), ("仅两点", "证据不足"), ("共线", "证据不足")]:
            page.locator("#samples button").filter(has_text=mode).click()
            ready()
            assert issue in page.inner_text("#notice")
        page.click("#source")
        assert "结构板顶缺值" in page.inner_text("#levelBody") and "冲突" in page.inner_text("#levelBody")
        page.click("#close")
        page.click("#exit")
        ready()
        page.set_viewport_size({"width": 390, "height": 820})
        ready()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.goto(url + "#demo")
        page.reload()
        ready()
        assert page.evaluate("isDemo")
        assert not errors, errors
        browser.close()
    print(
        "离线 Chrome 通过，五题、六个图层开关、固定视角、20 mm 右箭头与恢复、标高原文、暂缓、自测与窄屏，错误 0"
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
