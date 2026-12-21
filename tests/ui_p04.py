"""用离线 Chrome 复核真实画布、拖框、索引、实例路径、标注与错例。"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def smoke(run):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, offline=True)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(45000)

        def loaded():
            page.wait_for_function("ready && !scheduled && document.getElementById('busy').hidden")
            assert "后台与页面一致" in page.inner_text("#check"), page.inner_text("#check")
            assert page.evaluate("found.map(r=>r.id).join(',')===meta.ids.join(',')")
            assert page.input_value("#search") == ""

        page.goto((run / "index.html").resolve().as_uri())
        loaded()
        assert page.inner_text("#counter") == "23"
        assert "电热水器" in page.inner_text("#inspect") and "C7/EFCB" in page.inner_text("#inspect")
        page.screenshot(path=str(run / "preview.png"))
        page.select_option("#kind", "DIMENSION")
        assert "1100" in page.inner_text("#inspect") and "几何量距" in page.inner_text("#inspect")
        page.select_option("#kind", "ATTRIB")
        assert "M1524" in page.inner_text("#inspect")
        page.click("#demo")
        loaded()
        assert page.inner_text("#counter") == "5"
        page.screenshot(path=str(run / "demo.png"))
        page.click("#errors")
        assert "循环引用" in page.inner_text("#log") and "XLINE" in page.inner_text("#log")
        assert page.locator("#log tbody tr").count() == 2
        page.click("#close")
        page.click("#clear")
        page.fill("#search", "M01")
        assert page.inner_text("#counter") == "2"
        page.click(".item[data-index='1']")
        assert "镜像实例" in page.inner_text("#trace")
        assert page.evaluate("found[0].id!==found[1].id&&found[0].handle===found[1].handle")
        page.click("#example")
        page.click("#box")
        pts = page.evaluate("""()=>{
            const c=document.querySelector('#flat'),b=c.getBoundingClientRect();
            return [[598,111],[725,-49]].map(p=>{const [x,y]=pos(c,p);return [x+b.left,y+b.top]})
        }""")
        page.mouse.move(*pts[0])
        page.mouse.down()
        page.mouse.move(*pts[1], steps=8)
        page.mouse.up()
        assert "名单一致" in page.inner_text("#check")
        assert page.inner_text("#counter") == "5"
        assert page.evaluate("found.every(r=>r.mirror)")
        assert "镜像实例" in page.inner_text("#trace")
        page.screenshot(path=str(run / "mirror.png"))
        page.click("#plus")
        page.click("#single")
        assert page.is_hidden("#before")
        page.click("#single")
        page.click("#demo")
        loaded()
        for cid in ("001", "002", "003", "004", "005"):
            if cid != "001":
                page.select_option("#case", cid)
                loaded()
            for key in ("architecture", "structure"):
                if page.get_attribute("#" + key, "aria-pressed") != "true":
                    page.click("#" + key)
                    loaded()
                assert page.evaluate("current.case_id===document.querySelector('#case').value")
                assert page.evaluate("current.discipline") == key
                print(cid, key, page.inner_text("#check"), flush=True)
        page.click("#demo")
        loaded()
        for width in (1100, 768, 390):
            page.set_viewport_size({"width": width, "height": 844})
            page.click("#example")
            page.wait_for_timeout(120)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        print("通过 双图、镜像、循环引用、未支持项、拖框、搜索、十图切换和窄屏")
        browser.close()


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))
