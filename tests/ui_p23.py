"""离线验证 P23 结构合拢 3D 页。"""

from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


def review(run):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            headless=True,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1400, "height": 900}, offline=True)
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto((run / "index.html").resolve().as_uri())
        page.wait_for_timeout(800)
        assert not errors, errors
        assert page.locator("#n").inner_text() == "199"
        assert page.locator("#s").inner_text() == "188"
        assert page.locator("#t").inner_text().replace(",", "") == "3272"
        labels = page.locator("#layers label").all_inner_texts()
        assert any("柱" in text and "12" in text for text in labels)
        assert any("屋面" in text and "6" in text for text in labels)
        page.screenshot(path=str(run / "iso.png"), full_page=True)
        page.click("#onlyStruct")
        page.wait_for_timeout(300)
        page.screenshot(path=str(run / "structure.png"), full_page=True)
        page.click("#onlyStair")
        page.wait_for_timeout(300)
        page.screenshot(path=str(run / "stair.png"), full_page=True)
        page.click("#all")
        page.click("#top")
        page.wait_for_timeout(300)
        page.screenshot(path=str(run / "top.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("199 构件、188 独立几何、3272 三角面；结构/楼梯图层与窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
