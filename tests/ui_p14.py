"""离线验证 P14 核对页的图层、筛选、剖选和手算。"""

from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def review(run):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 945}, offline=True)
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto((run / "index.html").resolve().as_uri())
        assert not errors, errors
        assert page.locator("#list button").count() == page.locator(".pick").count() > 0
        for link in page.locator("footer a").all():
            assert (run / str(link.get_attribute("href"))).is_file()
        page.screenshot(path=str(run / "overview.png"), full_page=True)
        page.fill("#query", "E5AE")
        page.click("#focus")
        assert "3560 mm" in page.inner_text("#nums")
        assert "F2-KZ4-2-C-A69" in page.inner_text("#source")
        page.screenshot(path=str(run / "cut.png"), full_page=True)
        page.click("#raw")
        assert (
            not page.locator("#overlay path").count()
            and page.locator("#base path").count()
        )
        page.click("#raw")
        for k in ("base", "dim", "cols", "pair", "mid", "no", "id"):
            page.click("#l_" + k)
            page.click("#l_" + k)
        page.click("#held")
        page.select_option("#reason", label="与 P11 待核柱重叠")
        assert page.locator("#list button").count() == 5
        page.click("#focus")
        page.screenshot(path=str(run / "held.png"), full_page=True)
        page.click("#excluded")
        page.fill("#query", "904B")
        page.click("#focus")
        assert "240" in page.inner_text("#source") and "DIMENSION" in page.inner_text(
            "#source"
        )
        page.screenshot(path=str(run / "dimension.png"), full_page=True)
        page.click("#rejected")
        page.select_option("#reason", label="没有共同投影")
        assert page.locator("#list button").count() > 0
        page.click("#edges")
        page.fill("#query", "E575")
        assert "E576" in page.inner_text("#hint")
        page.click("#demo")
        assert "(1000, 100)" in page.inner_text("#source")
        page.click("#next")
        assert "(4000, 100)" in page.inner_text("#source")
        page.click("#next")
        assert "5000 mm" in page.inner_text("#nums")
        page.screenshot(path=str(run / "demo.png"), full_page=True)
        page.click("#next")
        assert "不成墙" in page.inner_text("#hint")
        page.click("#pairs")
        page.set_viewport_size({"width": 390, "height": 860})
        page.click("#fit")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(run / "narrow.png"), full_page=True)
        assert not errors, errors
        browser.close()
        print("六个视图、图层、待核柱、尺寸线、手算和窄屏通过")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
