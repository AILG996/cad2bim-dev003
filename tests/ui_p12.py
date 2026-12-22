"""离线操作四组核查图，逐项检查来源、跨段与链接。"""

import json
from pathlib import Path
import sys
from urllib.parse import urlparse
from urllib.request import url2pathname

from playwright.sync_api import sync_playwright


def review(run):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, offline=True)
        page.set_default_timeout(5000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((run / "index.html").resolve().as_uri())
        assert not errors, errors
        for key in ("frame", "drop", "before", "demo"):
            page.click("#" + key)
            data = json.loads((run / key / "sections.json").read_text("utf8"))
            assert page.locator("#plan .pick").count() == page.locator("tbody tr").count() == len(data)
            for url in page.locator("a").evaluate_all("els => els.map(x=>x.href)"):
                assert Path(url2pathname(urlparse(url).path)).is_file(), url
            if key == "frame":
                assert "263D" in page.inner_text("#numbers") and "240 × 500" in page.inner_text("#status")
                assert "@" in page.inner_text("#note")
            if key == "drop":
                cross = page.text_content("#cross") or ""
                assert "16.050" in cross and "400" in cross
            if key == "demo":
                page.select_option("#choice", "3")
                assert "1.32" in page.inner_text("#numbers")
            page.screenshot(path=str(run / (key + ".png")))
            for i, c in enumerate(data):
                page.select_option("#choice", str(i))
                assert c["id"] in page.inner_text("#status") and c["guid"] in page.inner_text("#trace")
                assert page.locator("#plan .on").count() == 1
            page.locator("#plan .pick").first.click()
            assert data[0]["id"] in page.inner_text("#status")
            page.locator("#list tr").nth(1).click()
            assert data[1]["id"] in page.inner_text("#status")
            page.evaluate("window.scrollTo(0,0)")
        page.click("#before")
        assert "250 × 500" in page.inner_text("#status")
        page.select_option("#choice", "0")
        page.click("#demo")
        assert "250 × 650" in page.inner_text("#status")
        page.set_viewport_size({"width": 390, "height": 844})
        for key in ("frame", "drop", "before", "demo"):
            page.click("#" + key)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()
    assert not errors, errors
    print("离线核查通过，4 组、34 条记录、全部链接、桌面与窄屏")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
