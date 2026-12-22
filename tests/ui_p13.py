"""离线操作核对页，检查全部构件和本地文件链接。"""

from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname
import sys
from playwright.sync_api import sync_playwright


def review(run):
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(offline=True, viewport={"width": 1250, "height": 970})
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_default_timeout(4000)
        page.goto((run / "index.html").resolve().as_uri())
        for group in ("raft", "roof", "steps", "gable"):
            page.click("#" + group)
            assert not errors, errors
            n = page.locator("#plan .pick").count()
            assert n and n == page.locator("tbody tr").count()
            for i in range(n):
                page.select_option("#choice", index=i)
                assert (
                    page.locator("#part")
                    .inner_text()
                    .startswith(
                        page.locator("tbody tr").nth(i).locator("td").first.inner_text()
                    )
                )
                on = page.locator("#cut path").count()
                page.uncheck("#measured")
                assert 0 < page.locator("#cut path").count() < on
                page.check("#measured")
            for url in page.locator("a").evaluate_all("els=>els.map(e=>e.href)"):
                assert Path(url2pathname(urlparse(url).path)).is_file(), url
            if group == "roof":
                page.screenshot(path=str(run / "roof.png"), full_page=True)
                page.locator("tbody tr").first.click()
                assert page.locator("#choice").evaluate("e=>e.selectedIndex") == 0
                page.locator("#plan .pick").nth(1).dispatch_event("click")
                assert page.locator("#choice").evaluate("e=>e.selectedIndex") == 1
            page.locator("#pos").press("Home")
            assert page.locator("#cut path").count() > 1
            page.locator("#pos").press("End")
            assert page.locator("#cut path").count() > 1
            page.set_viewport_size({"width": 390, "height": 850})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
                group
            )
            if group == "raft":
                page.screenshot(path=str(run / "narrow.png"), full_page=True)
            page.set_viewport_size({"width": 1250, "height": 970})
            print(group, n, "剖切、联动、链接及窄屏通过")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    review(Path(sys.argv[1]))
