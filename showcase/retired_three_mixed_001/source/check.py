"""离线检查 Three.js 演示的时间轴、选取、楼层与导出操作。"""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/three_demo"
OUT.mkdir(parents=True, exist_ok=True)
url = (ROOT / "showcase/case_001/CAD2BIM_三维转换演示.html").as_uri()
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    page = b.new_page(viewport={"width": 1440, "height": 900}, offline=True)
    page.set_default_timeout(7000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)
    page.goto(url)
    assert not errors, errors
    assert page.locator("body").get_attribute("data-ready") == "1"
    assert page.locator("#rows button").count() == 9
    assert page.inner_text("#count").startswith("611 / 611")
    page.screenshot(path=str(OUT / "main.png"))
    page.mouse.click(813, 408)
    assert page.locator("#inspect").is_visible()
    print("点选", page.inner_text("#inspect h3"))
    page.keyboard.press("Escape")
    page.click("#all")
    assert page.inner_text("#count").startswith("0 / 611")
    page.click("#all")
    page.click("#rows button:last-child")
    assert page.inner_text("#count").startswith("605 / 611")
    page.click("#rows button:last-child")
    page.click("#plan")
    page.wait_for_timeout(890)
    page.screenshot(path=str(OUT / "plan.png"))
    for i in (1, 2, 3):
        page.click(f"#floors button:nth-child({i})")
        assert ["首层", "二层", "三层"][i - 1] in page.inner_text("#count")
    page.click("#explode")
    page.wait_for_timeout(900)
    assert page.locator(".level:visible").count() == 4
    page.screenshot(path=str(OUT / "explode.png"))
    for key in ("rotate", "ghost", "plus", "minus", "reset", "ghost"):
        page.click("#" + key)
    page.click("#steps button:nth-child(2)")
    assert page.inner_text("#count").startswith("168 / 611")
    page.screenshot(path=str(OUT / "structure.png"))
    page.click("#steps button:last-child")
    page.click("#speed")
    page.click("#speed")
    assert page.inner_text("#speed") == "2×"
    page.click("#play")
    page.wait_for_function("document.getElementById('scrub').valueAsNumber > 40 && document.getElementById('scrub').valueAsNumber < 1600")
    page.click("#play")
    value = page.input_value("#scrub")
    page.wait_for_timeout(240)
    assert page.input_value("#scrub") == value
    page.click("#play")
    page.wait_for_function("document.getElementById('scrub').valueAsNumber === 1800", timeout=26000)
    assert page.inner_text("#count").startswith("611 / 611")
    with page.expect_download() as event:
        page.click("#screenshot")
    assert event.value.path().stat().st_size > 50000
    page.click("#info")
    assert page.locator("dialog").is_visible()
    page.click("#close")
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(300)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.screenshot(path=str(OUT / "phone.png"))
    page.click("#fold")
    assert page.locator("#layers").is_visible()
    assert not errors, errors
    b.close()
    print("离线播放、暂停、变速、全程 611 构件、三层平面、分层标注、图层、截图和手机宽度检查通过")
