"""按固定帧率采样浏览器内的三维场景，导出无声 H.264 演示。"""
from pathlib import Path
import base64
import sys
import subprocess
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
HTML = ROOT / "showcase/case_001/CAD2BIM_三维转换演示.html"
DEST = ROOT / "artifacts/three_demo"
DEST.mkdir(parents=True, exist_ok=True)
FPS = 30
with sync_playwright() as engine:
    browser = engine.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(offline=True, viewport={"width": 1920, "height": 1080})
    page.goto(HTML.as_uri() + "?movie")
    assert page.locator("body").get_attribute("data-ready") == "1"
    encoder = subprocess.Popen([
        sys.argv[1] if len(sys.argv) > 1 else "ffmpeg", "-v", "error", "-y",
        "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
        "-an", "-c:v", "libx264", "-crf", "16", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(DEST / "CAD2BIM_三维转换演示.mp4")
    ], stdin=subprocess.PIPE)
    try:
        for i in range(FPS * 28):
            frame = base64.b64decode(page.evaluate("(t)=>window.movieFrame(t)", i / FPS))
            encoder.stdin.write(frame)
            if i % (FPS * 4) == 0:
                print("已渲染", i, "帧", flush=True)
            if i in (FPS * 5, FPS * 18, FPS * 22, FPS * 27):
                (DEST / f"frame-{i // FPS}.jpg").write_bytes(frame)
    finally:
        encoder.stdin.close()
        browser.close()
    if encoder.wait():
        raise SystemExit("视频编码失败")
    print("已写入", FPS * 28, "帧")
