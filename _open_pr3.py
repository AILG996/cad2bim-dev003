"""绕开 gh 的 --input 解析问题，用标准库直接 POST 创建 PR #3。

token 由 `gh auth token` 提供（不落盘、不打印）。payload 读 pr3.json 原始 UTF-8 字节。
"""

import json
import subprocess
import sys
import urllib.error
import urllib.request

tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
if not tok:
    sys.exit("no gh token")

payload = open("pr3.json", "rb").read()
json.loads(payload.decode("utf-8"))  # 先自检 JSON 合法
print(f"payload bytes={len(payload)}")

req = urllib.request.Request(
    "https://api.github.com/repos/yk4092258-jpg/cad2bim-dev003/pulls",
    data=payload,
    method="POST",
    headers={
        "Authorization": f"Bearer {tok}",
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "cad2bim-prelim",
    },
)
try:
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read().decode("utf-8"))
    print("CREATED", d["number"], d["html_url"], "state=", d["state"],
          "base=", d["base"]["ref"], "head=", d["head"]["sha"][:7], "mergeable_state=", d.get("mergeable_state"))
except urllib.error.HTTPError as e:
    print("HTTPError", e.code, e.read().decode("utf-8", "replace")[:400])
except Exception as e:  # noqa: BLE001
    print("ERR", type(e).__name__, str(e)[:200])
