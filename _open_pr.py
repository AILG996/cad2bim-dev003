"""通用开 PR：python _open_pr.py <base> <head> <title> <body_file>

用标准库直接 POST，绕开 gh api --input 的解析报错与 graphql 502。
"""

import json
import subprocess
import sys
import urllib.error
import urllib.request

OWNER, REPO = "yk4092258-jpg", "cad2bim-dev003"
base, head, title, body_file = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
if not tok:
    sys.exit("no gh token")

payload = json.dumps({
    "title": title,
    "head": head,
    "base": base,
    "body": open(body_file, encoding="utf-8").read(),
}, ensure_ascii=False).encode("utf-8")

req = urllib.request.Request(
    f"https://api.github.com/repos/{OWNER}/{REPO}/pulls",
    data=payload, method="POST",
    headers={
        "Authorization": f"Bearer {tok}",
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "cad2bim-prelim",
    },
)
for i in range(3):
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            d = json.loads(r.read().decode("utf-8"))
        print("CREATED", d["number"], d["html_url"], "base=", d["base"]["ref"],
              "head=", d["head"]["sha"][:7], "mergeable_state=", d.get("mergeable_state"))
        break
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code} (try {i+1}):", e.read().decode("utf-8", "replace")[:220])
    except Exception as e:  # noqa: BLE001
        print(f"net (try {i+1}):", type(e).__name__, str(e)[:140])
