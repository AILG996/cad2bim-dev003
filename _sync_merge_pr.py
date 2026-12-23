"""更新指定 PR 正文（PATCH），轮询 mergeable_state，clean 才合并。

跑法： python _sync_merge_pr.py 4 D:\\天池赛2个\\pr4_body.md
"""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

OWNER, REPO = "yk4092258-jpg", "cad2bim-dev003"
NUM = int(sys.argv[1])
BODY_FILE = sys.argv[2]

tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
if not tok:
    sys.exit("no gh token")

API = f"https://api.github.com/repos/{OWNER}/{REPO}/pulls/{NUM}"
HDR = {
    "Authorization": f"Bearer {tok}",
    "Accept": "application/vnd.github+json",
    "Content-Type": "application/json; charset=utf-8",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "cad2bim-prelim",
}


def call(url, method="GET", data=None, tries=3):
    for i in range(tries):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8") if data is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body, method=method, headers=HDR), timeout=75) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:240]
            print(f"HTTP {e.code} (try {i+1}): {txt}")
            if e.code in (403, 404, 422):
                return {"_error": e.code}
        except Exception as e:  # noqa: BLE001
            print(f"net (try {i+1}): {type(e).__name__} {str(e)[:120]}")
        time.sleep(6)
    return None


# 1) 更新正文
pr = call(API)
if not pr:
    sys.exit("read PR fail")
updated = call(API, method="PATCH", data={"body": open(BODY_FILE, encoding="utf-8").read()})
print("body updated:", bool(updated and updated.get("html_url")), "chars=", len(open(BODY_FILE, encoding="utf-8").read()))

# 2) 轮询合并状态
st = None
for n in range(10):
    d = call(API) or {}
    st = d.get("mergeable_state")
    print(f"[{n}] state={d.get('state')} mergeable={d.get('mergeable')} mergeable_state={st}")
    if st in ("clean", "dirty", "blocked"):
        break
    time.sleep(7)

if st != "clean":
    sys.exit(f"未合并：mergeable_state={st}")

# 3) 合并（保留每个 commit 的取证信息，用 merge 不用 squash）
res = call(API + "/merge", method="PUT", data={
    "merge_method": "merge",
    "sha": (d.get("head") or {}).get("sha"),
    "commit_message": f"Merge PR #{NUM}: fix 010 view-partition gate + basement no-evidence downgrade (010: 0 -> 672 valid)",
})
print("MERGE:", json.dumps(res, ensure_ascii=False)[:260])
if res and res.get("merged"):
    commits = call(f"https://api.github.com/repos/{OWNER}/{REPO}/commits?sha=codex/p25-p27-updates&per_page=4")
    if isinstance(commits, list):
        print("branch now:", " | ".join(f"{c['sha'][:7]} {c['commit']['message'].splitlines()[0][:48]}" for c in commits))
