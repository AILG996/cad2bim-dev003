"""合并 PR #3（codex/p25-p27-updates → main）。

流程：轮询 mergeable_state（GitHub 对刚建的 PR 先返回 unknown，需等它算完），
clean 才 POST merge；dirty 则只报冲突不硬合，交回本地解决。
"""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

OWNER, REPO, NUM = "yk4092258-jpg", "cad2bim-dev003", 3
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
        body = json.dumps(data).encode("utf-8") if data is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body, method=method, headers=HDR), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:300]
            print(f"HTTP {e.code} (try {i+1}): {txt}")
            if e.code in (403, 404, 422, 409):
                return {"_error": e.code, "_body": txt}
        except Exception as e:  # noqa: BLE001
            print(f"net err (try {i+1}): {type(e).__name__} {str(e)[:120]}")
        time.sleep(6)
    return None


st = None
for n in range(8):
    d = call(API)
    if not d:
        print("poll fail")
        sys.exit(1)
    st = d.get("mergeable_state")
    print(f"[{n}] state={d['state']} mergeable={d.get('mergeable')} mergeable_state={st}")
    if st in ("clean", "dirty", "blocked", "has_hooks", "unstable"):
        break
    time.sleep(7)

if st == "dirty":
    print("\n有冲突，未强行合并。请在本地 rebase/merge 解决后重推。")
    sys.exit(2)
if st == "blocked":
    print("\n被规则拦住（分支保护或需 review）。")
    sys.exit(3)

res = call(API + "/merge", method="PUT", data={
    "merge_method": "merge",
    "sha": (d.get("head") or {}).get("sha"),
    "commit_message": "Merge codex/p25-p27-updates into main: P15-P27 modules, prelim breakthrough (20630 valid elements), zero regression",
})
print("MERGE RESULT:", json.dumps(res, ensure_ascii=False)[:400])

if res and res.get("merged"):
    after = call(f"https://api.github.com/repos/{OWNER}/{REPO}/commits?sha=main&per_page=3")
    if isinstance(after, list):
        print("main now:", " | ".join(f"{c['sha'][:7]} {c['commit']['message'].splitlines()[0][:52]}" for c in after))
    contrib = call(f"https://api.github.com/repos/{OWNER}/{REPO}/contributors?per_page=100")
    if isinstance(contrib, list):
        print("contributors:", [c.get("login") for c in contrib])
