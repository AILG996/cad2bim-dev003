"""用 subprocess 参数数组重写历史提交邮箱，彻底绕开 PowerShell 对引号/`$`/`--` 的解析破坏。

前两次 `git filter-branch` 都被 PowerShell 拆参后报 usage（连 --mail-filter 是否支持都无从判断），
所以这里把 shell 片段作为**单个 argv** 交给 git，git 内部再交给 sh 执行。

跑法： python _rewrite_mail.py
"""

import subprocess
import sys

QQ = "3800047295@qq.com"
NOREPLY = "344219690+AILG996@users.noreply.github.com"

EF = (
    f'if [ "$GIT_AUTHOR_EMAIL" = "{QQ}" ]; then export GIT_AUTHOR_EMAIL="{NOREPLY}"; fi; '
    f'if [ "$GIT_COMMITTER_EMAIL" = "{QQ}" ]; then export GIT_COMMITTER_EMAIL="{NOREPLY}"; fi'
)

r = subprocess.run(
    ["git", "filter-branch", "-f", "--tag-name-filter", "cat", "--env-filter", EF, "--", "--all"],
    capture_output=True, text=True, encoding="utf-8", errors="replace",
)
print("rc =", r.returncode)
out = (r.stdout or "").strip().splitlines()
err = (r.stderr or "").strip().splitlines()
for line in out[-6:]:
    print("  out:", line)
for line in err[-8:]:
    print("  err:", line)

if r.returncode != 0:
    sys.exit(1)

mail = subprocess.run(["git", "log", "--all", "--format=%ae"], capture_output=True, text=True).stdout
uniq = sorted(set(mail.split()))
print("\n重写后全部作者邮箱:", uniq)
print("QQ 邮箱残留:", "YES 仍在" if QQ in uniq else "NO 已清除")
