# -*- coding: utf-8 -*-
"""把本仓历史里的 QQ 邮箱署名重写为 GitHub noreply（个人信息泄漏消除）。

为什么必须做：12-24 在旧 repo（../repo）已清除过一次，但本工作区是新 clone，
**没有 local user.email**，于是继承了 global 的 `3800047295@qq.com`
→ 12-24~12-26 共 86 个 commit 带着可关联真人的 QQ 号推到了公开仓库 origin/main。
QQ 号 = 真实身份线索，公开仓库里属于必须消除的 PII。

手法沿用 12-24 的成功经验：filter-branch 的 env-filter 片段含空格，
直接用 PowerShell 敲会被拆参失败，因此改用 subprocess **参数数组**传递。
每步都有备份与复核：bundle → 重写 → 清 refs/original → reflog expire → gc → 复扫计数 → force-with-lease。
"""
import os
import subprocess
import sys

QQ = "3800047295@qq.com"
NOREPLY = "344219690+AILG996@users.noreply.github.com"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = os.path.join(ROOT, "rewrite_backup_20261226.bundle")

SCRIPT = (
    'if [ "$GIT_AUTHOR_EMAIL" = "%s" ]; then export GIT_AUTHOR_EMAIL="%s"; fi; '
    'if [ "$GIT_COMMITTER_EMAIL" = "%s" ]; then export GIT_COMMITTER_EMAIL="%s"; fi;'
) % (QQ, NOREPLY, QQ, NOREPLY)


def run(args, **kw):
    print("$", " ".join(args[:3]), "..." if len(args) > 3 else "")
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", **kw)
    if r.stdout.strip():
        print(r.stdout.strip()[-2000:])
    if r.returncode != 0 and r.stderr.strip():
        print("STDERR:", r.stderr.strip()[-2000:])
    return r


def count_qq():
    r = subprocess.run(["git", "log", "--all", "--format=%ae%n%ce"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return sum(1 for line in r.stdout.splitlines() if line.strip().lower() == QQ)


def main():
    do_push = "--push" in sys.argv
    print("重写前 QQ 邮箱出现次数(author+committer):", count_qq())

    # 1) 完整历史备份，可整仓还原
    b = run(["git", "bundle", "create", BUNDLE, "--all"])
    if b.returncode != 0:
        print("备份失败，停止（不冒险重写）")
        return 1
    print("备份:", BUNDLE, os.path.getsize(BUNDLE), "bytes")

    env = dict(os.environ)
    env["FILTER_BRANCH_SQUELCH_WARNING"] = "1"

    # 2) 重写
    run(["git", "filter-branch", "-f", "--env-filter", SCRIPT, "--", "--all"], env=env)

    # 3) 清备份引用与不可达对象
    refs = subprocess.run(["git", "for-each-ref", "--format=%(refname)", "refs/original/"],
                          cwd=ROOT, capture_output=True, text=True).stdout.split()
    for ref in refs:
        run(["git", "update-ref", "-d", ref])
    run(["git", "reflog", "expire", "--expire=now", "--all"])
    run(["git", "gc", "--prune=now", "--aggressive"], env=env)

    left = count_qq()
    print("重写后 QQ 邮箱出现次数:", left)
    if left:
        print("仍有残留，不推送，人工介入")
        return 2

    if do_push:
        r = run(["git", "push", "--force-with-lease", "origin", "main"])
        print("push rc =", r.returncode)
        return r.returncode
    print("\n本地重写完成（未推送）。确认无误后加 --push 执行 force-with-lease。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
