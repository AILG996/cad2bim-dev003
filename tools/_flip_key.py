# -*- coding: utf-8 -*-
"""R166 · 验证 test_frame_preference.py 不是空测试: 临时换回旧择优键, 它必须失败。

做法: 就地备份 plan_splitter.py -> 把新键替换成旧键 -> 由调用方跑 pytest -> 本脚本 --restore 还原。
"""
import io
import sys

P = "src/cad2bim/views/plan_splitter.py"
BAK = P + ".r166bak"

NEW_A = 'key_new = (0 if cand["_split"] else 1, cand["_g_total"], cand["_area"])'
NEW_B = 'key_prev = (0 if prev["_split"] else 1, prev["_g_total"], prev["_area"]) if prev else None'
OLD_A = 'key_new = (cand["_g_total"], -cand["_split"], cand["_area"])'
OLD_B = 'key_prev = (prev["_g_total"], -prev["_split"], prev["_area"]) if prev else None'

if "--restore" in sys.argv:
    io.open(BAK, encoding="utf-8").read()  # 确认备份存在
    data = io.open(BAK, encoding="utf-8").read()
    with io.open(P + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write(data)
    import os
    os.replace(P + ".tmp", P)
    print("RESTORED from backup")
    sys.exit(0)

s = io.open(P, encoding="utf-8").read()
assert s.count(NEW_A) == 1 and s.count(NEW_B) == 1, (s.count(NEW_A), s.count(NEW_B))
with io.open(BAK, "w", encoding="utf-8", newline="\n") as f:
    f.write(s)
s = s.replace(NEW_A, OLD_A, 1).replace(NEW_B, OLD_B, 1)
with io.open(P + ".tmp", "w", encoding="utf-8", newline="\n") as f:
    f.write(s)
import os
os.replace(P + ".tmp", P)
import py_compile
py_compile.compile(P, doraise=True)
print("SWITCHED TO OLD KEY (backup at %s)" % BAK)
