"""修复 001 stair=0 的两个输入缺口（几何判据不动）。

实测依据（_flight_test.py 对照）：
  1) 001 的楼梯图层名为 `A-平-楼面-楼、电梯`（"楼"与"电梯"之间是顿号），
     而 _is_stair_layer 只认连续的"楼梯"/STAIR/STRS → 图层命中 0 个。
  2) 踏步线段全部在 INSERT 块内：顶层扫描 segs=0，展开块后 93 段。
     原 _extract_step_segments 只遍历 doc.modelspace() → 永远拿不到输入。

补上这两点后，现行几何判据（2°角度桶、重叠≥70%、间距 180–380、
梯段宽 700–2800、长 1000–7000）即可识别出参数完全合理的梯段：
  F2  : 2 条，踏步 280mm、12 级、宽 1700、长 3080
  F2-F4: 4 条，踏步 280mm、6–12 级、宽 1215–1540
  F5  : 4 条，踏步 280mm、12 级、宽 1275–1600
故仅改输入源，不放宽任何阈值；另加 Stairway 的 aspect 安全网
（梯段宽/踏步间距 ∈ [2,25]，<2 视为填充斜线、>25 视为表格行）。
"""

from pathlib import Path

p = Path("src/cad2bim/elements/stair_railing_detector.py")
t = p.read_text(encoding="utf-8")

# --- 1) 图层判定：兼容"楼、电梯"等中国施工图写法 ---
old_layer = '''def _is_stair_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if any(skip in u for skip in ("RAIL", "TEXT", "DIM", "IDEN", "SYMB", "TAB")):
        return False
    if any(skip_cn in layer_name for skip_cn in ("栏杆", "栏板", "扶手", "文字", "标注")):
        return False
    return any(k in u for k in ("STRS", "STAIR")) or ("楼梯" in layer_name)'''
new_layer = '''def _is_stair_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if any(skip in u for skip in ("RAIL", "TEXT", "DIM", "IDEN", "SYMB", "TAB")):
        return False
    if any(skip_cn in layer_name for skip_cn in ("栏杆", "栏板", "扶手", "文字", "标注")):
        return False
    if any(k in u for k in ("STRS", "STAIR")):
        return True
    # 中国施工图常把楼梯与电梯并在一层，写法如 `A-平-楼面-楼、电梯`、
    # `楼梯及电梯`；"楼、电梯"里不含连续的"楼梯"二字，需按顿号/及/与形式单独认。
    if any(k in layer_name for k in ("楼梯", "踏步", "梯段", "楼、电梯", "楼电梯", "楼梯间")):
        return True
    return False'''
assert old_layer in t, "stair layer fn anchor missing"
t = t.replace(old_layer, new_layer, 1)

# --- 2) 线段采集：遍历展开后的实体（含 INSERT 块内） ---
old_loop = """    segs: list[dict] = []
    for ent in doc.modelspace():
        if not _is_stair_layer(ent.dxf.layer):
            continue
        et = ent.dxftype()"""
new_loop = """    segs: list[dict] = []
    # 初赛多张图纸把整层平面图做成 AR_SHEET_xx 块，踏步线全部在块内；
    # 只遍历 modelspace 会一条都取不到。iter_filtered_entities 会按图层谓词
    # 递归展开 INSERT，并处理图层继承。
    for ent in iter_filtered_entities(doc, _is_stair_layer):
        et = ent.dxftype()"""
assert old_loop in t, "step segment loop anchor missing"
t = t.replace(old_loop, new_loop, 1)

# --- 3) Stairway aspect 安全网（防填充斜线/表格行误判为梯段） ---
old_gate = """                if not (700.0 <= flight_w <= 2800.0 and 1000.0 <= flight_len <= 7000.0):
                    continue"""
new_gate = """                if not (700.0 <= flight_w <= 2800.0 and 1000.0 <= flight_len <= 7000.0):
                    continue
                # 梯段宽 / 踏步间距 必须落在 [2, 25]：过小是填充斜线，过大是表格行。
                # （判据借自 Stairway-to-heaven 的 min_aspect/max_aspect 规则）
                if tread_mm <= 0 or not (2.0 <= flight_w / tread_mm <= 25.0):
                    continue
                gm = statistics.fmean(gaps) if gaps else 0.0
                if gm <= 0 or statistics.pstdev(gaps) / gm > 0.35:
                    continue"""
if old_gate in t:
    t = t.replace(old_gate, new_gate, 1)
    print("aspect gate applied")
else:
    print("aspect gate anchor not found — skip (geometry gate lives elsewhere)")

if "import statistics" not in t:
    t = t.replace("import math\n", "import math\nimport statistics\n", 1)

p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print("stair input fix applied")
