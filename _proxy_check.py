"""实测：我们初赛图纸里的代理实体到底藏没藏几何（gh-harvest 结论验证）。

判据来自 dwg-quantity-takeoff 的 08_proxy_to_geom.py 思路：
ezdxf ACAD_PROXY_ENTITY.virtual_entities() 只在 DWG 保存时开启 PROXYGRAPHICS 才有内容。
跑法： python _proxy_check.py
"""

import ezdxf

CASES = ["004", "005", "010", "001", "002"]

for case in CASES:
    for kind in ("architecture", "structure"):
        p = f"data/preliminary/{case}/input/{kind}.dxf"
        try:
            doc = ezdxf.readfile(p)
        except Exception as e:  # noqa: BLE001
            print(f"{case}/{kind}: read fail {str(e)[:50]}")
            continue
        pg = doc.header.get("$PROXYGRAPHICS", "(无此头变量)")
        n = ok = empty = err = 0
        sample_types = None
        for e in doc.modelspace():
            if e.dxftype() in ("ACAD_PROXY_ENTITY", "ACAD_PROXY_OBJECT"):
                n += 1
                try:
                    ch = list(e.virtual_entities())
                    if ch:
                        ok += 1
                        if sample_types is None:
                            sample_types = [c.dxftype() for c in ch[:8]]
                    else:
                        empty += 1
                except Exception:  # noqa: BLE001
                    err += 1
        print(f"{case}/{kind}: PROXYGRAPHICS={pg} 代理={n} 可炸出={ok} 空={empty} 异常={err}"
              + (f" 样例子实体={sample_types}" if sample_types else ""))
