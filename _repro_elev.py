import ezdxf

from cad2bim.exceptions import InvalidGeometryError
from cad2bim.geo.elevation_extractor import extract_storey_elevations

views = [
    {"view_id": "F1", "storey_ids": ["F1"], "is_roof": False},
    {"view_id": "F2", "storey_ids": ["F2"], "is_roof": False},
    {"view_id": "F3", "storey_ids": ["F3"], "is_roof": False},
]

doc_arch = ezdxf.new("R2010")  # 空建筑图

doc_struct_col = ezdxf.new("R2010")
msps = doc_struct_col.modelspace()
for val_txt, y in (("0.000", 5000.0), ("3.800", 8800.0), ("7.100", 12100.0), ("10.500", 15500.0)):
    msps.add_text(val_txt, height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (4000.0, y)})

try:
    res = extract_storey_elevations(doc_arch, views, spec={"elevations_mm": []}, doc_struct=doc_struct_col)
    print("RESULT:", [(e["storey_id"], e["elevation_mm"]) for e in res])
    print("SOURCE:", sorted({e["source_type"] for e in res}))
except InvalidGeometryError as e:
    print("RAISED:", str(e)[:400])
