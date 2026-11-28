"""e약은요 xlsx -> CSV (openpyxl 없이 표준 라이브러리만 사용).

usage: python3 scripts/xlsx_to_csv.py e약은요정보검색.xlsx data/drugs.csv
"""
import csv
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
COLS = ["item_seq", "name", "company", "ingredient", "efficacy", "usage",
        "must_know", "precautions", "interactions", "side_effects", "storage",
        "open_date", "update_date"]


def col_idx(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def main(src, dst):
    z = zipfile.ZipFile(src)
    ss = ["".join(t.text or "" for t in si.iter("{%s}t" % NS["m"]))
          for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    rows = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//m:sheetData/m:row", NS)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows[1:]:
            d = [""] * len(COLS)
            for c in r.findall("m:c", NS):
                v = c.find("m:v", NS)
                if v is not None:
                    val = ss[int(v.text)] if c.get("t") == "s" else v.text
                else:
                    t = c.find(".//m:t", NS)
                    val = t.text if t is not None else ""
                d[col_idx(c.get("r"))] = (val or "").strip()
            w.writerow(d)
    print(f"wrote {len(rows) - 1} rows -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
