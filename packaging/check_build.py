"""Check the built program: python packaging/check_build.py dist/VerticalDatum

Converts one small file of every kind with vdatum and opens the window once.
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import laspy
import numpy as np
import rasterio
from pyproj import CRS
from rasterio.shutil import copy
from rasterio.transform import from_origin

app = Path(sys.argv[1]).resolve()
exe = ".exe" if sys.platform == "win32" else ""


def run(name, *args):
    r = subprocess.run([str(app / (name + exe)), *map(str, args)], capture_output=True, timeout=180)
    print(name, *args, "->", r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace"))
    assert r.returncode == 0
    return r.stdout.decode(errors="replace")


assert "19.371" in run("vdatum", "point", "--from", "EL", "--to", "LAT", "120.15", "27", "-10")
with tempfile.TemporaryDirectory() as tmp:
    src, out = Path(tmp) / "輸入", Path(tmp) / "輸出"
    src.mkdir()
    (src / "a.csv").write_text("E,N,h\n150000,2600000,-20\n")
    with rasterio.open(src / "b.tif", "w", driver="GTiff", width=4, height=4, count=2, dtype="float32", nodata=1e6,
                       crs="EPSG:3826", transform=from_origin(150000, 2600000, 10, 10)) as d:
        d.write(np.full((2, 4, 4), -20, "f4"))
    copy(src / "b.tif", src / "c.bag", driver="BAG")
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales, h.offsets = [0.001] * 3, [150000, 2600000, 0]
    h.add_crs(CRS.from_epsg(3826))
    las = laspy.LasData(h)
    las.x, las.y, las.z = np.array([150000.]), np.array([2600000.]), np.array([-20.])
    las.write(src / "d.laz")
    run("vdatum", "batch", "--from", "EL", "--to", "LAT", "--out-type", "height", "--crs", "EPSG:3826",
        "--yes", src, "-o", out)
    with open(out / "batch_summary.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(r["status"] == "ok" for r in rows), rows
    run("vdatum", "sep", "--from", "EL", "--to", "LAT", "-o", out / "sep.tif")
run("VerticalDatum", "gui", "--check")
print("All checks passed")
