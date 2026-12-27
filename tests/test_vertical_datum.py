import json

import numpy as np
import pytest

from vertical_datum import files
from vertical_datum.cli import main
from vertical_datum.core import Transform, build_model, get_model

# Node 120.15E 27N, copied from the MOI files
LON, LAT = 120.15, 27.0
MSS, MSS_H, HAT_, LAT_, SEP = 13.097489357, 0.0155839920044, 3.57860827446, -3.72642374039, 9.37106513977


@pytest.fixture(scope="module")
def model():
    return get_model()


def one(model, *a, v=0.0, lon=LON, lat=LAT, **k):
    new, _, flag = Transform(*a, **k).apply(model, [lon], [lat], [v])
    return new[0], flag[0]


@pytest.mark.parametrize("args, value, expected", [
    (("EL", "LAT", "height", "depth"), 0.0, SEP),
    (("EL", "LAT", "height", "depth"), -10.0, SEP + 10),
    (("MSS", "EL", "height", "height"), 0.0, MSS),
    (("MSS", "GEOID", "height", "height"), 0.0, MSS_H),
    (("MSS", "LAT", "depth", "depth"), 20.0, 20 + LAT_),
    (("LAT", "HAT", "depth", "depth"), 20.0, 20 + HAT_ - LAT_),
])
def test_matches_moi_node(model, args, value, expected):
    new, flag = one(model, *args, v=value)
    assert new == pytest.approx(expected, abs=1e-5) and flag == 0


def test_round_trip(model):
    r = np.random.default_rng(0)
    lon, lat, v = r.uniform(119, 120, 1000), r.uniform(22, 24, 1000), r.uniform(0, 80, 1000)
    a, _, f = Transform("LAT", "EL", "depth", "height").apply(model, lon, lat, v)
    b, _, _ = Transform("EL", "LAT", "height", "depth").apply(model, lon, lat, a)
    ok = f != 9
    assert ok.any() and np.allclose(b[ok], v[ok])


@pytest.mark.parametrize("args", [("EL", "LAT", "depth", "depth"), ("LAT", "EL", "depth", "depth"),
                                  ("XXX", "LAT")])
def test_rejects_wrong_setup(args):
    with pytest.raises(ValueError):
        Transform(*args)


def test_land_and_outside(model):
    assert one(model, "MSS", "LAT", lon=121.0, lat=23.8)[1] == 9          # central Taiwan
    assert np.isnan(one(model, "MSS", "LAT", lon=130.0)[0])
    lon = np.linspace(120.0, 120.6, 2000)
    lat = np.full(2000, 23.6)
    f2 = Transform("MSS", "LAT").apply(model, lon, lat, lon)[2]
    f0 = Transform("MSS", "LAT", max_extrap_km=0).apply(model, lon, lat, lon)[2]
    assert set(f2) == {0, 1, 2, 9} and 2 not in f0


def test_corner_of_range(model):
    for lon, lat in ((125.0, 27.0), (125.0, 21.0), (118.0, 21.0)):
        assert one(model, "MSS", "LAT", lon=lon, lat=lat)[1] == 0


def test_csv_names_header_bad_rows(model, tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("id,N,E,z\n1,23.5,119.5,10\n2,abc,119.5,10\n3,23.6,119.5,20\n4,23.6,119.5,20,9,9\n")
    st = files.convert_file(p, tmp_path / "b.csv", Transform("MSS", "LAT"), model, columns=["E", "N", "z"])
    rows = (tmp_path / "b.csv").read_text().splitlines()
    assert (st.points, st.skipped) == (3, 1)
    assert rows[0] == "E,N,MSS_depth,LAT_depth,flag" and rows[1].startswith("119.5000000,23.5000000,10.000,")
    rep = json.loads((tmp_path / "b.csv.report.json").read_text(encoding="utf-8"))
    assert rep["input_surface"] == "MSS" and rep["points"] == 3


def test_tm2_equals_lonlat(model, tmp_path):
    from pyproj import Transformer
    e, n = Transformer.from_crs(4326, 3826, always_xy=True).transform(119.9, 23.6)
    (tmp_path / "a.xyz").write_text(f"{e:.4f} {n:.4f} 20\n")
    files.convert_file(tmp_path / "a.xyz", tmp_path / "b.xyz", Transform("MSS", "LAT"), model,
                       crs="EPSG:3826", layout="xyz")
    got = float((tmp_path / "b.xyz").read_text().split()[2])
    assert got == pytest.approx(one(model, "MSS", "LAT", v=20, lon=119.9, lat=23.6)[0], abs=6e-4)


def test_wrong_crs_is_an_error(model, tmp_path):
    (tmp_path / "a.xyz").write_text("180000 2600000 20\n")
    with pytest.raises(ValueError, match="coordinate system"):
        files.convert_file(tmp_path / "a.xyz", tmp_path / "b.xyz", Transform("MSS", "LAT"), model)
    assert [p.name for p in tmp_path.iterdir()] == ["a.xyz"]


def test_chunks_and_cancel(model, tmp_path, monkeypatch):
    p, out = tmp_path / "a.xyz", tmp_path / "b.xyz"
    np.savetxt(p, np.column_stack([np.linspace(119, 119.9, 1000), np.full(1000, 23.0), np.arange(1000)]))
    files.convert_file(p, out, Transform("MSS", "LAT"), model)
    whole = out.read_text()
    monkeypatch.setattr(files, "CHUNK", 77)
    files.convert_file(p, out, Transform("MSS", "LAT"), model)
    assert out.read_text() == whole and whole.count("\n") == 1000
    with pytest.raises(files.Cancelled):
        files.convert_file(p, tmp_path / "c.xyz", Transform("MSS", "LAT"), model, cancelled=lambda: True)
    assert not list(tmp_path.glob("*c*.xyz"))


def test_geotiff(model, tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    z = np.full((1100, 40), -20.0, "float32")
    z[0, 0] = -9999
    with rasterio.open(tmp_path / "a.tif", "w", driver="GTiff", height=1100, width=40, count=1, dtype="float32",
                       crs="EPSG:3826", nodata=-9999, transform=from_origin(130000, 2620000, 20, 20)) as d:
        d.write(z, 1)
        x, y = d.xy(1050, 30)
    files.convert_file(tmp_path / "a.tif", tmp_path / "b.tif", Transform("EL", "LAT", "height", "height"), model)
    lon, lat = files._to_lonlat("EPSG:3826")(x, y)
    with rasterio.open(tmp_path / "b.tif") as d:
        b = d.read(1)
    assert b[0, 0] == -9999
    assert b[1050, 30] == pytest.approx(one(model, "EL", "LAT", "height", "height", v=-20, lon=lon, lat=lat)[0], abs=1e-4)


def test_sep_geotiff(model, tmp_path):
    rasterio = pytest.importorskip("rasterio")
    files.export_shift(tmp_path / "sep.tif", "EL", "LAT", model)
    with rasterio.open(tmp_path / "sep.tif") as d:
        assert next(d.sample([(LON, LAT)]))[0] == pytest.approx(SEP, abs=1e-5)


def test_las(model, tmp_path):
    laspy = pytest.importorskip("laspy")
    from pyproj import CRS
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales, h.offsets = [0.001] * 3, [130000, 2600000, 0]
    h.add_crs(CRS.from_epsg(3826))
    las = laspy.LasData(h)
    las.x, las.y, las.z = np.array([130000., 130100, 250000]), np.array([2600000., 2600100, 2620000]), np.full(3, -20.0)
    las.intensity = np.array([7, 8, 9])
    las.write(tmp_path / "a.laz")
    tr = Transform("EL", "LAT", "height", "height")
    st = files.convert_file(tmp_path / "a.laz", tmp_path / "b.laz", tr, model)
    b = laspy.read(tmp_path / "b.laz")
    lon, lat = files._to_lonlat("EPSG:3826")(130100, 2600100)
    assert st.flags[9] == 1 and list(b.intensity) == [7, 8]
    assert b.z[1] == pytest.approx(one(model, "EL", "LAT", "height", "height", v=-20, lon=lon, lat=lat)[0], abs=1e-3)


def make_bag(path, vr):
    """BAG in EPSG:3826 written by GDAL, with a tracking list and optional VR layers added."""
    h5py = pytest.importorskip("h5py")
    rasterio = pytest.importorskip("rasterio")
    from rasterio.shutil import copy
    from rasterio.transform import from_origin
    ny, nx = 4, 5
    z = np.arange(ny * nx, dtype="f4").reshape(ny, nx) - 40
    z[0, 0] = 1e6
    crs = rasterio.crs.CRS.from_epsg(3826).to_wkt(version="WKT1_GDAL")
    crs = f'COMPD_CS["x",{crs},VERT_CS["MLLW",VERT_DATUM["MLLW",2005],UNIT["metre",1],AXIS["Up",UP]]]'
    with rasterio.open(path.with_suffix(".src.tif"), "w", driver="GTiff", width=nx, height=ny, count=2, dtype="float32",
                       nodata=1e6, crs=crs, transform=from_origin(149000, 2607000, 2000, 2000)) as d:
        d.write(z[::-1], 1)
        d.write(np.full((ny, nx), 0.25, "f4"), 2)
    copy(path.with_suffix(".src.tif"), path, driver="BAG")
    with h5py.File(path, "r+") as h:
        g = h["BAG_root"]
        t = np.zeros(1, g["tracking_list"].dtype)
        t["row"], t["col"], t["depth"] = 2, 3, -33
        del g["tracking_list"]
        g["tracking_list"] = t
        g["tracking_list"].attrs["Tracking List Length"] = np.uint32(1)
        if vr:
            m = np.zeros((ny, nx), [("index", "u4"), ("dimensions_x", "u4"), ("dimensions_y", "u4"), ("resolution_x", "f4"),
                                    ("resolution_y", "f4"), ("sw_corner_x", "f4"), ("sw_corner_y", "f4")])
            m[2, 3] = 0, 3, 2, 500, 800, 400, 300
            m[1, 1] = 6, 2, 2, 900, 900, 500, 500
            g["varres_metadata"] = m
            for k in ("dimensions_x", "dimensions_y", "resolution_x", "resolution_y"):
                used = m[k][m[k] > 0]
                g["varres_metadata"].attrs["min_" + k], g["varres_metadata"].attrs["max_" + k] = used.min(), used.max()
            v = np.zeros((1, 10), [("depth", "f4"), ("depth_uncrt", "f4")])
            v["depth"], v["depth_uncrt"] = -30 - np.arange(10), 0.5
            v["depth"][0, 7] = 1e6
            g["varres_refinements"] = v
            for k, x in (("min_depth", -39), ("max_depth", -30), ("min_uncrt", .5), ("max_uncrt", .5)):
                g["varres_refinements"].attrs[k] = np.float32(x)
            g["varres_tracking_list"] = np.zeros(0, [("row", "u4"), ("col", "u4"), ("sub_row", "u4"), ("sub_col", "u4"),
                                                     ("depth", "f4"), ("uncertainty", "f4"), ("track_code", "u1"),
                                                     ("list_series", "i2")])
            g["varres_tracking_list"].attrs["VR Tracking List Length"] = np.uint32(0)
    return rasterio, h5py


@pytest.mark.parametrize("vr", [False, True])
def test_bag(model, tmp_path, vr):
    a, b = tmp_path / "a.bag", tmp_path / "b.bag"
    rasterio, h5py = make_bag(a, vr)
    tr = Transform("EL", "LAT", "height", "height")
    st = files.convert_file(a, b, tr, model)
    to_ll = files._to_lonlat("EPSG:3826")

    def expect(x, y, v):
        lon, lat = to_ll(x, y)
        return pytest.approx(one(model, "EL", "LAT", "height", "height", v=v, lon=lon, lat=lat)[0], abs=1e-4)
    with h5py.File(a) as f, h5py.File(b) as g:
        f, g = f["BAG_root"], g["BAG_root"]
        z = g["elevation"][()]
        assert z[0, 0] == 1e6 and z[2, 3] == expect(156000, 2604000, -27)       # row 0 is the south
        assert g["tracking_list"][0]["depth"] == expect(156000, 2604000, -33)
        assert np.array_equal(f["uncertainty"], g["uncertainty"])
        assert g["elevation"].attrs["Minimum Elevation Value"] == z[z != 1e6].min()
        if vr:
            v = g["varres_refinements"][0]["depth"]
            # coarse cell [2, 3] has its SW corner at (155000, 2603000)
            assert v[5] == expect(155000 + 400 + 2 * 500, 2603000 + 300 + 800, -35)
            assert v[7] == 1e6 and st.points == 17 + 9
    with rasterio.open(b) as d:                                                  # still a readable BAG
        assert d.driver == "BAG" and "Lowest Astronomical Tide" in d.crs.to_wkt()
        assert next(d.sample([(156000, 2604000)]))[0] == expect(156000, 2604000, -27)
    with pytest.raises(ValueError, match="height"):
        files.convert_file(a, b, Transform("MSS", "LAT"), model)
    files.convert_file(a, tmp_path / "c.tif", tr, model)
    assert (tmp_path / "c.tif").exists()


def xml_of(path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path) as h:
        return b"".join(h["BAG_root/metadata"][()].tolist()).decode()


def test_bag_lineage(model, tmp_path):
    import xml.etree.ElementTree as ET
    make_bag(tmp_path / "a & b.bag", False)
    n = [0, 0, 0]
    names = ["a & b.bag", "c.bag", "d.bag"]
    for k, (src, dst) in enumerate((("EL", "LAT"), ("LAT", "MSS"))):
        files.convert_file(tmp_path / names[k], tmp_path / names[k + 1], Transform(src, dst, "height", "height"), model)
    for k, name in enumerate(names):
        steps = ET.fromstring(xml_of(tmp_path / name)).findall(".//{*}LI_Lineage/{*}processStep")
        n[k] = len(steps)
    assert n[1] == n[0] + 1 and n[2] == n[0] + 2
    last = "".join(steps[-1].itertext())
    assert "From: LAT height; To: MSS height" in last and "Vertical-Datum 3.0" in last
    assert "Input file: a & b.bag" in "".join(steps[-2].itertext())


@pytest.mark.parametrize("xml, keys", [
    ('VERT_CS["LAT", VERT_DATUM["unknown", 2005]]', {"LAT"}),
    ('VERT_CS["unknown", VERT_DATUM["unknown", 2000]]', None),
    ('VERT_CS["unknown", VERT_DATUM["unknown", 2002]]', {"EL"}),
    ("VERT_CS[&quot;WGS 84&quot;, VERT_DATUM[&quot;x&quot;, 2000]]", {"EL"}),
    ('VERTCRS["TWVD 2001 height",VDATUM["Taiwan Vertical Datum 2001"]]', {"GEOID"}),
    ('VERT_CS["Mean Low Water Springs", VERT_DATUM["y", 2000]]', {"MLWS"}),
    ('VERT_CS["MLLW", VERT_DATUM["MLLW", 2000]]', set()),
    ("<smXML:MD_CRS><datum><smXML:RS_Identifier><code>msl</code>", set()),
])
def test_datum_names(xml, keys):
    from vertical_datum import bag
    assert bag._surfaces_named(bag._find_datum(xml)[2]) == keys


def test_bag_datum_warning(model, tmp_path, capsys, monkeypatch):
    from vertical_datum import bag
    a, b = tmp_path / "a.bag", tmp_path / "b.bag"
    make_bag(a, False)                         # states MLLW
    assert "MLLW" in bag.datum_warning(a, "EL")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    args = ["file", "--from", "EL", "--to", "LAT", str(a), "-o", str(b)]
    assert main(args) == 1 and not b.exists() and "--yes" in capsys.readouterr().err
    assert main(args + ["--yes"]) == 0 and "WARNING" in capsys.readouterr().out
    assert bag.datum_warning(b, "LAT") is None and "LAT" in bag.datum_warning(b, "MSS")


def test_old_style_metadata():
    from vertical_datum import bag
    xml = ("<r xmlns:smXML='s'><smXML:MD_CRS><datum><smXML:RS_Identifier><code>msl</code></smXML:RS_Identifier></datum>"
           "</smXML:MD_CRS><smXML:LI_Lineage><source>s</source></smXML:LI_Lineage></r>")
    start, end, _, is_wkt = bag._find_datum(xml)
    assert xml[start:end] == "msl" and not is_wkt
    out = bag._add_lineage(xml, "a < b")
    assert out.index("<processStep>") < out.index("<source>") and "a &lt; b" in out


def test_gui_bag_warning(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    try:
        from PyQt5.QtWidgets import QApplication, QMessageBox
    except ImportError:
        pytest.skip("PyQt5 is not usable here")
    from vertical_datum.gui import MainWindow
    make_bag(tmp_path / "a.bag", False)
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.cmb_src.setCurrentIndex(w.cmb_src.findData("EL"))
    w.cmb_out.setCurrentIndex(1)
    w.ed_in.setText(str(tmp_path / "a.bag"))
    w.ed_out.setText(str(tmp_path / "b.bag"))
    asked = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    w.do_file()
    assert "MLLW" in asked[0] and w.worker is None and w.btn_run.isEnabled()
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Yes)
    w.do_file()
    w.worker.wait()
    app.processEvents()
    assert w.lbl_file.text().startswith("Done") and (tmp_path / "b.bag").exists()
    w.close()


def make_folder(root):
    (root / "in" / "子資料夾").mkdir(parents=True)
    (root / "in" / "a.xyz").write_text("119.5 23.5 10\n119.6 23.5 11\n")
    (root / "in" / "bad.csv").write_text("hello\n")
    (root / "in" / "note.pdf").write_text("x")
    (root / "in" / "子資料夾" / "a.xyz").write_text("119.7 23.5 12\n")
    return root / "in"


def test_batch_cli(tmp_path, capsys):
    import csv
    src, out = make_folder(tmp_path), tmp_path / "in" / "converted"
    args = ["batch", "--from", "MSS", "--to", "LAT", str(src), "-o", str(out), "-r"]
    assert main(args + ["--dry-run"]) == 0 and not out.exists()
    assert main(args) == 1                                   # one bad file, the others are done
    assert (out / "a_LAT.xyz").exists() and (out / "子資料夾" / "a_LAT.xyz").exists()
    with (out / "batch_summary.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["status"] for r in rows) == ["failed", "ok", "ok"]
    assert sorted(r["points"] for r in rows if r["status"] == "ok") == ["1", "2"]
    capsys.readouterr()
    main(args)                                               # outputs are not taken as inputs, and are kept
    assert "2 skipped, 1 failed" in capsys.readouterr().out
    main(args + ["--overwrite"])
    assert "2 ok, 1 failed" in capsys.readouterr().out


def test_batch_same_names_and_datum(model, tmp_path):
    from vertical_datum import batch
    make_bag(tmp_path / "x.bag", False)                      # states MLLW
    for d in ("p", "q"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "a.xyz").write_text("119.5 23.5 10\n")
    tr = Transform("EL", "LAT", "height", "height")
    inputs = [tmp_path / "p" / "a.xyz", tmp_path / "q" / "a.xyz", tmp_path / "x.bag"]
    jobs = batch.plan(inputs, tmp_path / "o", tr)
    assert [j.dst.name for j in jobs] == ["a_LAT.xyz", "a_LAT_2.xyz", "x_LAT.bag"]
    assert list(batch.datum_warnings(jobs, tr)) == [tmp_path / "x.bag"]
    seen = []
    batch.run(jobs, tmp_path / "o", tr, model, progress=seen.append)
    assert [j.status for j in jobs] == ["ok", "ok", "failed"] and "MLLW" in jobs[2].message
    assert seen == sorted(seen) and seen[-1] == 1
    batch.run(jobs, tmp_path / "o", tr, model, accept_datum=True)
    assert [j.status for j in jobs] == ["skipped", "skipped", "ok"]
    batch.run(jobs, tmp_path / "o", tr, model, overwrite=True, cancelled=lambda: True)
    assert {j.status for j in jobs} == {"cancelled"}


def test_gui_batch(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    try:
        from PyQt5.QtWidgets import QApplication
    except ImportError:
        pytest.skip("PyQt5 is not usable here")
    from vertical_datum.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.add_inputs([str(make_folder(tmp_path))])
    assert len(w.jobs) == 2
    w.chk_sub.setChecked(True)
    assert len(w.jobs) == 3 and w.tabs.tabText(1) == "Batch (3)"
    w.tabs.setCurrentIndex(1)
    w.do_run()
    w.worker.wait()
    app.processEvents()
    assert w.lbl_file.text().startswith("2 ok, 1 failed")
    assert sorted(w.table.item(r, 1).text() for r in range(3)) == ["failed", "ok", "ok"]
    assert (tmp_path / "in" / "converted" / "batch_summary.csv").exists() and w.tabs.isEnabled()
    w.close()


def test_build_rejects_ellipsoidal_tides(tmp_path):
    for n in ("MSS", "HAT"):
        (tmp_path / f"{n}.xyz").write_text("120 23 20.5\n120.0083333333 23 20.6\n")
    with pytest.raises(RuntimeError, match="not relative to MSS"):
        build_model(tmp_path, tmp_path / "m.npz", log=lambda *_: None)


def test_cli(capsys):
    assert main(["point", "--from", "EL", "--to", "LAT", "120.15", "27", "-10"]) == 0
    assert "19.371" in capsys.readouterr().out
    assert main(["point", "--from", "EL", "--to", "LAT", "--in-type", "depth", "120", "24", "1"]) == 1


def test_gui(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    try:
        from PyQt5.QtWidgets import QApplication
    except ImportError:
        pytest.skip("PyQt5 is not usable here")
    from vertical_datum.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.cmb_src.setCurrentIndex(w.cmb_src.findData("EL"))
    assert w.cmb_in.currentData() == "height" and not w.cmb_in.isEnabled()
    for e, t in ((w.ed_x, "120.15"), (w.ed_y, "27"), (w.ed_v, "-10")):
        e.setText(t)
    w.do_point()
    assert "19.371" in w.lbl_point.text()
    (tmp_path / "a.xyz").write_text("120.15 27 -10\n")
    w.ed_in.setText(str(tmp_path / "a.xyz"))
    w.ed_out.setText(str(tmp_path / "b.xyz"))
    w.do_file()
    w.worker.wait()
    app.processEvents()
    assert w.lbl_file.text().startswith("Done: 1 points") and w.btn_run.isEnabled()
    w.close()
