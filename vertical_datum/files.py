"""File conversion: text (xyz/csv), GeoTIFF, BAG and LAS/LAZ, all in chunks."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__, bag
from .core import (CELLS_PER_DEG, FLAGS, FLAG_NODATA, LAT_MAX, LON_MIN, NX, NY, Model, Transform)

TEXT_EXT = {".xyz", ".txt", ".csv", ".dat", ".asc", ".pts"}
RASTER_EXT = {".tif", ".tiff"}
LAS_EXT = {".las", ".laz"}
BAG_EXT = {".bag"}
CHUNK = 500_000
NODATA = -9999.0


class Cancelled(Exception):
    pass


class Stats:
    def __init__(self):
        self.points = self.skipped = 0
        self.flags = dict.fromkeys(FLAGS, 0)
        self.notes = []
        self._sum = 0.0
        self._n = 0
        self._min, self._max = np.inf, -np.inf

    def add(self, shift, flag):
        self.points += flag.size
        for f, n in enumerate(np.bincount(flag, minlength=10)):
            if n:
                self.flags[f] += int(n)
        s = shift[np.isfinite(shift)]
        if s.size:
            self._sum += float(s.sum())
            self._n += s.size
            self._min = min(self._min, float(s.min()))
            self._max = max(self._max, float(s.max()))

    def as_dict(self):
        d = {"points": self.points, "skipped_rows": self.skipped,
             "flags": {str(k): {"meaning": FLAGS[k], "count": n} for k, n in self.flags.items()}}
        if self.notes:
            d["notes"] = self.notes
        if self._n:
            d["shift_m"] = {"min": round(self._min, 4), "mean": round(self._sum / self._n, 4),
                            "max": round(self._max, 4)}
        return d

    def summary(self):
        s = f"{self.points:,} points"
        names = {1: "coastline cell", 2: "extrapolated", 9: "no model value"}
        s += "".join(f", {self.flags[k]:,} {t}" for k, t in names.items() if self.flags[k])
        if self.skipped:
            s += f", {self.skipped:,} invalid rows skipped"
        s += "".join(f"; {n}" for n in self.notes)
        return s


def _to_lonlat(crs):
    """Function (x, y) -> (lon, lat), or None when crs is already WGS84 lon/lat."""
    from pyproj import CRS, Transformer
    crs = CRS.from_user_input(crs)
    if len(crs.sub_crs_list) > 1:
        crs = crs.sub_crs_list[0]              # horizontal part of a compound CRS
    if crs.to_epsg() == 4326:
        return None
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform


def convert_file(src, dst, tr: Transform, model: Model, *, crs=None, columns=None,
                 layout="full", progress=None, cancelled=None) -> Stats:
    """Convert one file and write <dst>.report.json next to it.

    crs       horizontal CRS of the input; default is the file's own, or WGS84 for text
    columns   text only: x, y, value as 1-based numbers or header names
    layout    text only: 'full' = x y in out flag, 'xyz' = x y out
    progress  called with 0..1;  cancelled: returns True to stop
    """
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise FileNotFoundError(f"Input file not found: {src}")
    if dst.exists() and os.path.samefile(src, dst):
        raise ValueError("Output file must differ from the input file")
    ext, oext = src.suffix.lower(), dst.suffix.lower()
    if ext in BAG_EXT and tr.in_type != "height":
        raise ValueError("BAG stores elevations (up positive): set the input value to 'height'")
    warning = bag.datum_warning(src, tr.src) if ext in BAG_EXT else None
    if ext in BAG_EXT and oext in RASTER_EXT:
        ext = oext                             # BAG to GeoTIFF goes through the raster reader
    for group, func in ((RASTER_EXT, _convert_raster), (LAS_EXT, _convert_las), (BAG_EXT, _convert_bag)):
        if (ext in group) != (oext in group):
            raise ValueError(f"Cannot convert {ext or 'this file'} to {oext or 'a file without extension'}; "
                             "keep the same kind of file")
        if ext in group:
            break
    else:
        func = _convert_text
    if layout not in ("full", "xyz"):
        raise ValueError("layout must be 'full' or 'xyz'")

    def tick(fraction):
        if cancelled and cancelled():
            raise Cancelled()
        if progress:
            progress(min(1.0, fraction))

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"~{dst.stem}.part{dst.suffix}")
    stats = Stats()
    if warning:
        stats.notes.append("WARNING: " + warning)
    try:
        used = func(src, tmp, tr, model, crs, stats, tick, columns=columns, layout=layout)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    report = {
        "software": f"Vertical-Datum {__version__}",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model.info,
        "input": str(src), "output": str(dst), "horizontal_crs": used,
        "input_surface": tr.src, "input_value": tr.in_type,
        "output_surface": tr.dst, "output_value": tr.out_type,
        "sign": "depth = down positive, height = up positive",
        "formula": tr.formula, "max_extrapolation_km": tr.max_extrap_km,
        **stats.as_dict(),
    }
    Path(f"{dst}.report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if progress:
        progress(1.0)
    return stats


# ----------------------------------------------------------------------- text
def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _sniff(path, columns):
    """Return (separator, has_header, header_names, usecols)."""
    line = ""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                break
        else:
            raise ValueError("Input file is empty")
    sep = next((s for s in ",;\t" if s in line), None)
    parts = [p.strip().strip('"') for p in (line.split(sep) if sep else line.split())]
    columns = [str(c).strip() for c in (columns or (1, 2, 3))]
    if len(columns) != 3:
        raise ValueError("Give exactly three columns: x, y, value")
    if all(c.isdigit() for c in columns):
        cols = [int(c) - 1 for c in columns]
        if min(cols) < 0 or max(cols) >= len(parts):
            raise ValueError(f"The first row has {len(parts)} column(s); cannot use columns "
                             + ", ".join(columns))
        header = not any(_is_number(parts[c]) for c in cols)
    else:
        lower = [p.lower() for p in parts]
        missing = [c for c in columns if c.lower() not in lower]
        if missing:
            raise ValueError(f"Column not found: {', '.join(missing)}. Header has: {', '.join(parts)}")
        cols, header = [lower.index(c.lower()) for c in columns], True
    if len(set(cols)) != 3:
        raise ValueError("x, y and value must be three different columns")
    return sep, header, [parts[c] for c in cols] if header else ["x", "y", "input"], cols


def _text_chunks(path, columns, stats, tick):
    import pandas as pd
    sep, header, names, cols = _sniff(path, columns)
    size = max(1, path.stat().st_size)
    with open(path, "rb") as f:
        reader = pd.read_csv(
            f, sep=sep or r"\s+", header=0 if header else None, usecols=cols, comment="#",
            chunksize=CHUNK, on_bad_lines="skip", encoding_errors="replace",
            skipinitialspace=True, low_memory=False)
        for df in reader:
            df = df[[df.columns[sorted(cols).index(c)] for c in cols]]
            a = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in df])
            ok = np.isfinite(a).all(axis=1)
            stats.skipped += int(a.shape[0] - ok.sum())
            tick(0.99 * f.tell() / size)
            yield names, (a if ok.all() else a[ok])


def _convert_text(src, tmp, tr, model, crs, stats, tick, columns, layout):
    crs = crs or "EPSG:4326"
    fwd = _to_lonlat(crs)
    csv = tmp.suffix.lower() == ".csv"
    xy = ["%.7f", "%.7f"] if fwd is None else ["%.3f", "%.3f"]
    vals = ["%.3f"] if layout == "xyz" else ["%.3f", "%.3f", "%d"]
    if csv:
        row = ",".join(xy + vals) + "\n"
    else:
        pad = ["%11.7f", "%10.7f"] if fwd is None else ["%12.3f", "%12.3f"]
        row = " ".join(pad + [v.replace("%.3f", "%8.3f") for v in vals]) + "\n"
    with open(tmp, "w", encoding="utf-8", newline="\n") as out:
        for names, a in _text_chunks(src, columns, stats, tick):
            if csv and stats.points == 0 and out.tell() == 0:
                tail = [f"{tr.dst}_{tr.out_type}"]
                head = names[:2] + (tail if layout == "xyz" else [f"{tr.src}_{tr.in_type}"] + tail + ["flag"])
                out.write(",".join(head) + "\n")
            x, y, v = a.T
            lon, lat = (x, y) if fwd is None else fwd(x, y)
            new, shift, flag = tr.apply(model, lon, lat, v)
            stats.add(shift, flag)
            b = np.column_stack([x, y, new] if layout == "xyz" else [x, y, v, new, flag])
            for s in range(0, len(b), 50_000):
                part = b[s:s + 50_000]
                out.write((row * len(part)) % tuple(part.ravel().tolist()))
    if stats.points == 0:
        raise ValueError("No valid row was found in the input file")
    if stats.flags[FLAG_NODATA] == stats.points:
        raise ValueError(
            "No point falls inside the model (118-125E, 21-27N, sea area). "
            "Check the coordinate system and the column order.")
    return str(crs)


# --------------------------------------------------------------------- raster
def _convert_raster(src, tmp, tr, model, crs, stats, tick, **_):
    import rasterio
    from rasterio.windows import Window
    options = {}
    if src.suffix.lower() in BAG_EXT and bag.is_vr(src):
        options = {"driver": "BAG", "MODE": "RESAMPLED_GRID"}
    with rasterio.open(src, **options) as ds:
        if options:
            stats.notes.append(f"VR grid resampled to {ds.res[0]:g} x {ds.res[1]:g}")
        crs = crs or ds.crs
        if not crs:
            raise ValueError("The raster has no coordinate system; specify one, e.g. EPSG:3826")
        fwd = _to_lonlat(crs if isinstance(crs, str) else crs.to_wkt())
        size = 1024
        prof = dict(driver="GTiff", height=ds.height, width=ds.width, count=1, dtype="float32",
                    crs=crs, transform=ds.transform, nodata=NODATA, compress="deflate",
                    predictor=3, tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        t = ds.transform
        with rasterio.open(tmp, "w", **prof) as out:
            out.update_tags(INPUT_SURFACE=tr.src, INPUT_VALUE=tr.in_type, OUTPUT_SURFACE=tr.dst,
                            OUTPUT_VALUE=tr.out_type, SOFTWARE=f"Vertical-Datum {__version__}")
            out.set_band_description(1, f"{tr.dst} {tr.out_type} (m)")
            for r in range(0, ds.height, size):
                for c in range(0, ds.width, size):
                    w = Window(c, r, min(size, ds.width - c), min(size, ds.height - r))
                    band = ds.read(1, window=w, masked=True)
                    z = band.astype("float64").filled(np.nan) * ds.scales[0] + ds.offsets[0]
                    res = np.full(z.shape, NODATA, "float32")
                    jj, ii = np.nonzero(np.isfinite(z))
                    if jj.size:
                        px, py = c + ii + 0.5, r + jj + 0.5
                        x, y = t.a * px + t.b * py + t.c, t.d * px + t.e * py + t.f
                        lon, lat = (x, y) if fwd is None else fwd(x, y)
                        new, shift, flag = tr.apply(model, lon, lat, z[jj, ii])
                        stats.add(shift, flag)
                        res[jj, ii] = np.where(np.isnan(new), NODATA, new)
                    out.write(res, 1, window=w)
                tick(0.99 * (r + size) / ds.height)
    if stats.points == 0:
        raise ValueError("The raster has no valid cell")
    if stats.flags[FLAG_NODATA] == stats.points:
        raise ValueError("No cell falls inside the model. Check the coordinate system.")
    return str(crs)


def _convert_bag(src, tmp, tr, model, crs, stats, tick, **_):
    used = bag.convert(src, tmp, tr, model, crs, stats, tick, _to_lonlat)
    if stats.points == 0:
        raise ValueError("The BAG file has no valid node")
    if stats.flags[FLAG_NODATA] == stats.points:
        raise ValueError("No node falls inside the model. Check the coordinate system.")
    return used


def export_shift(dst, src_surface, dst_surface, model: Model):
    """Write H_dst - H_src as a GeoTIFF; with src = EL and dst = LAT it is the SEP model."""
    import rasterio
    from rasterio.transform import Affine
    grid = model.shift(src_surface, dst_surface).grid
    h = 1 / CELLS_PER_DEG
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    a, b = src_surface.upper(), dst_surface.upper()
    with rasterio.open(dst, "w", driver="GTiff", width=NX, height=NY, count=1, dtype="float32",
                       crs="EPSG:4326", nodata=NODATA, compress="deflate", predictor=3, tiled=True,
                       transform=Affine(h, 0, LON_MIN - h / 2, 0, -h, LAT_MAX + h / 2)) as out:
        out.write(np.where(np.isfinite(grid), grid, NODATA)[::-1].astype("float32"), 1)
        out.set_band_description(1, f"H_{b} - H_{a} (m)")
        out.update_tags(DEFINITION=f"H_{b} - H_{a}; depth_{b} = depth_{a} + value; "
                                   f"height_{b} = height_{a} - value",
                        MODEL=model.info, SOFTWARE=f"Vertical-Datum {__version__}")
    return dst


# ------------------------------------------------------------------------ las
def _convert_las(src, tmp, tr, model, crs, stats, tick, **_):
    import laspy
    with laspy.open(src) as reader:
        if crs is None:
            crs = reader.header.parse_crs()
        if crs is None:
            raise ValueError("The LAS/LAZ file has no coordinate system; specify one, e.g. EPSG:3826")
        fwd = _to_lonlat(crs)
        total = max(1, reader.header.point_count)
        with laspy.open(tmp, mode="w", header=reader.header) as writer:
            for pts in reader.chunk_iterator(CHUNK):
                x, y = np.asarray(pts.x), np.asarray(pts.y)
                lon, lat = (x, y) if fwd is None else fwd(x, y)
                new, shift, flag = tr.apply(model, lon, lat, np.asarray(pts.z))
                stats.add(shift, flag)
                ok = np.isfinite(new)          # LAS cannot store NaN: drop those points
                pts = pts[ok]
                pts.z = new[ok]
                writer.write_points(pts)
                tick(0.99 * stats.points / total)
    if stats.points == 0:
        raise ValueError("The LAS/LAZ file has no point")
    if stats.flags[FLAG_NODATA] == stats.points:
        raise ValueError("No point falls inside the model. Check the coordinate system.")
    return crs if isinstance(crs, str) else (f"EPSG:{crs.to_epsg()}" if crs.to_epsg() else crs.name)
