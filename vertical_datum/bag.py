"""BAG (Bathymetric Attributed Grid): copy the file, then shift its elevations.

Works on single-resolution and variable-resolution (VR) files. Uncertainty and
the other layers stay as they are. In a BAG, elevation is a height (up positive).
"""
from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import numpy as np

from . import __version__
from .core import SURFACES

NULL = 1_000_000.0
ROWS = 256
BATCH = 500_000
# WKT1 vertical datum type codes
DATUM_CODE = {"EL": 2002, "GEOID": 2005}
MAX_METADATA = 50_000_000
# How files name each surface. MSL is left out on purpose: it is not the MSS grid.
DATUM_NAMES = {
    "MSS": r"\bMSS\b|mean sea surface",
    "HAT": r"\bHAT\b|highest astronomical",
    "MHWS": r"\bMHWS\b|mean high water springs?",
    "MHW": r"\bMHW\b|mean high water(?! (spring|neap))",
    "MHWN": r"\bMHWN\b|mean high water neaps?",
    "MLWN": r"\bMLWN\b|mean low water neaps?",
    "MLW": r"\bMLW\b|mean low water(?! (spring|neap))",
    "MLWS": r"\bMLWS\b|mean low water springs?",
    "ISLW": r"\bISLW\b|indian spring",
    "LAT": r"\bLAT\b|lowest astronomical",
    "GEOID": r"geoid|TWVD|\bEGM|orthometric",
    "EL": r"ellipsoid|\bWGS[ _]?(19)?84\b|\bGRS[ _]?(19)?80\b",
}


def _open_georef(path):
    """Affine transform, CRS and height of the (low-resolution) grid."""
    import rasterio
    from rasterio.errors import RasterioIOError
    try:
        with rasterio.open(path, driver="BAG") as ds:
            t = ds.transform
            if not (t.a > 0 and t.e < 0 and t.b == t.d == 0):
                raise ValueError("The BAG metadata has no usable grid position or resolution")
            return t, ds.crs, ds.height
    except RasterioIOError as e:
        raise ValueError(f"Cannot read this BAG file: {e}") from e


def is_vr(path) -> bool:
    import h5py
    with h5py.File(path, "r") as h:
        return "varres_refinements" in h["BAG_root"]


def _wkt_node(text, start):
    """End index of the WKT node that begins at start, honouring brackets."""
    depth = 0
    for i in range(text.index("[", start), len(text)):
        depth += {"[": 1, "]": -1}.get(text[i], 0)
        if depth == 0:
            return i + 1
    raise ValueError("Unbalanced WKT in the BAG metadata")


def _read_xml(root):
    if "metadata" not in root:
        raise ValueError("The BAG file has no metadata")
    if root["metadata"].size > MAX_METADATA:
        raise ValueError("The BAG metadata is unreasonably large; the file looks damaged")
    raw = b"".join(np.asarray(root["metadata"][()]).ravel().tolist())
    return raw.decode("utf-8", "replace").rstrip("\0")


def _find_datum(xml):
    """(start, end, names, is_wkt) of the vertical datum, or None."""
    m = re.search(r"\b(?:VERT_CS|VERTCRS|VERTICALCRS)\s*\[", xml)
    if m:
        end = _wkt_node(xml, m.start())
        text = xml[m.start():end].replace("&quot;", '"')
        names = re.findall(r'(?:VERT_CS|VERTCRS|VERTICALCRS|VERT_DATUM|VDATUM|VERTICALDATUM)\s*\[\s*"(.*?)"', text)
        if re.search(r'VERT_DATUM\s*\[\s*"[^"]*"\s*,\s*2002\b', text):
            names.append("Ellipsoid")          # WKT1 datum type 2002 = ellipsoidal
        return m.start(), end, names, True
    # BAG before 1.5: the CRS element that holds nothing but a datum
    m = re.search(r"<(\w+:)?MD_CRS>\s*<datum>\s*<(\w+:)?RS_Identifier>\s*<code>(.*?)</code>", xml, re.S)
    return (m.start(3), m.end(3), [m.group(3)], False) if m else None


def _surfaces_named(names):
    """Surface keys that the datum names stand for; None if they say nothing."""
    text = " | ".join(n for n in names if n.strip() and n.strip().lower() not in ("unknown", "unnamed", "none"))
    if not text:
        return None
    found = {key for key, pattern in DATUM_NAMES.items() if re.search(pattern, text, re.I)}
    return found - {"EL"} or found             # "EGM96 (WGS84)" is a geoid, not the ellipsoid


def datum_warning(path, surface):
    """Text of a warning if the file's vertical datum is not the chosen input surface, else None."""
    import h5py
    try:
        with h5py.File(path, "r") as h:
            found = _find_datum(_read_xml(h["BAG_root"]))
    except (OSError, KeyError) as e:
        raise ValueError(f"Cannot read this BAG file: {e}") from e
    names = found[2] if found else []
    keys = _surfaces_named(names)
    if keys is None:
        return f"The BAG file does not state its vertical datum. You selected {surface} as the input surface."
    if surface in keys:
        return None
    return f"The BAG file states vertical datum '{names[0]}', but the input surface is {surface}."


def _update_metadata(root, tr, model, stats, source):
    xml = _read_xml(root)
    found = _find_datum(xml)
    old = "not stated"
    if found:
        start, end, names, is_wkt = found
        old = names[0] if names else "?"
        new = tr.dst
        if is_wkt:
            new = (f'VERT_CS["{tr.dst}",VERT_DATUM["{SURFACES[tr.dst]}",{DATUM_CODE.get(tr.dst, 2000)}],'
                   'UNIT["metre",1],AXIS["Height",UP]]')
            if "&quot;" in xml[start:end]:
                new = new.replace('"', "&quot;")
        xml = xml[:start] + new + xml[end:]
        stats.notes.append(f"BAG metadata vertical datum: {old} -> {tr.dst}")
    else:
        stats.notes.append("vertical datum not found in the BAG metadata; it was not updated")
    d = stats.as_dict()
    text = (f"Vertical datum transformation; Software: Vertical-Datum {__version__}; Model: {model.info}; "
            f"Input file: {source}; Datum stated in input: {old}; From: {tr.src} height; To: {tr.dst} height; "
            f"Formula: {tr.formula} (heights up positive, metres)")
    if "shift_m" in d:
        text += "; H_{} - H_{}: min {min}, mean {mean}, max {max} m".format(tr.dst, tr.src, **d["shift_m"])
    text += "; Nodes: " + ", ".join(f"flag {k} = {n}" for k, n in stats.flags.items())
    text += f"; Flags: 0 interpolated, 1 coastline cell, 2 extrapolated up to {tr.max_extrap_km:g} km, 9 no model value"
    done = _add_lineage(xml, text)
    if done:
        xml = done
        stats.notes.append("conversion recorded in the BAG lineage")
    else:
        stats.notes.append("the BAG metadata has no lineage section; the conversion is only in the report")
    data = np.frombuffer(xml.encode("utf-8") + b"\0", dtype="S1")
    attrs = dict(root["metadata"].attrs)
    del root["metadata"]
    ds = root.create_dataset("metadata", data=data, maxshape=(None,), chunks=(1024,))
    ds.attrs.update(attrs)


def _add_lineage(xml, text):
    """Append a process step after the existing ones; None if there is no lineage."""
    m = re.search(r"<(\w+:)?LI_Lineage(\s[^>]*?)?(/>|>)", xml)
    if not m:
        return None
    p = m.group(1) or ""
    old_style = p == "smXML:"
    q = "" if old_style else p                 # old files leave property tags unprefixed
    now = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    if old_style:
        step = (f"<processStep><smXML:BAG_ProcessStep><description>{escape(text)}</description>"
                f"<dateTime>{now}</dateTime><trackingId>-1</trackingId></smXML:BAG_ProcessStep></processStep>")
    else:
        gco = 'xmlns:gco="http://www.isotc211.org/2005/gco"'
        step = (f"<{q}processStep><{p}LI_ProcessStep><{q}description><gco:CharacterString {gco}>{escape(text)}"
                f"</gco:CharacterString></{q}description><{q}dateTime><gco:DateTime {gco}>{now}</gco:DateTime>"
                f"</{q}dateTime></{p}LI_ProcessStep></{q}processStep>")
    if m.group(3) == "/>":
        return f"{xml[:m.start()]}<{p}LI_Lineage{m.group(2) or ''}>{step}</{p}LI_Lineage>{xml[m.end():]}"
    end = xml.find(f"</{p}LI_Lineage>", m.end())
    if end < 0:
        return None
    # Schema order is statement, processStep, source; keep it when there is no step yet.
    at = -1
    for tag in ("processStep", "statement"):
        k = xml.rfind(f"</{q}{tag}>", m.end(), end)
        if k >= 0:
            at = k + len(f"</{q}{tag}>")
            break
    at = m.end() if at < 0 else at
    return xml[:at] + step + xml[at:]


class _Range:
    def __init__(self):
        self.lo, self.hi = np.inf, -np.inf

    def add(self, v):
        if v.size:
            self.lo, self.hi = min(self.lo, float(v.min())), max(self.hi, float(v.max()))

    def store(self, attrs, lo, hi):
        if self.hi >= self.lo:
            for key, v in ((lo, self.lo), (hi, self.hi)):
                if key in attrs:
                    attrs.modify(key, np.asarray(v, attrs[key].dtype))


def convert(src, tmp, tr, model, crs, stats, tick, to_lonlat):
    import h5py
    if tr.in_type != "height" or tr.out_type != "height":
        raise ValueError("BAG stores elevations (up positive): set the input and output value to 'height'")
    t, own_crs, nrow = _open_georef(src)
    crs = crs or own_crs
    if not crs:
        raise ValueError("The BAG file has no coordinate system; specify one, e.g. EPSG:3826")
    fwd = to_lonlat(crs if isinstance(crs, str) else crs.to_wkt())

    def shift_of(x, y):
        lon, lat = (x, y) if fwd is None else fwd(x, y)
        _, shift, flag = tr.apply(model, lon, lat, np.zeros(np.shape(x)))
        return shift, flag

    def centre(row, col):                       # BAG row 0 is the southern row
        return t.c + (col + 0.5) * t.a, t.f + (nrow - row - 0.5) * t.e

    shutil.copyfile(src, tmp)
    with h5py.File(tmp, "r+") as h:
        root = h["BAG_root"]
        vr = "varres_refinements" in root
        elev = root["elevation"]
        extra = [root[n] for n in ("nominal_elevation",) if n in root]
        group = root.get("elevation_solution_group")
        shoal = group if group is not None and "shoal_elevation" in (group.dtype.names or ()) else None
        rng, share = _Range(), 0.1 if vr else 0.98
        for r in range(0, nrow, ROWS):
            sel = np.s_[r:min(r + ROWS, nrow), :]
            z = elev[sel]
            shift, flag = np.full(z.shape, np.nan), np.zeros(z.shape, np.uint8)
            layers = [(d, d[sel]) for d in extra]
            sol = shoal[sel] if shoal is not None else None
            used = z != NULL
            for _, v in layers:
                used |= v != NULL
            if sol is not None:
                used |= sol["shoal_elevation"] != NULL
            row, col = np.nonzero(used)
            shift[row, col], flag[row, col] = shift_of(*centre(row + r, col))
            ok = (z != NULL) & np.isfinite(z)
            count = ok & (root["varres_metadata"][sel]["dimensions_x"] == 0) if vr else ok
            stats.add(shift[count], flag[count])
            elev[sel] = _moved(z, shift, rng)
            for d, v in layers:
                d[sel] = _moved(v, shift)
            if sol is not None:
                sol["shoal_elevation"] = _moved(sol["shoal_elevation"], shift)
                shoal[sel] = sol
            lost = ok & np.isnan(shift)
            if lost.any() and "uncertainty" in root:
                u = root["uncertainty"][sel]
                u[lost] = NULL
                root["uncertainty"][sel] = u
            tick(share * (r + ROWS) / nrow)
        rng.store(elev.attrs, "Minimum Elevation Value", "Maximum Elevation Value")
        _tracking(root, "tracking_list", lambda a: centre(a["row"].astype(float), a["col"].astype(float)), shift_of)
        if vr:
            _refinements(root, centre, t, shift_of, stats, lambda f: tick(0.1 + 0.88 * f))
        if "surface_correction" in root:
            stats.notes.append("the surface_correction layer still describes the original datum")
        _update_metadata(root, tr, model, stats, src.name)
    return str(crs)


def _moved(z, shift, rng=None):
    out = np.where((z == NULL) | np.isnan(z), z, np.where(np.isnan(shift), NULL, z - shift)).astype(z.dtype)
    if rng is not None:
        rng.add(out[(out != NULL) & np.isfinite(out)])
    return out


def _nodes(meta, row, col, sub_row, sub_col, centre, t):
    """Refined node position; sw_corner is measured from the coarse cell's SW corner."""
    x, y = centre(row, col)
    return (x - abs(t.a) / 2 + meta["sw_corner_x"].astype(float) + sub_col * meta["resolution_x"].astype(float),
            y - abs(t.e) / 2 + meta["sw_corner_y"].astype(float) + sub_row * meta["resolution_y"].astype(float))


def _refinements(root, centre, t, shift_of, stats, tick):
    ref, meta = root["varres_refinements"], root["varres_metadata"][()]
    row, col = np.nonzero((meta["dimensions_x"] > 0) & (meta["dimensions_y"] > 0))
    cells = meta[row, col]
    n = cells["dimensions_x"].astype(np.int64) * cells["dimensions_y"]
    order = np.argsort(cells["index"], kind="stable")
    row, col, cells, n = row[order], col[order], cells[order], n[order]
    first = cells["index"].astype(np.int64)
    if n.size and (first + n).max() > ref.shape[1]:
        raise ValueError("The VR index of this BAG file is out of range")
    rng, a, total = _Range(), 0, max(1, int(n.sum()))
    done = 0
    while a < n.size:
        b = a + 1                               # group neighbouring cells into one read
        while b < n.size and first[b] == first[b - 1] + n[b - 1] and first[b] + n[b] - first[a] <= BATCH:
            b += 1
        m = n[a:b]
        k = np.repeat(np.arange(a, b), m)
        local = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
        sr, sc = np.divmod(local, cells["dimensions_x"][k].astype(np.int64))
        sel = np.s_[0, first[a]:first[a] + int(m.sum())]
        v = ref[sel]
        ok = np.flatnonzero((v["depth"] != NULL) & np.isfinite(v["depth"]))
        shift = np.full(v.shape, np.nan)
        kk = k[ok]
        shift[ok], flag = shift_of(*_nodes(cells[kk], row[kk], col[kk], sr[ok], sc[ok], centre, t))
        stats.add(shift[ok], flag)
        lost = ok[np.isnan(shift[ok])]
        v["depth"] = _moved(v["depth"], shift, rng)
        v["depth_uncrt"][lost] = NULL
        ref[sel] = v
        done += int(m.sum())
        tick(done / total)
        a = b
    rng.store(ref.attrs, "min_depth", "max_depth")

    def where(tl):
        r, c = tl["row"].astype(int), tl["col"].astype(int)
        return _nodes(meta[r, c], r, c, tl["sub_row"].astype(float), tl["sub_col"].astype(float), centre, t)
    _tracking(root, "varres_tracking_list", where, shift_of)


def _tracking(root, name, where, shift_of):
    """The tracking list keeps the original elevation of edited nodes; move it too."""
    if name not in root or root[name].size == 0:
        return
    a = root[name][()]
    a["depth"] = _moved(a["depth"], shift_of(*where(a))[0])
    root[name][...] = a
