"""Grid model and transformation maths. No GUI or file-format code here.

Every surface is stored as an ellipsoidal height H(lon, lat), up positive, on
the MOI 30" x 30" grid. A value is either
    height : up positive above its surface    ->  h_ell = H + value
    depth  : down positive below its surface  ->  h_ell = H - value
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

LON_MIN, LON_MAX = 118.0, 125.0
LAT_MIN, LAT_MAX = 21.0, 27.0
CELLS_PER_DEG = 120                      # 30 arc-seconds
NX = int((LON_MAX - LON_MIN) * CELLS_PER_DEG) + 1    # 841
NY = int((LAT_MAX - LAT_MIN) * CELLS_PER_DEG) + 1    # 721

SURFACES = {
    "MSS": "Mean Sea Surface (MSS)",
    "HAT": "Highest Astronomical Tide (HAT)",
    "MHWS": "Mean High Water Springs (MHWS)",
    "MHW": "Mean High Water (MHW)",
    "MHWN": "Mean High Water Neaps (MHWN)",
    "MLWN": "Mean Low Water Neaps (MLWN)",
    "MLW": "Mean Low Water (MLW)",
    "MLWS": "Mean Low Water Springs (MLWS)",
    "ISLW": "Indian Spring Low Water (ISLW)",
    "LAT": "Lowest Astronomical Tide (LAT)",
    "GEOID": "Geoid",
    "EL": "Ellipsoid",
}
TIDAL = ("HAT", "MHWS", "MHW", "MHWN", "MLWN", "MLW", "MLWS", "ISLW", "LAT")
VALUE_TYPES = ("depth", "height")

FLAG_OK = 0         # four valid grid nodes around the point
FLAG_EDGE = 1       # only some of the four nodes are valid (coastline cell)
FLAG_EXTRAP = 2     # no valid node around; nearest sea node within the limit
FLAG_NODATA = 9     # outside the model: result is NaN
FLAGS = {
    FLAG_OK: "interpolated from 4 nodes",
    FLAG_EDGE: "coastline cell, interpolated from 1-3 nodes",
    FLAG_EXTRAP: "extrapolated from nearest node",
    FLAG_NODATA: "no model value",
}
DEFAULT_EXTRAP_KM = 2.0
DEFAULT_MODEL = Path(__file__).resolve().parent / "data" / "twcd2021.npz"


class ModelError(RuntimeError):
    pass


def surface_key(name: str) -> str:
    key = name.strip().upper()
    key = {"ELLIPSOID": "EL", "SEP": "LAT"}.get(key, key)
    if key not in SURFACES:
        raise ValueError(f"Unknown surface '{name}'. Use one of: {', '.join(SURFACES)}")
    return key


class ShiftGrid:
    """H_out - H_in on the model grid, with bilinear interpolation."""

    def __init__(self, grid: np.ndarray):
        self.grid = grid
        self._z = grid.ravel()
        self._tree = None

    def _coast_tree(self):
        # Only sea nodes that touch a gap can be nearest to a point in the gap.
        if self._tree is None:
            from scipy.ndimage import binary_erosion
            from scipy.spatial import cKDTree
            ok = np.isfinite(self.grid)
            inner = binary_erosion(ok, np.ones((3, 3)), border_value=1)
            j, i = np.nonzero(ok & ~inner)
            xyz = _unit_xyz(LON_MIN + i / CELLS_PER_DEG, LAT_MIN + j / CELLS_PER_DEG)
            self._tree = (cKDTree(xyz), j * NX + i)
        return self._tree

    def sample(self, lon, lat, max_extrap_km: float = DEFAULT_EXTRAP_KM):
        """Return (shift, flag) at each point."""
        lon = np.asarray(lon, np.float64)
        lat = np.asarray(lat, np.float64)
        inside = ((lon >= LON_MIN) & (lon <= LON_MAX)
                  & (lat >= LAT_MIN) & (lat <= LAT_MAX))
        if not inside.all():
            shift = np.full(lon.shape, np.nan)
            flag = np.full(lon.shape, FLAG_NODATA, np.uint8)
            shift[inside], flag[inside] = self._sample_inside(
                lon[inside], lat[inside], max_extrap_km)
            return shift, flag
        return self._sample_inside(lon, lat, max_extrap_km)

    def _sample_inside(self, lon, lat, max_extrap_km):
        fx = (lon - LON_MIN) * CELLS_PER_DEG
        fy = (lat - LAT_MIN) * CELLS_PER_DEG
        i = np.minimum(fx.astype(np.int64), NX - 2)
        j = np.minimum(fy.astype(np.int64), NY - 2)
        fx -= i
        fy -= j
        k = j * NX + i
        z = self._z
        shift = ((z[k] * (1 - fx) + z[k + 1] * fx) * (1 - fy)
                 + (z[k + NX] * (1 - fx) + z[k + NX + 1] * fx) * fy)
        flag = np.zeros(lon.shape, np.uint8)
        bad = np.flatnonzero(np.isnan(shift))
        if bad.size:
            shift[bad], flag[bad] = self._sample_gap(
                lon[bad], lat[bad], k[bad], fx[bad], fy[bad], max_extrap_km)
        return shift, flag

    def _sample_gap(self, lon, lat, k, fx, fy, max_extrap_km):
        w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        v = np.stack([self._z[k], self._z[k + 1], self._z[k + NX], self._z[k + NX + 1]])
        ok = np.isfinite(v)
        w = np.where(ok, w, 0.0)
        total = w.sum(axis=0)
        part = total > 1e-6
        shift = np.full(lon.shape, np.nan)
        shift[part] = (w * np.where(ok, v, 0.0)).sum(axis=0)[part] / total[part]
        flag = np.where(part, FLAG_EDGE, FLAG_NODATA).astype(np.uint8)
        flag[total > 1 - 1e-6] = FLAG_OK          # exactly on a valid node or edge
        rest = np.flatnonzero(~part)
        if rest.size and max_extrap_km > 0:
            tree, nodes = self._coast_tree()
            dist, idx = tree.query(_unit_xyz(lon[rest], lat[rest]),
                                   distance_upper_bound=max_extrap_km / 6371.0)
            hit = np.isfinite(dist)
            shift[rest[hit]] = self._z[nodes[idx[hit]]]
            flag[rest[hit]] = FLAG_EXTRAP
        return shift, flag


def _unit_xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    c = np.cos(lat)
    return np.column_stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)])


class Model:
    """Surfaces loaded on demand from the .npz made by build_model()."""

    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_MODEL
        if not self.path.exists():
            raise ModelError(
                f"Model file not found: {self.path}\n"
                "Create it with: python -m vertical_datum build <folder of MOI .xyz files>")
        self._npz = np.load(self.path, allow_pickle=False)
        self.info = str(self._npz["info"])
        self._grids = {}
        self._shifts = {}

    def surface(self, key: str) -> np.ndarray:
        key = surface_key(key)
        if key not in self._grids:
            if key == "EL":
                g = np.zeros((NY, NX))
            elif key in self._npz.files:
                g = self._npz[key].astype(np.float64)
            else:
                raise ModelError(f"Surface {key} is not in {self.path}")
            self._grids[key] = g
        return self._grids[key]

    def shift(self, src: str, dst: str) -> ShiftGrid:
        pair = surface_key(src), surface_key(dst)
        if pair not in self._shifts:
            self._shifts[pair] = ShiftGrid(self.surface(pair[1]) - self.surface(pair[0]))
        return self._shifts[pair]


@lru_cache(maxsize=2)
def get_model(path=None) -> Model:
    return Model(path)


@dataclass(frozen=True)
class Transform:
    """One fully specified conversion; shared by the CLI, GUI and file code."""
    src: str
    dst: str
    in_type: str = "depth"
    out_type: str = "depth"
    max_extrap_km: float = DEFAULT_EXTRAP_KM

    def __post_init__(self):
        object.__setattr__(self, "src", surface_key(self.src))
        object.__setattr__(self, "dst", surface_key(self.dst))
        for t in (self.in_type, self.out_type):
            if t not in VALUE_TYPES:
                raise ValueError(f"Value type must be one of {VALUE_TYPES}, got '{t}'")
        # An ellipsoidal value is always a height. Refusing "depth" here stops
        # the sign mistake that earlier versions let through silently.
        if self.src == "EL" and self.in_type != "height":
            raise ValueError("Ellipsoid input must use value type 'height' (up positive)")
        if self.dst == "EL" and self.out_type != "height":
            raise ValueError("Ellipsoid output must use value type 'height' (up positive)")
        if not self.max_extrap_km >= 0:
            raise ValueError("max_extrap_km must be 0 or more")

    @property
    def formula(self) -> str:
        a = "-in" if self.in_type == "depth" else "in"
        body = f"{a} - (H_{self.dst} - H_{self.src})"
        return f"out = {body}" if self.out_type == "height" else f"out = -({body})"

    def apply(self, model: Model, lon, lat, values):
        """Return (new_values, shift, flag); shift is H_dst - H_src."""
        shift, flag = model.shift(self.src, self.dst).sample(lon, lat, self.max_extrap_km)
        height = -np.asarray(values, float) if self.in_type == "depth" else np.asarray(values, float)
        out = height - shift
        return (-out if self.out_type == "depth" else out), shift, flag


# ---------------------------------------------------------------- model build
def _read_grid(path: Path) -> np.ndarray:
    import pandas as pd
    a = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2], dtype=float).to_numpy()
    i = (a[:, 0] - LON_MIN) * CELLS_PER_DEG
    j = (a[:, 1] - LAT_MIN) * CELLS_PER_DEG
    ii, jj = np.rint(i).astype(int), np.rint(j).astype(int)
    keep = (ii >= 0) & (ii < NX) & (jj >= 0) & (jj < NY)
    if not keep.any():
        raise ModelError(f"{path.name}: no point inside 118-125E, 21-27N")
    if max(np.abs(i - ii)[keep].max(), np.abs(j - jj)[keep].max()) > 0.01:
        raise ModelError(f"{path.name}: points are not on the 30 arc-second grid")
    g = np.full((NY, NX), np.nan)
    g[jj[keep], ii[keep]] = a[keep, 2]
    return g


def build_model(folder, out=None, geoid=None, log=print) -> Path:
    """Convert the MOI .xyz files to one .npz of ellipsoidal heights.

    In the MOI files only MSS (and SEP) are ellipsoidal heights. HAT ... LAT are
    relative to MSS, and MSS_H is MSS above the geoid.
    geoid: optional .xyz of ellipsoidal geoid heights on the same grid, used
    instead of MSS - MSS_H (for example to cover land).
    """
    folder = Path(folder)
    out = Path(out) if out else DEFAULT_MODEL

    def need(name):
        p = folder / f"{name}.xyz"
        if not p.exists():
            raise ModelError(f"Missing file: {p}")
        log(f"reading {p.name}")
        return _read_grid(p)

    mss = need("MSS")
    if np.nanmedian(mss) < 5:
        raise ModelError("MSS.xyz does not look like ellipsoidal heights")
    grids = {"MSS": mss}
    for key in TIDAL:
        rel = need(key)
        if np.nanmax(np.abs(rel)) > 8:
            raise ModelError(
                f"{key}.xyz is not relative to MSS (values up to {np.nanmax(np.abs(rel)):.1f} m). "
                "Use the original MOI files.")
        grids[key] = mss + rel
    if (folder / "SEP.xyz").exists():
        diff = float(np.nanmax(np.abs(need("SEP") - grids["LAT"])))
        if diff > 1e-3:
            raise ModelError(f"SEP.xyz differs from MSS + LAT by up to {diff:.3f} m")
        log(f"check: SEP = MSS + LAT, max difference {diff * 1000:.4f} mm")
    if geoid:
        log(f"reading geoid {geoid}")
        grids["GEOID"] = _read_grid(Path(geoid))
        source = f"geoid from {Path(geoid).name}"
    else:
        grids["GEOID"] = mss - need("MSS_H")
        source = "geoid = MSS - MSS_H"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, info=np.array(f"MOI TWCD2021 30-arcsec grids; {source}"),
                        **{k: g.astype(np.float32) for k, g in grids.items()})
    log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out
