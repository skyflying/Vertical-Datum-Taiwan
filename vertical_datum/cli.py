"""Command line: python -m vertical_datum {point,file,batch,sep,build,gui}"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, bag, batch
from .core import DEFAULT_EXTRAP_KM, FLAGS, SURFACES, Transform, build_model, get_model
from .files import BAG_EXT, convert_file, export_shift


def _parser():
    p = argparse.ArgumentParser(prog="vertical_datum", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--from", dest="src", required=True, help="input surface: " + ", ".join(SURFACES))
    base.add_argument("--to", dest="dst", required=True, help="output surface")
    base.add_argument("--model", help="model .npz (default: the bundled one)")
    conv = argparse.ArgumentParser(add_help=False, parents=[base])
    conv.add_argument("--in-type", choices=("depth", "height"),
                      help="depth = down +, height = up + (default: depth; height for EL and BAG)")
    conv.add_argument("--out-type", choices=("depth", "height"))
    conv.add_argument("--crs", help="horizontal CRS of the input, e.g. EPSG:3826")
    conv.add_argument("--max-extrap-km", type=float, default=DEFAULT_EXTRAP_KM,
                      help="furthest distance to fill beyond the grid edge; 0 = off (default: %(default)s)")
    s = sub.add_parser("point", parents=[conv], help="convert one point")
    s.add_argument("x", type=float)
    s.add_argument("y", type=float)
    s.add_argument("value", type=float)
    text = argparse.ArgumentParser(add_help=False)
    text.add_argument("--columns", help="text files: x,y,value as numbers or header names, e.g. 2,1,4")
    text.add_argument("--layout", choices=("full", "xyz"), default="full",
                      help="text files: full = x y in out flag, xyz = x y out")
    text.add_argument("-y", "--yes", action="store_true",
                      help="BAG: convert even if the file's vertical datum is not stated or differs from --from")
    s = sub.add_parser("file", parents=[conv, text], help="convert xyz/csv/GeoTIFF/BAG/LAS/LAZ files")
    s.add_argument("inputs", nargs="+")
    s.add_argument("-o", "--output", required=True, help="output file, or folder for several inputs")
    s = sub.add_parser("batch", parents=[conv, text], help="convert whole folders and write a summary table")
    s.add_argument("inputs", nargs="+", help="folders and/or files")
    s.add_argument("-o", "--output", required=True, help="output folder")
    s.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    s.add_argument("--overwrite", action="store_true", help="convert again when the output exists (default: skip)")
    s.add_argument("--dry-run", action="store_true", help="only list what would be converted")
    s = sub.add_parser("sep", parents=[base], help="export H_to - H_from as GeoTIFF")
    s.add_argument("-o", "--output", required=True)
    s = sub.add_parser("build", help="build the model from the MOI .xyz files")
    s.add_argument("folder")
    s.add_argument("--geoid", help="ellipsoidal geoid heights (.xyz, same grid) instead of MSS - MSS_H")
    s.add_argument("-o", "--output")
    s = sub.add_parser("gui", help="open the window")
    s.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    return p


def _only_bag(inputs, recursive):
    """True when every file is a BAG, whose values are always heights."""
    files = []
    for p in map(Path, inputs):
        files += [q for q in (p.rglob("*") if recursive else p.glob("*"))
                  if q.suffix.lower() in batch.SUPPORTED] if p.is_dir() else [p]
    return bool(files) and all(f.suffix.lower() in BAG_EXT for f in files)


def _transform(a):
    is_bag = _only_bag(getattr(a, "inputs", []), getattr(a, "recursive", False))

    def default(t, surface):
        return t or ("height" if is_bag or surface.upper() in ("EL", "ELLIPSOID") else "depth")
    return Transform(a.src, a.dst, default(a.in_type, a.src), default(a.out_type, a.dst), a.max_extrap_km)


def _confirm_datum(path, tr, yes):
    warning = bag.datum_warning(path, tr.src)
    if not warning or yes:
        return                                  # convert_file repeats it in the summary and report
    if sys.stdin.isatty():
        print(f"{path.name}: WARNING: {warning}", file=sys.stderr)
        if input("Convert anyway? [y/N] ").strip().lower() in ("y", "yes"):
            return
        raise ValueError("not converted")
    raise ValueError(f"{warning} Add --yes to convert anyway.")


def _batch(a, tr, model, columns):
    jobs = batch.plan(a.inputs, a.output, tr, a.recursive)
    if not jobs:
        raise ValueError("No supported file was found")
    if a.dry_run:
        for j in jobs:
            print(f"{j.src} -> {j.dst}" + ("   (exists)" if j.dst.exists() else ""))
        print(f"{len(jobs)} file(s)")
        return 0

    def on_job(i, job):
        if job.status != "running":
            print(f"[{i + 1}/{len(jobs)}] {job.src.name}: {job.status}"
                  + (f" - {job.message}" if job.message else ""), flush=True)
    summary = batch.run(jobs, a.output, tr, model, crs=a.crs, columns=columns, layout=a.layout,
                        overwrite=a.overwrite, accept_datum=a.yes, on_job=on_job)
    print(f"{batch.counts(jobs)}. Summary: {summary}")
    return 1 if any(j.status == "failed" for j in jobs) else 0


def _run(a):
    if a.cmd == "gui":
        from .gui import main as gui
        return gui(check=a.check)
    if a.cmd == "build":
        build_model(a.folder, a.output, a.geoid)
        return 0
    if a.cmd == "sep":
        print(export_shift(a.output, a.src, a.dst, get_model(a.model)))
        return 0
    tr, model = _transform(a), get_model(a.model)
    if a.cmd == "point":
        from .files import _to_lonlat
        fwd = _to_lonlat(a.crs) if a.crs else None
        lon, lat = fwd(a.x, a.y) if fwd else (a.x, a.y)
        new, shift, flag = tr.apply(model, [lon], [lat], [a.value])
        print(f"{tr.dst} {tr.out_type}: {new[0]:.3f} m   "
              f"(H_{tr.dst} - H_{tr.src} = {shift[0]:.3f} m; flag {flag[0]}: {FLAGS[int(flag[0])]})")
        return 0
    columns = a.columns.split(",") if a.columns else None
    if a.cmd == "batch":
        return _batch(a, tr, model, columns)
    out = Path(a.output)
    many = len(a.inputs) > 1 or out.is_dir()
    failed = 0
    for f in map(Path, a.inputs):
        target = out / f"{f.stem}_{tr.dst}{f.suffix}" if many else out
        try:
            if f.suffix.lower() in BAG_EXT and f.is_file():
                _confirm_datum(f, tr, a.yes)
            st = convert_file(f, target, tr, model, crs=a.crs, layout=a.layout,
                              columns=columns)
            print(f"{f.name} -> {target}: {st.summary()}")
        except Exception as e:                  # keep going with the other files
            failed += 1
            print(f"{f.name}: ERROR: {e}", file=sys.stderr)
    return 1 if failed else 0


def main(argv=None):
    a = _parser().parse_args(argv)
    try:
        return _run(a)
    except (ValueError, RuntimeError, OSError, ImportError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
