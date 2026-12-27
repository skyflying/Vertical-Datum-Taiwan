"""Convert many files, or whole folders, with one set of options."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from . import bag
from .core import Model, Transform
from .files import BAG_EXT, LAS_EXT, RASTER_EXT, TEXT_EXT, Cancelled, convert_file

SUPPORTED = TEXT_EXT | RASTER_EXT | LAS_EXT | BAG_EXT
SUMMARY_NAME = "batch_summary.csv"


@dataclass
class Job:
    src: Path
    dst: Path
    status: str = "waiting"        # waiting, running, ok, skipped, failed, cancelled
    message: str = ""
    result: dict = field(default_factory=dict)


def plan(inputs, outdir, tr: Transform, recursive=False) -> list[Job]:
    """List the files to convert. Folders keep their sub-folder layout in outdir."""
    outdir = Path(outdir)
    out_abs = outdir.resolve()
    jobs, seen, taken = [], set(), set()
    for item in map(Path, inputs):
        if item.is_dir():
            found = sorted(p for p in (item.rglob("*") if recursive else item.glob("*"))
                           if p.is_file() and p.suffix.lower() in SUPPORTED)
            base = item
        elif item.is_file():
            if item.suffix.lower() not in SUPPORTED:
                raise ValueError(f"File type not supported: {item}")
            found, base = [item], item.parent
        else:
            raise FileNotFoundError(f"Not found: {item}")
        for p in found:
            full = p.resolve()
            # Results of an earlier run in the output folder are not inputs.
            made_here = out_abs in full.parents and (
                p.name == SUMMARY_NAME or Path(f"{p}.report.json").exists())
            if full in seen or p.name.startswith("~") or made_here:
                continue
            seen.add(full)
            folder = outdir / p.parent.relative_to(base)
            name, n = f"{p.stem}_{tr.dst}{p.suffix}", 2
            while str(folder / name).lower() in taken:
                name, n = f"{p.stem}_{tr.dst}_{n}{p.suffix}", n + 1
            taken.add(str(folder / name).lower())
            jobs.append(Job(p, folder / name))
    return jobs


def datum_warnings(jobs, tr) -> dict:
    """Vertical datum warnings of the BAG files, keyed by source path."""
    found = {}
    for job in jobs:
        if job.src.suffix.lower() in BAG_EXT:
            try:
                warning = bag.datum_warning(job.src, tr.src)
            except ValueError:
                continue                       # run() reports the unreadable file
            if warning:
                found[job.src] = warning
    return found


def run(jobs, outdir, tr: Transform, model: Model, *, crs=None, columns=None, layout="full",
        overwrite=False, accept_datum=False, progress=None, on_job=None, cancelled=None) -> Path:
    """Convert the jobs one by one; a failed file does not stop the others.

    progress  called with 0..1 over all files;  on_job(index, job) on every status change
    Returns the path of the summary table.
    """
    outdir = Path(outdir)
    sizes = [max(1, j.src.stat().st_size) if j.src.exists() else 1 for j in jobs]
    total, before = sum(sizes) or 1, 0
    stop = cancelled or (lambda: False)

    def update(i, status, message=""):
        jobs[i].status, jobs[i].message = status, message
        if on_job:
            on_job(i, jobs[i])

    for i, job in enumerate(jobs):
        job.result = {}
        if stop():
            update(i, "cancelled")
            continue
        if job.dst.exists() and not overwrite:
            update(i, "skipped", "output already exists")
        else:
            update(i, "running")
            try:
                if job.src.suffix.lower() in BAG_EXT and not accept_datum:
                    warning = bag.datum_warning(job.src, tr.src)
                    if warning:
                        raise ValueError(warning)
                text = job.src.suffix.lower() in TEXT_EXT
                st = convert_file(
                    job.src, job.dst, tr, model, crs=crs, columns=columns if text else None, layout=layout,
                    progress=(lambda f: progress((before + f * sizes[i]) / total)) if progress else None,
                    cancelled=stop)
                job.result = st.as_dict()
                update(i, "ok", st.summary())
            except Cancelled:
                update(i, "cancelled")
            except Exception as e:             # keep going with the other files
                update(i, "failed", str(e) or type(e).__name__)
        before += sizes[i]
        if progress:
            progress(before / total)
    return _write_summary(jobs, outdir, tr)


def _write_summary(jobs, outdir, tr) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / SUMMARY_NAME
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # BOM: Excel reads Chinese names
        w = csv.writer(f)
        w.writerow(["input", "output", "status", "from", "to", "points", "flag_0", "flag_1", "flag_2", "flag_9",
                    "skipped_rows", "shift_min_m", "shift_mean_m", "shift_max_m", "message"])
        for j in jobs:
            r, shift = j.result, j.result.get("shift_m", {})
            flags = [r["flags"][k]["count"] for k in ("0", "1", "2", "9")] if r else [""] * 4
            w.writerow([j.src, j.dst if j.status in ("ok", "skipped") else "", j.status,
                        f"{tr.src} {tr.in_type}", f"{tr.dst} {tr.out_type}", r.get("points", ""), *flags,
                        r.get("skipped_rows", ""), shift.get("min", ""), shift.get("mean", ""),
                        shift.get("max", ""), j.message])
    return path


def counts(jobs) -> str:
    n = {}
    for j in jobs:
        n[j.status] = n.get(j.status, 0) + 1
    return ", ".join(f"{n[k]} {k}" for k in ("ok", "skipped", "failed", "cancelled") if k in n) or "no file"
