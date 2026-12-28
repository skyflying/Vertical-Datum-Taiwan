"""PyQt5 window."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from . import __version__, bag, batch
from .core import DEFAULT_EXTRAP_KM, FLAGS, SURFACES, Transform, get_model
from .files import BAG_EXT, LAS_EXT, RASTER_EXT, Cancelled, _to_lonlat, convert_file

CRS_CHOICES = [
    ("Auto (from file; WGS84 for text)", None),
    ("WGS84 lon/lat (EPSG:4326)", "EPSG:4326"),
    ("TWD97 TM2 121 (EPSG:3826)", "EPSG:3826"),
    ("TWD97 TM2 119 (EPSG:3825)", "EPSG:3825"),
]
TYPES = [("Depth (down +)", "depth"), ("Height (up +)", "height")]
FILE_FILTER = ("Supported files (*.xyz *.txt *.csv *.dat *.tif *.tiff *.bag *.las *.laz);;All files (*.*)")
FIGURES = [Path(__file__).resolve().parent.parent / "datum_relationship.png", Path("file/fig1.png")]


class Worker(QThread):
    progressed = pyqtSignal(int)
    done = pyqtSignal(bool, str)

    def __init__(self, src, dst, tr, options):
        super().__init__()
        self.args = src, dst, tr, options
        self.stop = threading.Event()

    def run(self):
        src, dst, tr, options = self.args
        try:
            st = convert_file(src, dst, tr, get_model(), cancelled=self.stop.is_set,
                              progress=lambda f: self.progressed.emit(int(f * 100)), **options)
            self.done.emit(True, "Done: " + st.summary())
        except Cancelled:
            self.done.emit(True, "Cancelled. No output was written.")
        except Exception as e:
            self.done.emit(False, str(e))


class BatchWorker(QThread):
    progressed = pyqtSignal(int)
    job_changed = pyqtSignal(int, str, str)
    done = pyqtSignal(bool, str)

    def __init__(self, jobs, outdir, tr, options):
        super().__init__()
        self.args = jobs, outdir, tr, options
        self.stop = threading.Event()

    def run(self):
        jobs, outdir, tr, options = self.args
        try:
            path = batch.run(jobs, outdir, tr, get_model(), cancelled=self.stop.is_set,
                             progress=lambda f: self.progressed.emit(int(f * 100)),
                             on_job=lambda i, j: self.job_changed.emit(i, j.status, j.message), **options)
            self.done.emit(True, f"{batch.counts(jobs)}. Summary: {path}")
        except Exception as e:
            self.done.emit(False, str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Vertical Datum Transformation {__version__}")
        self.worker = None
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        settings = self._surfaces()
        self.tabs = QTabWidget()
        self.tabs.addTab(self._file(), "Single file")
        self.tabs.addTab(self._batch(), "Batch")
        self.tabs.addTab(self._notes(), "Notes")
        for box in (settings, self._point(), self.tabs, self._run_bar()):
            v.addWidget(box)
        self._lock_types()

    @staticmethod
    def _notes():
        box = QWidget()
        v = QVBoxLayout(box)
        pix = next((QPixmap(str(p)) for p in FIGURES if p.exists()), QPixmap())
        if not pix.isNull():
            fig = QLabel()
            fig.setPixmap(pix.scaledToWidth(300, Qt.SmoothTransformation))
            fig.setAlignment(Qt.AlignCenter)
            v.addWidget(fig)
        notes = QLabel(
            "1. Depth is measured down from the surface (down positive); height is measured up from it (up positive).\n"
            "2. Ellipsoid values are always heights (up positive), so the value type is locked.\n"
            "3. Valid for the sea within 118-125E, 21-27N. The model has no grid values on land.\n"
            "4. Flag 0 = interpolated, 1 = coastline cell, 2 = extrapolated from the nearest node, 9 = no model value.\n"
            "Created by Mingyi Hsu. License: GNU GPL version 3, no warranty. "
            "Source: https://github.com/skyflying/Vertical-Datum-Taiwan")
        notes.setWordWrap(True)
        v.addWidget(notes)
        return box

    # ---- layout
    @staticmethod
    def _combo(items):
        c = QComboBox()
        for text, data in items:
            c.addItem(text, data)
        return c

    def _surfaces(self):
        box = QGroupBox("Settings")
        g = QGridLayout(box)
        names = [(t, k) for k, t in SURFACES.items()]
        self.cmb_src, self.cmb_dst = self._combo(names), self._combo(names)
        self.cmb_dst.setCurrentIndex(self.cmb_dst.findData("LAT"))
        self.cmb_in, self.cmb_out = self._combo(TYPES), self._combo(TYPES)
        self.cmb_crs = self._combo(CRS_CHOICES)
        self.cmb_crs.setEditable(True)
        self.cmb_crs.setToolTip("Pick one, or type another code such as EPSG:32651")
        self.spn_ext = QDoubleSpinBox()
        self.spn_ext.setRange(0, 50)
        self.spn_ext.setValue(DEFAULT_EXTRAP_KM)
        self.spn_ext.setSuffix(" km")
        self.ed_cols = QLineEdit("1,2,3")
        self.ed_cols.setToolTip("Text files only: x, y, value as column numbers or header names")
        self.cmb_layout = self._combo([("x y in out flag", "full"), ("x y out", "xyz")])
        rows = [("Input surface", self.cmb_src, "Input value", self.cmb_in),
                ("Output surface", self.cmb_dst, "Output value", self.cmb_out),
                ("Coordinates", self.cmb_crs, "Max extrapolation", self.spn_ext),
                ("Text columns", self.ed_cols, "Text output", self.cmb_layout)]
        for r, (a, w1, b, w2) in enumerate(rows):
            for c, w in enumerate((QLabel(a), w1, QLabel(b), w2)):
                g.addWidget(w, r, c)
        g.setColumnStretch(1, 1)
        for c in (self.cmb_src, self.cmb_dst):
            c.currentIndexChanged.connect(self._lock_types)
        return box

    def _point(self):
        box = QGroupBox("Single point")
        g = QGridLayout(box)
        self.ed_x, self.ed_y, self.ed_v = QLineEdit(), QLineEdit(), QLineEdit()
        for c, (t, w, hint) in enumerate((("Longitude / E", self.ed_x, "119.9"),
                                          ("Latitude / N", self.ed_y, "23.6"),
                                          ("Input value (m)", self.ed_v, "20.0"))):
            g.addWidget(QLabel(t), 0, c)
            w.setPlaceholderText(f"e.g. {hint}")
            w.returnPressed.connect(self.do_point)
            g.addWidget(w, 1, c)
        b = QPushButton("Transform")
        b.clicked.connect(self.do_point)
        g.addWidget(b, 1, 3)
        self.lbl_point = QLabel("Result: —")
        self.lbl_point.setTextInteractionFlags(Qt.TextSelectableByMouse)
        g.addWidget(self.lbl_point, 2, 0, 1, 4)
        return box

    @staticmethod
    def _button(text, slot):
        b = QPushButton(text)
        b.clicked.connect(lambda: slot())
        return b

    def _file(self):
        box = QWidget()
        g = QGridLayout(box)
        self.ed_in, self.ed_out = QLineEdit(), QLineEdit()
        for r, (t, w, f) in enumerate((("Input", self.ed_in, self.pick_in),
                                       ("Output", self.ed_out, self.pick_out))):
            g.addWidget(QLabel(t), r, 0)
            g.addWidget(w, r, 1)
            g.addWidget(self._button("Browse", f), r, 2)
        g.addWidget(QLabel("xyz, txt, csv, GeoTIFF, BAG, LAS/LAZ"), 2, 1)
        g.setRowStretch(3, 1)
        return box

    def _batch(self):
        box = QWidget()
        g = QGridLayout(box)
        self.batch_inputs, self.jobs = [], []
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["File", "Status", "Message"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 220)
        self.table.setMinimumHeight(130)
        self.chk_sub = QCheckBox("Include sub-folders")
        self.chk_over = QCheckBox("Overwrite existing outputs")
        self.ed_dir = QLineEdit()
        for c, w in enumerate((self._button("Add files", self.add_files), self._button("Add folder", self.add_folder),
                               self._button("Clear", self.clear_batch), self.chk_sub, self.chk_over)):
            g.addWidget(w, 0, c)
        g.addWidget(self.table, 1, 0, 1, 6)
        g.addWidget(QLabel("Output folder"), 2, 0)
        g.addWidget(self.ed_dir, 2, 1, 1, 4)
        g.addWidget(self._button("Browse", self.pick_dir), 2, 5)
        g.setColumnStretch(4, 1)
        self.chk_sub.toggled.connect(lambda: self.refresh_batch())
        self.cmb_dst.currentIndexChanged.connect(lambda: self.refresh_batch())
        return box

    def _run_bar(self):
        box = QWidget()
        g = QGridLayout(box)
        g.setContentsMargins(0, 0, 0, 0)
        self.bar = QProgressBar()
        self.btn_run = self._button("Transform files", self.do_run)
        self.btn_stop = self._button("Cancel", lambda: self.worker and self.worker.stop.set())
        self.btn_stop.setEnabled(False)
        self.lbl_file = QLabel("")
        self.lbl_file.setWordWrap(True)
        self.lbl_file.setTextInteractionFlags(Qt.TextSelectableByMouse)
        for c, w in enumerate((self.bar, self.btn_run, self.btn_stop)):
            g.addWidget(w, 0, c)
        g.addWidget(self.lbl_file, 1, 0, 1, 3)
        return box

    # ---- behaviour
    def _lock_types(self):
        for surf, typ in ((self.cmb_src, self.cmb_in), (self.cmb_dst, self.cmb_out)):
            ell = surf.currentData() == "EL"
            if ell:
                typ.setCurrentIndex(1)
            elif not typ.isEnabled():
                typ.setCurrentIndex(0)
            typ.setEnabled(not ell)

    def _tr(self):
        return Transform(self.cmb_src.currentData(), self.cmb_dst.currentData(),
                         self.cmb_in.currentData(), self.cmb_out.currentData(), self.spn_ext.value())

    def _crs(self):
        text = self.cmb_crs.currentText().strip()
        i = self.cmb_crs.findText(text)
        return self.cmb_crs.itemData(i) if i >= 0 else (text or None)

    def do_point(self):
        try:
            x, y, val = (float(e.text()) for e in (self.ed_x, self.ed_y, self.ed_v))
        except ValueError:
            QMessageBox.information(self, "Input", "Enter numbers for the coordinates and the value.")
            return
        try:
            tr, crs = self._tr(), self._crs()
            fwd = _to_lonlat(crs) if crs else None
            lon, lat = fwd(x, y) if fwd else (x, y)
            new, shift, flag = tr.apply(get_model(), [lon], [lat], [val])
        except Exception as e:
            QMessageBox.warning(self, "Transform error", str(e))
            return
        if np.isnan(new[0]):
            self.lbl_point.setText("Result: no model value here (outside the range, or on land)")
        else:
            self.lbl_point.setText(
                f"Result: {new[0]:.3f} m  {tr.dst} {tr.out_type}   |   H_{tr.dst} − H_{tr.src} = "
                f"{shift[0]:.3f} m   |   flag {flag[0]}: {FLAGS[int(flag[0])]}")

    def pick_in(self):
        path, _ = QFileDialog.getOpenFileName(self, "Input file", "", FILE_FILTER)
        if path:
            self.ed_in.setText(path)
            p = Path(path)
            if p.suffix.lower() in BAG_EXT:    # BAG elevations are heights
                self.cmb_in.setCurrentIndex(1)
                self.cmb_out.setCurrentIndex(1)
            self.ed_out.setText(str(p.with_name(f"{p.stem}_{self.cmb_dst.currentData()}{p.suffix}")))

    def pick_out(self):
        path, _ = QFileDialog.getSaveFileName(self, "Output file", self.ed_out.text(), "All files (*.*)")
        if path:
            self.ed_out.setText(path)

    def do_file(self):
        src, dst = self.ed_in.text().strip(), self.ed_out.text().strip()
        if not src or not dst:
            QMessageBox.information(self, "Input", "Choose the input and output files.")
            return
        try:
            tr = self._tr()
        except ValueError as e:
            QMessageBox.warning(self, "Transform error", str(e))
            return
        options = self._options()
        if Path(src).suffix.lower() in RASTER_EXT | LAS_EXT | BAG_EXT:
            options["columns"] = None
        if Path(src).suffix.lower() in BAG_EXT and Path(src).is_file():
            try:
                warning = bag.datum_warning(src, tr.src)
            except ValueError as e:
                QMessageBox.warning(self, "Transform error", str(e))
                return
            if warning and QMessageBox.warning(
                    self, "Vertical datum", f"{warning}\n\nConvert anyway?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                self.lbl_file.setText("Not converted: check the input surface.")
                return
        self._start(Worker(src, dst, tr, options))

    def _options(self):
        return {"crs": self._crs(), "layout": self.cmb_layout.currentData(),
                "columns": [c for c in self.ed_cols.text().split(",") if c.strip()] or None}

    def _lock(self, running):
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        for w in (self.tabs, self.cmb_dst):    # both would rebuild the job list while it runs
            w.setEnabled(not running)

    def _start(self, worker):
        self._lock(True)
        self.bar.setValue(0)
        self.lbl_file.setText("Running...")
        self.worker = worker
        worker.progressed.connect(self.bar.setValue)
        worker.done.connect(self.on_done)
        worker.start()

    def do_run(self):
        if self.tabs.currentIndex() == 2:
            self.tabs.setCurrentIndex(0)       # from Notes, show the files first
            return
        (self.do_batch if self.tabs.currentIndex() == 1 else self.do_file)()

    # ---- batch
    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Input files", "", FILE_FILTER)
        self.add_inputs(paths)

    def add_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Input folder")
        self.add_inputs([path] if path else [])

    def add_inputs(self, paths):
        self.batch_inputs += [p for p in paths if p not in self.batch_inputs]
        if paths and not self.ed_dir.text():
            first = Path(paths[0])
            self.ed_dir.setText(str((first if first.is_dir() else first.parent) / "converted"))
        self.refresh_batch()

    def clear_batch(self):
        self.batch_inputs = []
        self.ed_dir.clear()
        self.refresh_batch()

    def pick_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Output folder", self.ed_dir.text())
        if path:
            self.ed_dir.setText(path)

    def refresh_batch(self):
        # Only the output surface matters for the file names, so the value types are fixed here.
        naming = Transform("MSS", self.cmb_dst.currentData(), "height", "height")
        try:
            self.jobs = batch.plan(self.batch_inputs, self.ed_dir.text().strip() or ".", naming,
                                   self.chk_sub.isChecked())
        except (ValueError, OSError) as e:
            self.jobs = []
            QMessageBox.warning(self, "Batch", str(e))
        self.table.setRowCount(len(self.jobs))
        for r, j in enumerate(self.jobs):
            for c, text in enumerate((j.src.name, j.status, "")):
                self.table.setItem(r, c, QTableWidgetItem(text))
            self.table.item(r, 0).setToolTip(str(j.src))
        self.tabs.setTabText(1, f"Batch ({len(self.jobs)})" if self.jobs else "Batch")

    def on_job(self, row, status, message):
        self.table.item(row, 1).setText(status)
        self.table.item(row, 2).setText(message)
        self.table.item(row, 2).setToolTip(message)
        self.table.scrollToItem(self.table.item(row, 0))

    def do_batch(self):
        self.refresh_batch()
        outdir = self.ed_dir.text().strip()
        if not self.jobs or not outdir:
            QMessageBox.information(self, "Batch", "Add files or a folder, and choose the output folder.")
            return
        try:
            tr = self._tr()
        except ValueError as e:
            QMessageBox.warning(self, "Transform error", str(e))
            return
        warned = batch.datum_warnings(self.jobs, tr)
        accept = False
        if warned:
            text = "\n".join(f"{p.name}: {w}" for p, w in list(warned.items())[:5])
            more = f"\n... and {len(warned) - 5} more" if len(warned) > 5 else ""
            answer = QMessageBox.warning(
                self, "Vertical datum",
                f"{text}{more}\n\nConvert these {len(warned)} BAG file(s) anyway? With No, only they are left out.",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.No)
            if answer == QMessageBox.Cancel:
                return
            accept = answer == QMessageBox.Yes
        worker = BatchWorker(self.jobs, outdir, tr, {
            **self._options(), "overwrite": self.chk_over.isChecked(), "accept_datum": accept})
        worker.job_changed.connect(self.on_job)
        self._start(worker)

    def on_done(self, ok, message):
        self._lock(False)
        self.lbl_file.setText(message)
        if not ok:
            self.bar.setValue(0)
            QMessageBox.warning(self, "Transform error", message)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.stop.set()
            self.worker.wait()
        event.accept()


def main(check=False):
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
    app = QApplication(sys.argv[:1])
    w = MainWindow()
    w.show()
    if check:                                  # used by the build to prove that the window opens
        get_model().surface("LAT")
        app.processEvents()
        return 0
    return app.exec_()
