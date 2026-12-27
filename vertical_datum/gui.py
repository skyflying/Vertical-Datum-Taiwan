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
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget)

from . import __version__, bag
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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Vertical Datum Transformation {__version__}")
        self.worker = None
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        for box in (self._surfaces(), self._point(), self._file()):
            v.addWidget(box)
        pix = next((QPixmap(str(p)) for p in FIGURES if p.exists()), QPixmap())
        if not pix.isNull():
            fig = QLabel()
            fig.setPixmap(pix.scaledToWidth(360, Qt.SmoothTransformation))
            fig.setAlignment(Qt.AlignCenter)
            v.addWidget(fig)
        notes = QLabel(
            "註1：深度為基準面至海床的垂直距離，向下為正；高度以基準面起算，向上為正。\n"
            "註2：選 Ellipsoid 時一律為橢球高（向上為正），值類型會自動鎖定。\n"
            "註3：適用範圍 118–125°E、21–27°N 之海域；模型在陸域沒有網格值。\n"
            "註4：flag 0 = 正常內插，1 = 海岸邊緣網格，2 = 以最近網格點外推，9 = 無模型值。\n"
            "Created by Mingyi Hsu")
        notes.setWordWrap(True)
        v.addWidget(notes)
        self._lock_types()

    # ---- layout
    @staticmethod
    def _combo(items):
        c = QComboBox()
        for text, data in items:
            c.addItem(text, data)
        return c

    def _surfaces(self):
        box = QGroupBox("Surfaces")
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
        rows = [("Input surface", self.cmb_src, "Input value", self.cmb_in),
                ("Output surface", self.cmb_dst, "Output value", self.cmb_out),
                ("Coordinates", self.cmb_crs, "Max extrapolation", self.spn_ext)]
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

    def _file(self):
        box = QGroupBox("File (xyz, csv, GeoTIFF, BAG, LAS/LAZ)")
        g = QGridLayout(box)
        self.ed_in, self.ed_out, self.ed_cols = QLineEdit(), QLineEdit(), QLineEdit("1,2,3")
        self.ed_cols.setToolTip("Text files only: x, y, value as column numbers or header names")
        self.cmb_layout = self._combo([("x y in out flag", "full"), ("x y out", "xyz")])
        for r, (t, w, f) in enumerate((("Input", self.ed_in, self.pick_in),
                                       ("Output", self.ed_out, self.pick_out))):
            g.addWidget(QLabel(t), r, 0)
            g.addWidget(w, r, 1, 1, 3)
            b = QPushButton("Browse")
            b.clicked.connect(f)
            g.addWidget(b, r, 4)
        for c, w in enumerate((QLabel("Text columns"), self.ed_cols, QLabel("Text output"), self.cmb_layout)):
            g.addWidget(w, 2, c)
        self.btn_run = QPushButton("Transform")
        self.btn_run.clicked.connect(self.do_file)
        g.addWidget(self.btn_run, 2, 4)
        self.bar = QProgressBar()
        g.addWidget(self.bar, 3, 0, 1, 4)
        self.btn_stop = QPushButton("Cancel")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(lambda: self.worker and self.worker.stop.set())
        g.addWidget(self.btn_stop, 3, 4)
        self.lbl_file = QLabel("")
        self.lbl_file.setWordWrap(True)
        g.addWidget(self.lbl_file, 4, 0, 1, 5)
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
        options = {"crs": self._crs(), "layout": self.cmb_layout.currentData()}
        if Path(src).suffix.lower() not in RASTER_EXT | LAS_EXT | BAG_EXT:
            options["columns"] = [c for c in self.ed_cols.text().split(",") if c.strip()] or None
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
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.bar.setValue(0)
        self.lbl_file.setText("Running...")
        self.worker = Worker(src, dst, tr, options)
        self.worker.progressed.connect(self.bar.setValue)
        self.worker.done.connect(self.on_done)
        self.worker.start()

    def on_done(self, ok, message):
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_file.setText(message)
        if not ok:
            self.bar.setValue(0)
            QMessageBox.warning(self, "Transform error", message)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.stop.set()
            self.worker.wait()
        event.accept()


def main():
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
    app = QApplication(sys.argv[:1])
    w = MainWindow()
    w.show()
    return app.exec_()
