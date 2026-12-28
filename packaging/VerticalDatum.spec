# PyInstaller recipe. Run from the repository root:
#   pyinstaller --noconfirm packaging/VerticalDatum.spec
# Gives dist/VerticalDatum with VerticalDatum.exe (window) and vdatum.exe (command line).
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = os.path.dirname(SPECPATH)
common = dict(
    pathex=[root],
    datas=[
        (os.path.join(root, "vertical_datum", "data", "twcd2021.npz"), "vertical_datum/data"),
        (os.path.join(root, "datum_relationship.png"), "."),
        (os.path.join(root, "README.md"), "."),
        (os.path.join(root, "LICENSE"), "."),
        *collect_data_files("rasterio"),
        *collect_data_files("pyproj"),
    ],
    hiddenimports=[*collect_submodules("rasterio", filter=lambda n: ".rio" not in n), "laspy", "lazrs", "h5py"],
    excludes=["tkinter", "matplotlib", "IPython", "numba", "llvmlite", "PIL", "pytest", "PySide6", "PyQt6"],
)
window = Analysis([os.path.join(root, "depth_trans_ver.py")], **common)
command = Analysis([os.path.join(SPECPATH, "vdatum_cli.py")], **common)

exe_window = EXE(PYZ(window.pure), window.scripts, exclude_binaries=True, name="VerticalDatum", console=False)
exe_command = EXE(PYZ(command.pure), command.scripts, exclude_binaries=True, name="vdatum", console=True)
COLLECT(exe_window, window.binaries, window.datas, exe_command, command.binaries, command.datas, name="VerticalDatum")
