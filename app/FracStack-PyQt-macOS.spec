# -*- mode: python ; coding: utf-8 -*-
"""macOS bundle configuration for the FracStack PyQt application.

This spec is intentionally separate from the Windows spec.  PyInstaller
builds with the native dependencies of the operating system on which it is
run, so this file must be executed on a macOS runner.
"""

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs


# These packages contain compiled extensions and/or optional modules that are
# not always found by PyInstaller's normal import analysis.
llvmlite_binaries = collect_dynamic_libs("llvmlite")
imagecodecs_datas, imagecodecs_binaries, imagecodecs_hiddenimports = collect_all(
    "imagecodecs", include_py_files=True
)
tifffile_datas, tifffile_binaries, tifffile_hiddenimports = collect_all(
    "tifffile", include_py_files=True
)

binaries = list(
    dict.fromkeys(llvmlite_binaries + imagecodecs_binaries + tifffile_binaries)
)
datas = list(
    dict.fromkeys(
        [
            # The application uses this at runtime for its Qt window icon.
            ("icons/fracstack.ico", "."),
            ("fracstacklogo.png", "."),
        ]
        + imagecodecs_datas
        + tifffile_datas
    )
)

hiddenimports = list(
    dict.fromkeys(
        [
            "fracstack",
            "fracstack.core",
            "fracstack.boxcount",
            "fracstack.image_processing",
            "fracstack.tiling",
            "fracstack.visualization",
            "skimage.feature.canny",
            "matplotlib.backends.backend_agg",
            "PIL.Image",
            "PyQt6",
            "PyQt6.QtCore",
            "PyQt6.QtGui",
            "PyQt6.QtWidgets",
            "numpy",
            "scipy",
            "matplotlib",
            "skimage",
            "sklearn",
            "pandas",
            "numba",
            "llvmlite",
            "llvmlite.binding",
            "llvmlite.binding.ffi",
        ]
        + imagecodecs_hiddenimports
        + tifffile_hiddenimports
    )
)

a = Analysis(
    ["fracstack_pyQT.py"],
    pathex=[".", ".."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "customtkinter"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

# Build an onedir application first, then wrap it in the normal macOS .app
# bundle.  Distributing the resulting bundle as a zip preserves its resource
# fork and permissions.
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FracStack",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="FracStack",
)

app = BUNDLE(
    coll,
    name="FracStack.app",
    icon="fracstack.icns",
    bundle_identifier="edu.uoregon.fracstack",
)
