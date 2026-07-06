# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for Vector+ Image Builder (Day 1).
# Run: pyinstaller vector-plus-image-builder.spec
# Produces: dist/vector-plus-image-builder.exe
#
# NOT executed by the Day 1 build agent — Andy runs this manually after
# smoke-testing the Python source.
#
# Docling drags a huge tree (torch, transformers, opencv). Expect a large
# artifact; slimming (excludes, onedir, UPX) is a follow-up per the same
# post-MVP path Cart Builder took.

from PyInstaller.utils.hooks import collect_data_files, collect_submodules


hiddenimports = []
hiddenimports += collect_submodules("docling")
hiddenimports += collect_submodules("docling_core")
hiddenimports += collect_submodules("docling_ibm_models")
hiddenimports += collect_submodules("docling_parse")
hiddenimports += collect_submodules("easyocr")
hiddenimports += collect_submodules("transformers")
hiddenimports += [
    "fastapi",
    "uvicorn",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "python_multipart",
    "multipart",
    "truststore",
    "fitz",
    "PIL",
    "PIL.Image",
    "numpy",
]

datas = []
datas += collect_data_files("docling")
datas += collect_data_files("docling_core")
datas += collect_data_files("docling_ibm_models")
datas += collect_data_files("docling_parse")
datas += collect_data_files("easyocr")


a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="vector-plus-image-builder",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
