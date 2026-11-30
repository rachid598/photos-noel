# -*- mode: python ; coding: utf-8 -*-
# Spécification PyInstaller de PhotoStudio École (Windows, macOS, Linux).
#   pyinstaller packaging/photostudio.spec --noconfirm
# Les modèles ONNX doivent être présents dans ./models (scripts/fetch_models.py).
import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(ROOT))
from photostudio import __version__  # noqa: E402
from photostudio.matting.models import MODELS  # noqa: E402

block_cipher = None
datas = [
    (str(ROOT / "photostudio" / "resources"), "photostudio/resources"),
    (str(ROOT / "THIRD_PARTY_NOTICES.md"), "photostudio/resources"),
    (str(ROOT / "LICENSE"), "photostudio/resources"),
]
missing = []
for info in MODELS.values():
    f = ROOT / "models" / info.filename
    if f.exists():
        datas.append((str(f), "models"))
    else:
        missing.append(info.filename)
if missing and "--allow-missing-models" not in sys.argv:
    print("ATTENTION : modèles absents :", ", ".join(missing), "- lancez scripts/fetch_models.py")

# Modules Qt inutiles exclus (taille réduite, surface d'attaque réduite)
excludes = [
    "tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DInput", "PySide6.Qt3DExtras", "PySide6.QtQuick",
    "PySide6.QtQml", "PySide6.QtQuickWidgets", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtBluetooth", "PySide6.QtNetworkAuth",
    "PySide6.QtPositioning", "PySide6.QtLocation", "PySide6.QtSensors", "PySide6.QtSerialPort",
    "PySide6.QtWebSockets", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtDesigner", "PySide6.QtHelp",
    "PySide6.QtTest", "PySide6.QtSql", "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtSpatialAudio",
    "PySide6.QtTextToSpeech", "PySide6.QtHttpServer", "PySide6.QtGraphs",
    "onnxruntime.training", "onnxruntime.transformers", "onnxruntime.quantization", "onnxruntime.tools",
]

icon_win = str(ROOT / "packaging" / "icon.ico")
icon_mac = str(ROOT / "packaging" / "icon.icns")

a = Analysis(
    [str(ROOT / "photostudio" / "__main__.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=["pi_heif", "PySide6.QtSvg"],
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    cipher=block_cipher,
)
# Retire les bibliothèques Qt non utilisées (Quick/QML/PDF…) et les traductions
# autres que le français : installateur plus léger.
_DROP = ("Qt6Quick", "Qt6Qml", "Qt6Pdf", "Qt6VirtualKeyboard", "Qt6ShaderTools", "Qt6OpenGLWidgets",
         "Qt6Quick3D", "Qt6Charts", "Qt6Multimedia", "Qt6WebEngine", "Qt6Designer", "Qt6Positioning")


def _keep(entry):
    name = entry[0].replace("\\", "/")
    base = name.rsplit("/", 1)[-1]
    if any(d in base for d in _DROP):
        return False
    if "/translations/" in name and name.endswith(".qm") and not base.startswith(("qtbase_fr", "qt_fr")):
        return False
    return True


a.binaries = [b for b in a.binaries if _keep(b)]
a.datas = [d for d in a.datas if _keep(d)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PhotoStudioEcole",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=icon_win if sys.platform == "win32" and Path(icon_win).exists() else None,
    version=str(ROOT / "packaging" / "version_info.txt") if sys.platform == "win32" else None,
)
coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=False, name="PhotoStudioEcole")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="PhotoStudio École.app",
        icon=icon_mac if Path(icon_mac).exists() else None,
        bundle_identifier="fr.photostudio.ecole",
        version=__version__,
        info_plist={
            "CFBundleDisplayName": "PhotoStudio École",
            "CFBundleShortVersionString": __version__,
            "CFBundleVersion": __version__,
            "NSHighResolutionCapable": True,
            "LSApplicationCategoryType": "public.app-category.photography",
            "NSHumanReadableCopyright": "Licence MIT",
            "CFBundleDevelopmentRegion": "fr",
        },
    )
