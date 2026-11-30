# Composants tiers — PhotoStudio École

PhotoStudio École est distribué sous licence MIT (voir `LICENSE`). Les versions
compilées embarquent les composants suivants, chacun soumis à sa propre licence.
Toutes ces licences autorisent la redistribution dans un logiciel sous licence MIT,
sous réserve de respecter les obligations rappelées ci-dessous.

## Modèles d'intelligence artificielle (inclus dans les versions compilées)

| Modèle | Usage | Licence | Source |
|---|---|---|---|
| **MODNet** (Ke, Sun, Li, Yan, Lau — AAAI 2022), poids « photographic portrait matting » convertis en ONNX | Détourage de portrait sans fond vert | Apache-2.0 | <https://github.com/ZHKKKe/MODNet>, export ONNX : <https://huggingface.co/Xenova/modnet> (Apache-2.0) |
| **YuNet** (Shiqi Yu et al.), `face_detection_yunet_2023mar.onnx` | Détection de la position des visages pour le cadrage uniquement (aucune reconnaissance) | MIT | <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet> |

Sommes SHA-256 vérifiées à la compilation : voir `photostudio/matting/models.py`.
Les poids ne sont pas stockés dans le dépôt Git ; ils sont téléchargés par
`scripts/fetch_models.py` uniquement au moment de la compilation, jamais pendant
l'utilisation de l'application.

## Bibliothèques

| Composant | Licence | Remarques |
|---|---|---|
| Python (CPython) | PSF License | interpréteur embarqué par PyInstaller |
| Qt 6 / PySide6-Essentials / Shiboken6 | LGPL-3.0 | liaison dynamique : les bibliothèques Qt sont fournies sous forme de fichiers séparés (`.dll`, `.so`, `.dylib`) dans le dossier de l'application et peuvent être remplacées par l'utilisateur. Code source : <https://code.qt.io>, <https://code.qt.io/cgit/pyside/pyside-setup.git> |
| OpenCV (`opencv-python-headless`) | Apache-2.0 | les roues binaires incluent FFmpeg (LGPL-2.1) sous forme de bibliothèque dynamique, non utilisé par l'application |
| NumPy | BSD-3-Clause | inclut OpenBLAS (BSD-3-Clause) et des bibliothèques d'exécution GCC (GPL-3.0 avec exception de bibliothèque d'exécution GCC) |
| Pillow | MIT-CMU (HPND) | inclut libjpeg-turbo (IJG/BSD), libpng (libpng), zlib (zlib), libtiff (libtiff), libwebp (BSD-3), lcms2 (MIT), OpenJPEG (BSD-2), FreeType (FTL), HarfBuzz (MIT) |
| ONNX Runtime | MIT | <https://github.com/microsoft/onnxruntime> |
| pi-heif | BSD-3-Clause | lecture HEIC/HEIF ; inclut libheif (LGPL-3.0) et libde265 (LGPL-3.0) en bibliothèques dynamiques. Contrairement à `pillow-heif`, `pi-heif` n'embarque **pas** l'encodeur x265 (GPL) |
| PyInstaller (bootloader) | GPL-2.0 avec exception de bootloader | l'exception autorise la distribution d'applications sous toute licence |

## Polices et images

Aucune police tierce n'est incluse. Les arrière-plans « procéduraux » sont
générés par le code de l'application ; les icônes sont dessinées par le projet.

### Fonds photographiques de Noël (depuis la version 1.1)
Photographies de Wikimedia Commons sous licences **CC BY** / **CC BY-SA**,
réduites à 1 920 px (modification). Auteur, source et licence de chaque fond :
`photostudio/resources/backgrounds/CREDITS.json` (également affichés dans
l'application : Aide → À propos). Les fonds CC BY-SA modifiés restent sous
CC BY-SA.

### Photos de démonstration (depuis la version 1.1)
Portraits du domaine public (NASA, U.S. Air Force, U.S. House of
Representatives) issus de Wikimedia Commons ; liste et crédits :
`photostudio/resources/demo/CREDITS.json`. Les variantes « fond vert » sont
des montages réalisés par le projet.

### Banque de test (dépôt uniquement, non incluse dans l'application)
`testbank/SOURCES.json` : sources, auteurs et licences des 22 portraits de
référence (domaine public, CC BY 4.0, CC BY-SA 4.0).

## Données et modèles utilisés uniquement pour l'évaluation (non distribués)

| Élément | Licence | Usage |
|---|---|---|
| P3M-10K (P3M-500-NP) | recherche, non commercial | mesure de la précision du détourage |
| BiRefNet (lite, portrait) — ONNX | MIT | comparaison avec MODNet ; non embarqué (taille et mémoire) |

## Obligations LGPL

Conformément à la LGPL-3.0, les bibliothèques Qt, libheif et libde265 sont
distribuées sous forme dynamique et non modifiées. Vous pouvez les remplacer par
une version compatible dans le dossier d'installation. Le texte complet de la
LGPL-3.0 est disponible sur <https://www.gnu.org/licenses/lgpl-3.0.html> et les
sources correspondantes sur les sites des projets cités ci-dessus.
