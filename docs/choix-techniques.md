# Choix techniques et solutions open source étudiées

## Pile logicielle

| Besoin | Choix | Raisons |
|---|---|---|
| Langage | Python 3.10+ | écosystème image/IA, maintenabilité |
| Interface | PySide6 (Qt 6, LGPL) | natif Windows/macOS, haute densité, offscreen pour les tests |
| Calcul image | NumPy + OpenCV (Apache-2.0) | vectorisé, multi-cœur, libère le GIL |
| E/S image | Pillow (+ OpenCV pour le 16 bits) + pi-heif | EXIF, ICC, formats courants, HEIC en décodage seul |
| Inférence | ONNX Runtime CPU (MIT) | rapide sur CPU, sans GPU ; DirectML/CoreML facultatifs |
| Packaging | PyInstaller (mode dossier) | pas d'installation de Python ; bibliothèques LGPL remplaçables |
| Tests | pytest | réseau bloqué, images synthétiques |

## Détourage de portrait

| Solution | Licence (code / poids) | Intérêt | Décision |
|---|---|---|---|
| **MODNet** (ZHKKKe/MODNet) | Apache-2.0 / Apache-2.0 | conçu pour le *portrait matting* sans trimap, 25 Mo, ≈ 0,3-0,6 s sur CPU à 512 px | **retenu** (export ONNX `Xenova/modnet`, Apache-2.0, SHA-256 vérifié) |
| rembg (danielgatis/rembg) | MIT ; modèles U²-Net (Apache-2.0), BiRefNet (MIT), ISNet… | excellente boîte à outils, mais télécharge les modèles à l'exécution et dépend de nombreux paquets | étudié : nous reprenons l'idée de sessions ONNX locales, sans téléchargement à l'exécution |
| U²-Net human seg | Apache-2.0 | segmentation (masque binaire) plutôt que matting : bords de cheveux moins fins, 168 Mo | écarté |
| BiRefNet | MIT | très précis mais lourd (≈ 900 Mo, plusieurs secondes par image sur CPU) | écarté pour des lots de 1 000 photos sur CPU |
| RVM (Robust Video Matting) | GPL-3.0 | orienté vidéo, licence incompatible avec MIT | écarté |

Les bords de cheveux sont ensuite affinés à pleine résolution par un **filtre
guidé couleur** (He, Sun, Tang — « Guided Image Filtering ») : la matte basse
résolution suit les contours réels de la photo.

## Fond vert / bleu
Aucune bibliothèque open source légère et réutilisable n'offre un chroma key
« photo » de qualité (les keyers de qualité sont dans des logiciels vidéo).
L'implémentation reprend les principes classiques des keyers :
mesure de dominance **normalisée** (insensible aux ombres), **plaque de fond**
interpolée (fond inégal), mesure différentielle **linéaire** sur les zones
texturées (cheveux fins), despill limité avec préservation des vrais
vêtements verts, et **hybride** avec MODNet pour protéger le cœur du sujet et
retirer les objets éloignés.

## Développement photographique
RawTherapee et darktable (GPL) ont été étudiés **pour leurs principes**, sans
reprise de code (licence GPL incompatible avec une distribution MIT) :
- travail en lumière linéaire et flottant, conversion perceptive tardive ;
- courbe de tonalité appliquée sur une norme (max RGB, comme le mode
  « préserver la chrominance » de *filmic*) pour éviter les dérives de teinte ;
- tonalité locale par filtre guidé sur le logarithme de la luminance
  (proche du *tone equalizer* de darktable) : ombres/hautes lumières sans halo ;
- balance des blancs automatique sur pixels quasi neutres (approche
  « gray pixels » / *gray-edge* de la littérature) ;
- couleurs en **Oklab** (Björn Ottosson, domaine public) : vibrance et
  saturation sans décalage de teinte, plafond de chroma.

## Détection de visages
**YuNet** (opencv_zoo, MIT, 230 ko) via `cv2.FaceDetectorYN` : rapide et
robuste. Seules les positions des visages sont utilisées, pour le cadrage ;
aucun descripteur, aucune reconnaissance, aucune identification.

## Fichiers HEIC
`pillow-heif` embarque l'encodeur **x265 (GPL)** ; `pi-heif` est sa variante
**décodage seul** (libheif + libde265, LGPL) : retenue pour rester
redistribuable sous MIT.
