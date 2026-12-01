# Journal des modifications

Format inspiré de « Keep a Changelog » ; versions selon SemVer.

## [1.2.0] — 2026-12-01

### Ajouté
- Séances **devant un vrai décor** (Noël, studio neutre) : choix « Type de
  séance » dans le mode simple ; le fond est conservé, l'enfant retouché dans
  son décor ; réglage par défaut des nouveaux projets.
- Cadrage « Scène entière (décor conservé) » : plan large, orientation de la
  photo conservée (tirages 10×15, 13×18, 15×20 en paysage), centré sur
  l'enfant, tête toujours dans le cadre.

### Modifié
- En mode décor conservé, la matte IA est calculée en une seule passe (elle ne
  sert qu'à pondérer l'analyse sur l'enfant) : préparation plus rapide.

## [1.1.0] — 2026-12-01

Version consacrée à la qualité photographique réelle (rapport complet :
`docs/rapport-qualite-v1.1.md`).

### Ajouté
- Banque de test de 110 images (20 portraits Wikimedia libres + 90 variantes
  dégradées reproductibles), `testbank/SOURCES.json`, scripts de récupération
  P3M-10K / BiRefNet / Pexels / Unsplash / Pixabay (sans republication).
- Bancs d'essai automatiques : précision du détourage (MODNet, BiRefNet,
  chroma, hybride ; vitesse et RAM) et qualité de retouche (ΔE00, SSIM).
- Planches comparatives avant/après par style, par fond et par dégradation.
- 7 fonds photographiques de Noël (CC BY / CC BY-SA, crédits intégrés).
- Bouton « Charger les photos de démonstration » (portraits du domaine public).
- « Copier le style d'une photo de référence » (transfert borné, peau protégée).
- Indicateurs de fiabilité du détourage (double passe MODNet, zones indécises,
  désaccord chroma/IA) intégrés au contrôle qualité.
- Auto-test des exécutables avec garde réseau ; vérification hors ligne en CI
  (pare-feu Windows, bac à sable macOS).

### Corrigé
- Photos claires (high-key) assombries à tort ; exposition désormais
  indépendante de la carnation (clé de scène hors peau).
- Balance des blancs : murs gris virant au rose, dominantes fortes peu corrigées.
- Ciel / fond bleu photographique pris pour un fond d'incrustation.
- Liseré sombre ou clair autour du sujet après changement de fond.
- Seuils du contrôle qualité (flou, exposition) recalibrés sur photos réelles.

### Performances
- Photo 24 Mpx : mémoire maximale 3,4 → 1,8 Go, rendu 18 → 11 s.

## [1.0.0] — 2026-11-30

Première version publique.

### Ajouté
- Import de photos (JPEG, PNG 8/16 bits, TIFF, WebP, BMP, HEIC) par fichiers,
  dossiers (récursif) et glisser-déposer ; orientation EXIF ; conversion ICC → sRGB.
- Moteur de retouche adaptatif en flottant : exposition (indépendante de la
  carnation), balance des blancs, température/teinte, hautes lumières, ombres,
  contraste adaptatif, courbes, vibrance/saturation avec protection des tons
  chair, réduction du bruit, netteté et microcontraste sans halo, vignettage.
- 10 styles photographiques, curseur d'intensité, styles personnalisés JSON
  (création, import, export).
- Détourage : fond vert/bleu adaptatif, IA locale MODNet (ONNX), hybride,
  mode automatique, pinceaux de masque, contours, adoucissement, vue du masque.
- 30 arrière-plans procéduraux (unis, dégradés, studio, scolaires, Noël,
  festifs) + fonds personnalisés ; flou, zoom, position, luminosité, ombre
  douce, harmonisation, PNG transparent.
- Recadrage par détection de visages (YuNet) : visage, buste, large, formats
  2:3, 3:4, 4:5, 1:1, 10×15, 13×18, 15×20 ; marge configurable ; groupes.
- Traitement par lots asynchrone : pause, reprise, annulation, temps restant,
  relance des échecs, reprise de projet, harmonisation de séance.
- Contrôle qualité et catégorie « À vérifier ».
- Export JPEG/PNG/PNG transparent/TIFF/WebP, sRGB, DPI, métadonnées, GPS
  supprimé par défaut, renommage, collisions ; planches A4 et planches-contact PDF.
- Interface française, mode simple et avancé, avant/après, thèmes clair/sombre.
- Suppression des données temporaires ; aucune connexion réseau.
- Tests (réseau bloqué, images synthétiques), benchmark CPU, CI et
  compilation Windows / macOS Apple Silicon / macOS Intel.
