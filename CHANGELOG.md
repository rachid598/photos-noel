# Journal des modifications

Format inspiré de « Keep a Changelog » ; versions selon SemVer.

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
