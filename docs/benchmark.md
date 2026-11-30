# Benchmark (CPU)

Script reproductible : `python scripts/benchmark.py --photos 8 --megapixels 12 --workers 1 2 4`.
Il génère des portraits **synthétiques** (graine fixe), puis mesure les trois
phases du traitement avec 1, 2 et 4 traitements simultanés.

- **Préparation** : lecture réduite, fond vert, visages, détourage IA MODNet, analyse.
- **Finalisation** : rendu 900 px, vignette « après », contrôle qualité.
- **Export** : rendu pleine résolution, recadrage buste 4:5, fond studio, JPEG q92.

## Résultats mesurés (30/11/2026)

Machine : conteneur Linux x86_64, 4 cœurs logiques, sans GPU, Python 3.13,
ONNX Runtime 1.29 (CPU), OpenCV 4.14.

| Traitements simultanés | Préparation (s) | Finalisation (s) | Export (s) | s / photo | photos / heure | Pic mémoire (Mo) |
|---|---|---|---|---|---|---|
| 1 | 5.5 | 4.8 | 82.1 | 11.55 | 312 | 2 744 |
| 2 | 3.8 | 2.6 | 48.9 | 6.92 | 520 | 4 126 |
| 4 | 3.2 | 1.7 | 28.3 | 4.16 | 866 | 6 700 |

8 photos de 12 Mpx ; le pic mémoire inclut l'interpréteur, ONNX Runtime et les caches.

Photo isolée de **24 Mpx** (4 000 × 6 000, export pleine résolution) :
≈ 18 s et ≈ 3,1 Go de mémoire maximale sur un cœur.

## Lecture des résultats
- La préparation (détourage IA compris) prend environ **0,4 à 0,7 s par photo** :
  un lot de 1 000 photos est analysé en 7 à 12 minutes.
- L'export pleine résolution est l'étape la plus longue. Le nombre de
  traitements simultanés est limité automatiquement selon la **mémoire libre**
  (environ 130 octets par pixel et par traitement).
- Les aperçus interactifs (1 400 px) sont calculés en 0,5 à 1,5 s, puis mis
  en cache par étape : les curseurs de style et de fond réagissent plus vite.

Ces chiffres ont été mesurés sur une seule machine Linux. Sur un PC portable
Windows récent (4 à 8 cœurs), ils devraient être du même ordre, mais n'ont pas
été mesurés ici. Relancez le script sur votre matériel pour obtenir vos
propres valeurs.
