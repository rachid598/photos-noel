# Documentation développeur

## Architecture

```
photostudio/
├── core/            moteur photographique (indépendant de l'interface)
│   ├── color.py       sRGB ↔ linéaire, Oklab, luminance, gains BdB, probabilité de peau
│   ├── imageio.py     lecture (EXIF, ICC → sRGB, 16 bits, HEIC), miniatures
│   ├── filters.py     filtre guidé (He et al.), flous rapides, bruit, netteté
│   ├── analysis.py    analyse individuelle (exposition, BdB, contraste, bruit…)
│   ├── tone.py        courbes monotones, épaule des hautes lumières, tonalité locale
│   ├── detail.py      réduction du bruit, netteté, microcontraste, anti-halo, vignettage
│   └── pipeline.py    paramètres adaptatifs (preset × analyse × séance) et développement
├── matting/         détourage
│   ├── chroma.py      incrustation fond vert/bleu adaptative + despill
│   ├── ai.py          MODNet via ONNX Runtime
│   ├── engine.py      choix auto, hybride, pinceaux, contours
│   └── models.py      registre des modèles (chemins, SHA-256, licences)
├── background/      fonds procéduraux + personnalisés, composition
├── crop/            détection de visages (YuNet) et cadrage
├── presets/         modèle JSON des styles, styles intégrés, gestionnaire
├── qc/              contrôle qualité
├── export/          encodage, métadonnées, noms, planches
├── project/         projet (JSON), état des photos, données temporaires
├── batch/           file d'attente (pause/reprise/annulation) et tâches unitaires
├── render.py        assemblage du pipeline complet d'une photo
├── ui/              interface PySide6 (aucune logique photo)
└── testing/         générateur de portraits synthétiques (tests, benchmark)
```

Règles :
- `core`, `matting`, `background`, `crop`, `presets`, `qc`, `export`,
  `project`, `batch` et `render` **n'importent jamais Qt** : ils sont testables
  et utilisables en ligne de commande.
- Les fonctions de traitement sont **pures** et prennent des dictionnaires
  sérialisables : elles peuvent tourner dans n'importe quel thread.
- Images internes : `float32`, RGB **linéaire** (primaires sRGB), valeurs
  possiblement > 1 jusqu'à l'encodage final.

## Pipeline d'une photo

1. **Préparation** (`render.prepare`, ≈ 1 024 px) : lecture, détection du fond
   vert/bleu, visages, matte IA (mise en cache en PNG), alpha de référence,
   despill, analyse → `Prepared` (JSON).
2. **Séance** : `SessionStats` = médianes d'exposition et de balance des
   blancs du lot ; chaque photo est rapprochée de la médiane selon
   `harmonize` (réduit automatiquement si le lot est hétérogène).
3. **Rendu** (`render.render`) : cadre calculé d'abord → seule la zone utile
   est traitée (+ 6 % de marge) ; alpha → despill / estimation du premier plan
   → `develop` → fond (rendu au format du cadre final) → `finish` (style,
   microcontraste, netteté, vignettage) → recadrage.
4. **Contrôle qualité** (`batch.tasks.task_finalize`) sur un rendu 900 px.
5. **Export** (`batch.tasks.task_export`) pleine résolution, écriture atomique.

Le même code sert à l'aperçu (1 400 px, cache d'étapes `StageCache` pour des
curseurs fluides) et à l'export : ce que l'on voit est ce que l'on exporte.

### Choix photographiques importants
- **Exposition** : clé de scène (moyenne géométrique) calculée **hors peau**,
  bornée par la marge réelle des hautes lumières (p99,5). Un pull foncé ou une
  peau foncée ne déclenchent pas d'éclaircissement. Le visage sert uniquement
  de garde-fou (pas brûlé, pas enfoui). Test : `test_exposure_correction_is_independent_of_skin_tone`.
- **Balance des blancs** : pixels quasi neutres peu saturés + gray-edge,
  pondérés par la confiance, bornés ; jamais estimée sur le fond vert.
- **Courbe de tonalité** appliquée sur la norme max(RGB) : teinte conservée,
  pas de saturation des hautes lumières ; épaule douce au-dessus de 0,78.
- **Couleur** en Oklab : vibrance et saturation atténuées de 70 % sur la peau,
  plafond doux de chroma.
- **Anti-halo** : netteté et microcontraste bornés par l'enveloppe min/max
  locale de l'image d'origine.

## Ajouter un style
Créer un `Preset` dans `presets/builtin.py` (objectifs, pas de valeurs
fixes). Les styles utilisateur sont des fichiers JSON :

```json
{"format": "photostudio-ecole-preset", "version": 1, "id": "ma-classe",
 "name": "Ma classe", "description": "…", "params": {"contrast": 0.2, "look": "warm"}}
```

## Ajouter un fond
Ajouter un `BackgroundSpec` à `BUILTIN_BACKGROUNDS` (types : `solid`,
`radial`, `linear`, `texture`, `bokeh`, `snow`, `confetti`, `chalkboard`,
`sky`). Les fonds doivent être procéduraux ou libres de droits pour la
redistribution.

## Modèles
`scripts/fetch_models.py` télécharge et vérifie (SHA-256) les modèles dans
`models/` (non versionné). L'application ne télécharge **jamais** rien. Ordre
de recherche : `PHOTOSTUDIO_MODELS_DIR`, dossier embarqué PyInstaller,
`./models`, dossier de données utilisateur.

## Variables d'environnement
| Variable | Rôle |
|---|---|
| `PHOTOSTUDIO_HOME` | racine des données et du cache (tests, portable) |
| `PHOTOSTUDIO_MODELS_DIR` | dossier des modèles |
| `PHOTOSTUDIO_ORT_THREADS` | threads ONNX Runtime |
| `PHOTOSTUDIO_USE_GPU=1` | essaie DirectML / CoreML / CUDA si disponibles (facultatif) |
| `PHOTOSTUDIO_DEBUG=1` | journal détaillé |

## Tests
```bash
pytest                 # tous les tests (≈ 1 min)
```

```bash
pytest -m "not gui"    # sans l'interface
```

- Le réseau est **bloqué** pendant toute la session (`tests/conftest.py`).
- Uniquement des **images synthétiques** (`photostudio/testing/synthetic.py`) :
  carnations très claires à très foncées, cheveux fins et bouclés, lunettes,
  vêtements verts, fonds inégaux, ombres portées, photos sombres, groupes.
- Couverture : transformations, couleurs, EXIF/ICC/16 bits, fichiers corrompus,
  chemins accentués, détourage, presets, cadrage, fonds, export (formats,
  métadonnées, GPS, noms, collisions), file d'attente (pause, annulation,
  1 000 tâches), conservation des originaux (SHA-256 et date), interface Qt.

## Compilation
| Cible | Commande | Machine |
|---|---|---|
| Windows x64 portable + installateur | `scripts\build_windows.ps1` | Windows 10/11 x64, Inno Setup 6 |
| macOS Apple Silicon (.dmg) | `bash scripts/build_macos.sh` | Mac arm64 |
| macOS Intel (.dmg) | `bash scripts/build_macos.sh` | Mac x86_64 |

Chaque binaire est vérifié par `PhotoStudioEcole --self-test` (traitement
complet d'un portrait synthétique). La CI GitHub Actions construit chaque
cible sur un runner de la plateforme correspondante et publie sur GitHub
Releases à chaque tag `v*` (`.github/workflows/release.yml`).

## Publier une version
1. Mettre à jour `photostudio/__init__.py`, `pyproject.toml`,
   `packaging/version_info.txt` et `CHANGELOG.md`.
2. `git tag v1.0.1 && git push origin v1.0.1`.
