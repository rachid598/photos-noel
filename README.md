# PhotoStudio École

**Retouche automatique de portraits scolaires, par lots, 100 % hors ligne.**

PhotoStudio École permet à un enseignant ou à un personnel scolaire, sans
connaissance en photographie, de traiter des centaines de portraits (souvent
réalisés devant un fond vert) avec un rendu proche de celui d'un photographe
professionnel :

1. **Importer** les photos (glisser-déposer, fichiers ou dossier complet) ;
2. **Choisir un style** (10 styles photographiques adaptatifs) ;
3. **Choisir un fond** (30 fonds : unis, dégradés, studio, scolaires, Noël, festifs, ou vos propres images) ;
4. **Traiter** : analyse, détourage, retouche, cadrage et contrôle qualité automatiques ;
5. **Vérifier** les photos signalées « À vérifier », puis **Exporter**.

> Confidentialité : aucune connexion Internet, aucun compte, aucun abonnement,
> aucune télémétrie. Les photographies ne quittent jamais l'ordinateur et les
> fichiers originaux ne sont **jamais modifiés**. La détection de visages sert
> uniquement au cadrage : aucune reconnaissance ni identification des personnes.

![Interface](docs/interface.png)

## Fonctionnalités

| Domaine | Ce que fait l'application |
|---|---|
| Import | JPEG, PNG (8/16 bits), TIFF, WebP, BMP, HEIC/HEIF ; orientation EXIF ; profils ICC convertis en sRGB ; import récursif ; miniatures rapides ; lots de 1 000 photos et plus |
| Retouche adaptative | analyse individuelle (histogramme, exposition, dominante, bruit, netteté) ; exposition, balance des blancs, température/teinte, récupération des hautes lumières, ombres, contraste adaptatif, courbes, gamma, vibrance/saturation maîtrisées, réduction du bruit, netteté et microcontraste sans halo, vignettage ; calculs en flottant 32 bits, lumière linéaire et Oklab |
| Équité et naturel | protection des tons chair ; l'exposition **ne dépend pas de la carnation** (testé) ; aucun lissage de peau, aucune modification morphologique, aucune génération de visage |
| Détourage | fond vert/bleu (chroma key adaptatif, ombres et éclairage inégal, cheveux fins, despill, protection des vêtements verts) ; IA locale MODNet (fond ordinaire) ; hybride ; choix automatique ; pinceaux conserver/effacer, contours, adoucissement, vue du masque |
| Fonds | bibliothèque procédurale + fonds personnalisés ; flou, zoom, position, luminosité, ombre douce, harmonisation sujet/fond, export PNG transparent |
| Cadrage | visage / buste / large, 2:3, 3:4, 4:5, 1:1, tirages 10×15, 13×18, 15×20 ; marge au-dessus de la tête ; alignement homogène du lot ; jamais de tête coupée, groupes conservés |
| Lots | traitement asynchrone, parallélisme contrôlé selon la mémoire, pause/reprise/annulation, temps restant, erreurs isolées, relance des échecs, reprise d'un projet interrompu, harmonisation de séance |
| Contrôle qualité | flou, exposition, cadrage, détourage défectueux, restes de fond vert, résolution insuffisante → catégorie « À vérifier » (aucune suppression automatique) |
| Export | JPEG (qualité réglable), PNG, PNG transparent, TIFF, WebP ; sRGB intégré ; 300 DPI par défaut ; redimensionnement ; métadonnées conservées ou non, **GPS supprimé par défaut** ; renommage par lot ; collisions gérées ; planches A4 et planches-contact PDF |
| Interface | française, mode simple par défaut + mode avancé, avant/après à séparateur, zoom/déplacement, thèmes clair et sombre, infobulles pédagogiques |

## Installation (utilisateurs)

Téléchargez la dernière version dans l'onglet **Releases** du dépôt :

- **Windows 10/11 x64** : `PhotoStudioEcole-…-Windows-x64-Installation.exe`
  (installation sans droits administrateur) ou la version **portable** `.zip`
  (décompresser puis lancer `PhotoStudioEcole.exe`).
- **macOS Apple Silicon** (M1 et suivants) : `…-macOS-AppleSilicon.dmg`.
- **macOS Intel** : `…-macOS-Intel.dmg`.

Python n'est pas nécessaire. Les applications ne sont pas signées par un
certificat payant : au premier lancement, Windows SmartScreen ou macOS
Gatekeeper affichent un avertissement. La marche à suivre est décrite dans
[docs/distribution.md](docs/distribution.md).

Guide complet : [docs/utilisateur.md](docs/utilisateur.md).

## Développement

```bash
bash scripts/dev_setup.sh
```

```bash
python -m photostudio
```

```bash
pytest
```

Sous Windows : `scripts\dev_setup.ps1`. Architecture, conventions et
compilation : [docs/developpeur.md](docs/developpeur.md). Choix techniques et
comparaison des solutions open source : [docs/choix-techniques.md](docs/choix-techniques.md).

## Qualité mesurée

Rapport complet avec comparaisons visuelles : [docs/rapport-qualite-v1.1.md](docs/rapport-qualite-v1.1.md)
(banque de test de 110 images libres, P3M-10K, comparatif MODNet / BiRefNet /
chroma / hybride, mémoire). Pour découvrir l'application sans photo d'élève :
**Charger les photos de démonstration**.

## Performances

Benchmark reproductible sur CPU (`scripts/benchmark.py`), résultats et méthode
dans [docs/benchmark.md](docs/benchmark.md).

## Licence

Code sous licence **MIT** ([LICENSE](LICENSE)). Les modèles (MODNet Apache-2.0,
YuNet MIT) et bibliothèques embarqués sont listés dans
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Le dépôt ne contient **aucune photographie réelle** : tous les tests utilisent
des portraits synthétiques générés par le code.
