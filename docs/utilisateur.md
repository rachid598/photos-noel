# Guide d'utilisation — PhotoStudio École

Ce guide s'adresse aux enseignants et personnels scolaires. Aucune
connaissance en photographie n'est nécessaire.

## 1. Démarrer

Lancez **PhotoStudio École**. La fenêtre comporte :

- en haut, la **barre d'outils** (importer, traiter, exporter, affichage) ;
- à gauche, la **galerie** des photos ;
- au centre, la **grande prévisualisation** avec comparaison avant/après ;
- à droite, le **panneau de réglages** (mode simple par défaut) ;
- en bas, la **barre de progression**.

Un projet est créé et enregistré automatiquement. Si l'application est fermée
pendant un traitement, le projet reprend au prochain lancement : les photos
déjà traitées ne sont pas recalculées.

## 2. Les cinq étapes

### Étape 1 — Importer les photos
- Bouton **Photos…** : choisir un ou plusieurs fichiers ;
- bouton **Dossier…** : toutes les photos d'un dossier (cochez « Inclure les
  sous-dossiers » si besoin) ;
- ou **glissez-déposez** fichiers et dossiers dans la fenêtre.

Pour essayer sans photos d'élèves : **Charger les photos de démonstration**
(portraits libres de droits, dont deux sur fond vert).

Formats acceptés : JPEG, PNG, TIFF, WebP, BMP, HEIC (iPhone). L'orientation
des photos prises « en portrait » est corrigée automatiquement.

### Étape 2 — Choisir un style
| Style | Rendu |
|---|---|
| Portrait scolaire classique | propre et fidèle (recommandé) |
| Naturel | corrections minimales |
| Lumineux et moderne | clair et aéré |
| Chaleureux | tons dorés |
| Studio premium | noirs profonds, modelé marqué |
| Noir et blanc | gris riches, peau douce |
| Vintage doux | couleurs adoucies, noirs relevés |
| Festif et Noël | ambiance chaleureuse |
| Correction automatique uniquement | exposition et couleurs, rien d'autre |
| Personnalisé | à régler en mode avancé |

Le curseur **Intensité** (0 à 100 %) dose l'ensemble des corrections. Chaque
photo est analysée individuellement : le style s'adapte à son exposition et à
ses couleurs.

### Étape 3 — Type de séance et fond
Choisissez d'abord le **type de séance** :
- **Photos devant un vrai décor : garder le fond** (réglage par défaut) — toile
  décorée de Noël, studio neutre, accessoires… Le décor est conservé tel quel,
  l'enfant est retouché dans son décor (lumière, couleurs, netteté), et le
  cadrage « Scène entière » garde le plan large en paysage (un tirage 10×15
  devient 15×10), centré sur l'enfant, sans jamais couper la tête. Les
  couleurs sont harmonisées sur toute la séance (même décor = même rendu).
- **Fond vert ou fond à remplacer** — l'enfant est détouré et placé sur le fond
  choisi dans la liste.

Conseil pour les décors réels : gardez le même éclairage et le même cadrage
pendant toute la séance ; éloignez l'enfant de 1 m de la toile pour éviter les
ombres portées.

#### Choisir un fond (fond vert)
Cliquez sur un fond. « Fond d'origine » conserve l'arrière-plan ;
« Transparent » prépare un PNG sans fond. La catégorie **Noël (photos)** propose des fonds photographiques réels
(sapin, lumières, boule de Noël, forêt enneigée, cheminée).
**Importer un fond personnalisé…**
ajoute votre propre image (elle est copiée, l'original n'est pas modifié).

Le détourage est automatique : fond vert ou bleu détecté → incrustation
précise ; autre fond → intelligence artificielle locale.

### Étape 4 — Traiter
Cliquez sur **Traiter les photos**. Vous pouvez continuer à parcourir les
photos pendant le traitement. **Pause**, **Annuler** et le temps restant
estimé sont disponibles. Une photo illisible n'arrête jamais le lot : elle est
marquée en rouge et peut être relancée avec **Relancer les échecs**.

### Étape 5 — Vérifier puis exporter
Les photos qui méritent un coup d'œil portent un **« ! » orange** : choisissez
le filtre **« À vérifier »** en haut de la galerie. Raisons possibles : photo
floue, exposition très mauvaise à l'origine, cadrage serré, détourage
incertain, reste de fond vert, résolution faible. Rien n'est jamais supprimé.

Après vérification, clic droit → **Marquer comme vérifiée**.

**Exporter** ouvre une fenêtre :
- photos à exporter : toutes, la sélection, ou toutes sauf « À vérifier » ;
- **dossier de destination** (obligatoirement différent de celui des originaux) ;
- format : JPEG haute qualité (recommandé), PNG, PNG transparent, TIFF, WebP ;
- taille : résolution d'origine, plus grand côté limité, ou format de tirage ;
- résolution d'impression (300 DPI par défaut) ;
- noms : conserver ou renommer (ex. `CE2_{n:03d}` → `CE2_001`, `CE2_002`…) ;
- métadonnées : supprimées par défaut ; les **coordonnées GPS sont toujours
  retirées** sauf choix contraire.

## 3. Comparer, zoomer
- **Avant/après** : faites glisser la poignée blanche dans l'image.
- **Molette** : zoom ; **cliquer-glisser** : déplacement ; **double-clic** :
  taille réelle / ajuster à la fenêtre.
- **Masque** : visualise le détourage (rouge = fond retiré).

## 4. Mode avancé
Bouton **Mode avancé** (en haut à droite) :

- **Photo** : réglages propres à la photo affichée (exposition, température,
  teinte, contraste, ombres, hautes lumières, vibrance, saturation, netteté),
  puis « Appliquer à la sélection » ou « à tout le lot » ;
- **Style** : objectifs du style pour tout le lot, enregistrement, import et
  export de styles (fichiers `.json` à partager entre collègues) ; **Copier le
  style d'une photo de référence** reproduit l'ambiance (tons, couleurs)
  d'une photo choisie, sans jamais déformer ni modifier la peau ;
- **Détourage** : méthode, couleur du fond (avec **pipette**), tolérance,
  suppression des reflets, contours, adoucissement, protection des vêtements
  verts, **pinceaux « Conserver » et « Effacer »** pour corriger le masque ;
- **Fond** : flou, zoom, position, luminosité, ombre douce, harmonisation ;
- **Cadrage** : marge au-dessus de la tête, ajustement manuel du cadre.

## 5. Planches d'impression
Menu **Fichier → Planches d'impression…** : planche-contact PDF de tout le lot
(pratique pour les familles ou l'archivage), ou planches A4 de plusieurs
tirages (2 × 10×15, 4 × 9×13, 6 × 6×9, 9 × 5×7, 16 × 3,5×4,5) avec repères de
coupe.

## 6. Confidentialité
- Aucun envoi sur Internet, aucun compte, aucune statistique d'utilisation.
- Les originaux ne sont jamais modifiés ; les exports vont dans un dossier séparé.
- Menu **Confidentialité** : supprimer les données temporaires du projet ou de
  tous les projets (miniatures, masques, aperçus) et voir où elles sont stockées.
- Pensez à supprimer les exports et projets lorsqu'ils ne sont plus utiles.

## 7. Conseils de prise de vue
- Fond vert ou bleu uniforme, bien tendu, éclairé séparément si possible ;
- l'élève à 1 m au moins du fond (moins d'ombres et de reflets) ;
- éviter les vêtements de la couleur du fond (l'application les protège, mais
  le résultat est meilleur sans) ;
- mise au point sur les yeux, appareil stable.

## 8. En cas de problème
| Symptôme | Solution |
|---|---|
| L'ordinateur ralentit fortement | Édition → Nombre de traitements simultanés : réduire à 1 ou 2 |
| Un morceau de pull vert a disparu | Mode avancé → Détourage → pinceau « Conserver » |
| Reste de fond autour des cheveux | Augmenter « Tolérance » ou utiliser le pinceau « Effacer » |
| Tête trop près du bord | Mode avancé → Cadrage → Marge au-dessus de la tête |
| Message « modèle IA absent » | Réinstaller l'application (le modèle est inclus) |
