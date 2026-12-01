# Rapport qualité — PhotoStudio École 1.1

Objectif de la version 1.1 : la **qualité photographique réelle**, mesurée
sur de vrais portraits, sans refonte de l'architecture ni de l'interface.
Toutes les mesures ci-dessous ont été réalisées sur CPU (conteneur Linux
x86_64, 4 cœurs, sans GPU) et sont reproductibles avec les scripts indiqués.

## 1. Données de test

| Jeu | Contenu | Redistribution | Script |
|---|---|---|---|
| Banque de test (`testbank/`) | **110 images** : 20 portraits de référence de Wikimedia Commons (19 domaine public, 1 CC BY 4.0) + 90 variantes dégradées reproductibles | oui (références versionnées, sources et licences dans `testbank/SOURCES.json`) | `scripts/testbank/build_testbank.py` |
| P3M-500-NP | 500 portraits réels **avec alpha de vérité terrain** (P3M-10K) | non (recherche, non commercial) | `scripts/testbank/fetch_p3m.py` |
| Pexels / Unsplash / Pixabay | facultatif, avec votre clé d'API | non | `scripts/testbank/fetch_stock.py` |

Catégories des références : studio fond uni, studio fond chargé (drapeaux,
logos), cheveux bouclés/tressés, peau foncée, lunettes, seniors, groupes,
noir et blanc, intérieur, cas difficiles (animaux, chemise blanche sur fond
blanc). Uniquement des adultes.

Dégradations générées (`photostudio/testing/degrade.py`, graine fixe) :
sous-exposition (−1,5 à −1,9 IL), surexposition (+1,1 à +1,5 IL, écrêtage),
mauvaise balance des blancs (tungstène / ombre), bruit (ISO élevé),
flou (mise au point / bougé), dominante verte, sujet recomposé sur **fond vert
irrégulièrement éclairé** avec ombre et reflets, compression JPEG excessive.

> Le ZIP de 110 photographies fourni par l'utilisateur (dérivées de trois
> portraits) n'a pas pu être testé dans cette session : il n'a pas été
> transmis à l'environnement d'exécution (voir § 9).

## 2. Défauts réels trouvés et corrigés

| Défaut constaté sur photos réelles | Cause | Correction | Effet mesuré |
|---|---|---|---|
| Photos claires (fond blanc, high-key) assombries jusqu'à −1,35 IL | l'exposition visait une luminance moyenne | on n'assombrit qu'en présence de hautes lumières **écrêtées** | dérive sur photos correctes : ΔE00 6,2 → 2,5 |
| Exposition plus forte pour les peaux foncées (+0,84 IL contre +0,57) | la peau et les vêtements foncés pesaient dans la clé de scène | clé de scène calculée **hors peau**, bornée par les hautes lumières | écart entre carnations : 0,26 → 0,01 IL (test automatique) |
| Murs gris virant au rose, dominantes fortes peu corrigées | recherche de mode instable ; sous une dominante orangée, les gris étaient exclus comme « peau » | estimateur itératif (médiane pondérée), peau ré-évaluée à chaque passe, garde-fou par la **teinte** du visage | dominante verte −43 %, balance des blancs −14 % (cf. § 4) |
| Ciel bleu ou fond bleu à drapeaux pris pour un fond d'incrustation → restes de drapeau | détection du fond sur la seule dominance de couleur | critère d'**uniformité** (vrais fonds : CV ≤ 0,06 ; fonds photo : CV ≥ 0,19) | 0 faux positif sur les 20 références, 100 % des fonds verts détectés |
| Liseré sombre autour des épaules sur fond clair | bords semi-transparents gardant la couleur de l'ancien fond ; transition IA trop large | **démélange** avec le fond local + transition resserrée sur les contours francs (pas sur les cheveux) | P3M : MAD contour 0,102 → 0,077, SAD 19,6 → 16,5 |
| Contrôle qualité trop ou pas assez sensible | seuils calibrés sur images synthétiques | seuils recalibrés sur portraits réels | voir § 6 |
| Banque : variantes écrasées (40 distinctes au lieu de 90) | répartition cyclique | paires (référence, dégradation) uniques + test | 90 variantes distinctes |

## 3. Comparatif du détourage sur CPU (P3M-500-NP, 40 portraits réels)

`python scripts/benchmark_matting.py --n 40` — chaque méthode dans un processus
séparé ; RAM = pic du processus (≈ 1,2 Go de base : Python + jeu de données chargé).

| Scénario | Méthode | IoU moy. | IoU min | SAD ↓ | MAD contour ↓ (finesse) | s / image | RAM max |
|---|---|---|---|---|---|---|---|
| Fond ordinaire | MODNet v1.0 | 0,9767 | 0,841 | 19,62 | 0,102 | 0,60 | 1,8 Go |
| Fond ordinaire | **MODNet v1.1** (démélange + contours) | 0,9767 | 0,841 | **16,49** | **0,077** | 0,61 | 1,9 Go |
| Fond ordinaire | BiRefNet lite (224 Mo) | 0,9913 | 0,964 | 5,86 | 0,052 | **8,51** | **13,2 Go** |
| Fond ordinaire | BiRefNet portrait (973 Mo) | — | — | — | — | — | **> 14 Go : processus tué** |
| Fond vert | MODNet v1.1 | 0,9912 | 0,964 | 6,77 | 0,053 | 0,60 | 1,9 Go |
| Fond vert | Chroma key | **0,9933** | **0,969** | 6,43 | **0,048** | **0,10** | 1,2 Go |
| Fond vert | **Hybride** (défaut) | 0,9927 | 0,964 | **6,19** | 0,050 | 0,43 | 1,8 Go |
| Fond vert | BiRefNet lite | 0,9890 | 0,948 | 6,88 | 0,059 | 8,84 | 13,2 Go |

**Décision.** BiRefNet est nettement plus précis sur fond ordinaire, mais
14 fois plus lent et inutilisable sur un PC de 8 Go (13 à 14 Go de RAM) : il
n'est pas embarqué. Sur fond vert — le cas d'usage principal — notre chroma
key et le mode hybride sont **meilleurs** que BiRefNet. MODNet reste le
modèle IA embarqué ; il est désormais exécuté en double passe (image +
miroir) : IoU 0,977 → 0,980 et, surtout, un indicateur de fiabilité.

## 4. Qualité de retouche (banque de test, 20 références × 8 dégradations)

`python scripts/benchmark_quality.py --source testbank` — style
« Correction automatique uniquement » ; écart à la référence non dégradée
(ΔE00 = différence de couleur perçue, < 2 ≈ invisible, 2-5 léger).

| Dégradation | ΔE00 avant | ΔE00 après | Gain | SSIM avant → après | Signalées par le QC |
|---|---|---|---|---|---|
| Sous-exposition | 15,09 | **3,59** | +76 % | 0,771 → **0,982** | 20/20 |
| Surexposition | 14,01 | 13,06 | +7 % | 0,853 → 0,851 | 19/20 |
| Balance des blancs | 7,37 | 6,31 | +14 % | 0,998 → 0,988 | — |
| Bruit | 9,24 | 8,56 | +7 % | 0,571 → 0,536 | — |
| Flou | 2,15 | 4,30 | — | 0,775 → 0,765 | 19/20 |
| Dominante verte | 8,82 | **5,05** | +43 % | 0,998 → 0,987 | — |
| Fond vert inégal (sujet) | 0,65 | 3,13 | — | — | IoU 0,993 |
| JPEG excessif | 4,57 | 5,44 | — | 0,780 → 0,767 | — |

Lecture honnête :
- Les hautes lumières **écrêtées** (surexposition) ne contiennent plus
  d'information : elles ne peuvent pas être récupérées. Le contrôle qualité
  les signale (19/20).
- Flou, JPEG excessif et fond vert partent d'une image dont les couleurs sont
  justes : l'écart « après » (≈ 2 ΔE00) correspond aux corrections légères du
  style appliquées à toute photo, pas à une erreur.
- Une dominante tungstène forte n'est que partiellement corrigée quand la
  photo n'a presque aucune surface neutre (combinaison bleue sur fond bleu) :
  c'est une limite connue des estimateurs automatiques. En séance réelle,
  l'harmonisation de séance (médiane du lot) aide fortement.

![Avant / après par dégradation](rapport/avant_apres_degradations.jpg)

## 5. Planches comparatives par style et par fond

Chaque planche montre l'original et les 10 styles (fond d'origine), puis 6 fonds
dont 2 fonds **photo** de Noël (détourage automatique, style classique, buste 4:5).

![Styles — fond uni](rapport/presets_ref11.jpg)
![Styles — peau foncée, cheveux texturés](rapport/presets_ref05.jpg)
![Styles — tresses, fond chargé](rapport/presets_ref15.jpg)
![Styles — senior](rapport/presets_ref06.jpg)
![Fonds — fond uni](rapport/fonds_ref11.jpg)
![Fonds — fond à drapeau (ancien faux fond bleu)](rapport/fonds_ref15.jpg)
![Fonds — peau foncée](rapport/fonds_ref05.jpg)
![Fonds — senior](rapport/fonds_ref06.jpg)

## 6. Contrôle qualité : le détourage défaillant est-il signalé ?

Indicateurs de fiabilité calculés pour chaque photo, sans vérité terrain :
désaccord entre les deux passes MODNet, zones semi-transparentes épaisses,
désaccord chroma key / IA (mode hybride), corps retiré avec le fond.

| Mesure (portraits réels) | Rappel des défauts | Fausses alertes |
|---|---|---|
| Détourage IA raté (IoU < 0,95), P3M, 160 portraits | **85 %** (11/13) | ≈ 5 % |
| Détourage hybride raté sur fond vert (IoU < 0,97), 60 portraits | 1/1 | ≤ 5 % |
| Pull de la couleur du fond retiré (test automatique) | signalé | — |
| Flou (P3M, 40 portraits) | 90 % | 0 % |
| Sous-exposition | 100 % | 0 % |
| Surexposition | 95 % | 12 % (fonds blancs écrêtés) |

**Réponse honnête : non, pas encore « systématiquement ».** Environ 15 % des
détourages IA ratés échappent au contrôle : ce sont des erreurs *cohérentes*
(les deux passes se trompent de la même façon, par ex. un objet collé au
sujet). Un troisième signal (GrabCut) a été évalué et écarté : il n'ajoutait
aucun cas détecté. Sur fond vert, cas d'usage principal, l'accord entre deux
méthodes indépendantes (chroma key et IA) rend la détection beaucoup plus
fiable. La vérification visuelle reste recommandée pour les photos
sur fond ordinaire chargé.

## 7. Mémoire et vitesse (photo de 24 Mpx, export pleine résolution)

| | v1.0 | v1.1 |
|---|---|---|
| Pic des tableaux d'image | 2,9 Go | **1,33 Go** |
| Pic total du processus (RSS) | 3,4 Go | **1,8 Go** |
| Temps de rendu (1 cœur) | 18,4 s | **≈ 11 s** |
| Traitements simultanés possibles avec ≈ 5 Go libres (PC 8 Go) | 1 | **2** |

Moyens : opérations pixel à pixel fusionnées et traitées par bandes de lignes,
décodage 8 bits par table de correspondance, flous et cartes lentes calculés à
résolution réduite, calculs en place, libération immédiate des intermédiaires,
cadre calculé avant le traitement. Le nombre de traitements simultanés
s'adapte automatiquement à la mémoire libre.

## 8. Autres évolutions

- **Fonds de Noël photoréalistes** : 7 photographies Wikimedia Commons
  (CC BY / CC BY-SA), crédits dans l'application (Aide → À propos).
- **Photos de démonstration** : bouton « Charger les photos de démonstration »
  (6 portraits du domaine public, dont 2 sur fond vert).
- **Style d'après une photo de référence** : étude et prototype
  (`docs/style-reference.md`) — transfert statistique borné, peau protégée,
  aucune déformation.
- **Hors ligne vérifié** : l'auto-test des exécutables bloque tout accès réseau
  et échoue à la moindre tentative de connexion ; vérifié sous Linux avec le
  réseau réellement coupé (`unshare -n`) et, dans la CI de publication, sous
  Windows (pare-feu sortant bloqué) et macOS (bac à sable sans réseau).
- **Aucune modification morphologique** : aucune opération géométrique sur le
  sujet (vérifié par test pour le transfert de style), pas de lissage de peau.

## 9. Limites et travail restant

- Le ZIP de 110 photos de l'utilisateur n'a pas été reçu par la session
  (taille > 30 Mo, aucun dossier partagé) : ses résultats ne figurent pas ici.
  Pour le tester : `python scripts/benchmark_quality.py` sur ses propres
  références, ou partage d'un dossier via Remote Control.
- Deux références CC BY-SA prévues n'ont pas pu être téléchargées (limitation
  de débit de Wikimedia) ; la banque compte 20 références au lieu de 22.
- Les variantes « fond vert » de la banque sont recomposées avec un alpha
  estimé par MODNet (pseudo-vérité) ; la précision du détourage est mesurée
  sur P3M, dont l'alpha est exact.
