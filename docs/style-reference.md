# Étude : reproduire le style photographique d'une image de référence

## Besoin
Un établissement souhaite parfois que les portraits ressemblent à ceux d'une
année précédente ou d'un photographe donné : mêmes tons, même ambiance.

## Approches étudiées

| Approche | Principe | Qualité portrait | CPU | Risques | Décision |
|---|---|---|---|---|---|
| Transfert de style neuronal (Gatys, AdaIN, WCT…) | réseau qui transfère textures et couleurs | textures « peintes », artefacts sur la peau | lent (secondes à minutes) | **altère la peau et les traits** ; résultats non photographiques | écarté |
| Correspondance d'histogramme complète par canal (Reinhard 2001, transfert de moments en Lab) | aligne moyennes/écarts-types des couleurs | bon sur paysages, instable sur portraits (le fond domine les statistiques) | très rapide | dérive des carnations si la référence a une autre ambiance | écarté tel quel |
| Apprentissage d'une LUT 3D à partir de paires | nécessite des paires avant/après | excellente | rapide à l'application | nécessite des données d'apprentissage | hors de portée sans paires |
| **Transfert statistique borné (retenu)** | percentiles de luminance → courbe monotone à pente bornée ; décalage a/b par zone tonale (ombres, tons moyens, hautes lumières) borné à ±0,03 Oklab ; rapport de saturation borné à [0,7 ; 1,3] ; peau à 40 % | naturel, fidèle à « l'ambiance » | ≈ 0,2 s / Mpx | faible : effets bornés, peau protégée | **retenu** |

## Garanties
- Aucune opération géométrique : morphologie et identité inchangées.
- Les statistiques de couleur de la référence sont mesurées **hors peau**
  (la carnation de la personne de la référence n'est jamais imposée).
- La correction automatique (exposition, balance des blancs) reste appliquée
  avant le style : la référence donne une *ambiance*, pas une exposition.
- Seule une signature statistique (≈ 30 nombres) est enregistrée dans le
  style JSON ; l'image de référence n'est pas conservée.

## Utilisation
Mode avancé → onglet **Style** → **Copier le style d'une photo…** : l'image
choisie est analysée et le rendu « D'après une photo de référence » est
activé ; il peut être enregistré comme style personnalisé et partagé.

## Limites
- Les effets de lumière (direction de l'éclairage, flou d'arrière-plan
  optique, grain) ne sont pas transférés.
- Une référence très stylisée (noir et blanc, virage fort) est atténuée par
  les bornes : utiliser alors le rendu intégré correspondant.
